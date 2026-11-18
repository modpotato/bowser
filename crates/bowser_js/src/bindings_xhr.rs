//! `XMLHttpRequest`: the classic asynchronous request surface, as a
//! `bowser_js` bindings island.
//!
//! # What is real
//!
//! * `new XMLHttpRequest()` builds an `XMLHttpRequest` whose state lives
//!   in hidden (non-enumerable, engine-written) slots on the instance;
//!   every public member is a prototype accessor, so page script cannot
//!   forge or drift the state a method reads.
//! * `open(method, url, async?, user?, password?)` validates the method
//!   token, refuses the forbidden methods, refuses a `false` `async`
//!   flag (this engine has no synchronous XHR), resolves the URL against
//!   the context's base URL, and resets the request state.
//! * `setRequestHeader(name, value)` with the spec's token/value gates
//!   and the forbidden-header list (silently ignored, as in browsers).
//! * `send(body?)`: string / `ArrayBuffer` / typed-array-view bodies,
//!   `GET`/`HEAD` bodies muted, the `text/plain;charset=UTF-8` default
//!   `Content-Type` for `POST`/`PUT`/`PATCH`.
//! * `abort()`, `timeout`, `withCredentials` (stored, not enforced),
//!   `readyState`, `status`, `statusText`, `responseText`, `response`,
//!   `responseType` (`""` | `"text"` | `"json"` | `"arraybuffer"`),
//!   `responseXML` (always `null`), `getAllResponseHeaders()`,
//!   `getResponseHeader()`.
//! * Events: the `on*` attributes (`onreadystatechange`, `onloadstart`,
//!   `onprogress`, `onload`, `onerror`, `ontimeout`, `onabort`,
//!   `onloadend`) *and* `addEventListener`/`removeEventListener`, all
//!   sharing one per-type listener list per instance.
//!
//! # Network: a hand-rolled HTTP/1.1 client, on its own thread
//!
//! This crate's dependency graph puts `bowser_net` *below* `bowser_js`,
//! but the private fetch pool in `bindings.rs` is not reachable from a
//! bindings island, and the mission forbids reaching for it. So each
//! `send()` moves its request onto a dedicated `std::thread` (2 MiB
//! stack, named `bowser-xhr-N`) that dials the URL's host with
//! `std::net::TcpStream`, writes the request head plus body, and parses
//! the server's reply with the module's own parser
//! ([`parse_response`]): status line, headers, body by
//! `Content-Length`, a `chunked` decoder for completeness, and the
//! `204`/`304` no-body rules. There is no connection pool, no
//! keep-alive (`Connection: close` is always sent), no redirect
//! following, no compression, and no TLS — an `https:` URL resolves to a
//! network error because `std` has no TLS. All documented divergences.
//!
//! # Completion delivery: a self-arming poll timer
//!
//! A worker thread cannot touch the heap. Finished outcomes park in
//! [`COMPLETED`], a process-wide `Mutex<HashMap>` keyed by
//! `(context, poll-callback)`, and `send()` arms a
//! [`POLL_INTERVAL_MS`]-millisecond timer on the page's event loop whose
//! callback id is the same key. [`try_run_xhr_task`] — the delivery
//! point the embedder chains into `BindingRunner::try_run_task` — looks
//! the key up on each fire: present means deliver the response, absent
//! means re-arm for another poll. `has_pending_work()` therefore stays
//! true for the whole flight, which is what keeps a headless pump
//! running until the request settles.
//!
//! Cancellation is an `Arc<AtomicBool>`; the thread checks it after the
//! socket op and drops its outcome instead of publishing it. The race is
//! closed from both sides: the abort path clears the flag's key *and*
//! every worker re-checks the flag after inserting, removing its own
//! entry when the request was cancelled underneath it.
//!
//! # Storage and GC
//!
//! Rust-side state holds **no `Gc` handles**: the per-context
//! [`XhrHost`] stores ids, timers, and an `Arc<AtomicBool>` per flight,
//! and in-flight instances are rooted through a hidden dense array on a
//! holder object hanging off the page global (the `bindings_idb` /
//! `bindings_blob` shape). At fire time the instance is recovered by
//! scanning that array for its hidden xhr id, and unrooted when its
//! dispatch starts.
//!
//! Response bodies live in the host table keyed by xhr id, capped by
//! [`MAX_STORED_RESPONSES`] with FIFO eviction: a freed JS instance
//! cannot release its entry (no finalization hook is reachable from a
//! bindings island — see the `WeakRef` module's `gc.rs` survey), so the
//! cap bounds exactly that growth. A re-`open()` drops the previous
//! body.
//!
//! # Caps and divergences
//!
//! * [`MAX_CONCURRENT_XHR`] = 16 flights per context; the 17th `send()`
//!   throws `TypeError`. Browsers have no such cap; this one bounds the
//!   worker threads and the host table.
//! * [`MAX_RESPONSE_BYTES`] = 8 MiB; a larger reply is a network error.
//! * [`MAX_REQUEST_BYTES`] = 8 MiB; a larger request body throws
//!   `TypeError` at `send()`.
//! * `readyState` never observes `LOADING` (3): the whole body arrives at
//!   once from the parser, so the sequence is `1 → 2 → 4`.
//! * `responseType = "blob"` throws: no `Blob` is wired into this island.
//! * `responseType = "document"` (and any unknown value) stores `""`,
//!   per the spec's "set to the empty string" step.
//! * `responseType` is *not* reset by `open()` (the spec says it is not
//!   either) but *is* reset by `abort()`'s state reset only for
//!   `readyState`; the response body is dropped.
//! * `responseType = "json"` parses through the realm's own
//!   `JSON.parse` (looked up at read time) instead of an internal
//!   parser: a page that replaces `JSON.parse` observes its own
//!   function. Unparseable bodies read back as `null`.
//! * `responseText` decodes as lossy UTF-8; the `charset` parameter of
//!   `Content-Type` is not consulted (`bowser_encoding` is reachable,
//!   but v1 keeps one decoder).
//! * `response` returns a real `ArrayBuffer` for `"arraybuffer"` (unlike
//!   `bindings_storage`'s `Response.arrayBuffer()`, which yields a
//!   `Uint8Array`).
//! * The event objects are plain inert objects — `{type, target,
//!   currentTarget, bubbles, cancelable, isTrusted, eventPhase}` plus
//!   `{lengthComputable, loaded, total}` on `progress` — with no
//!   `preventDefault`/`stopPropagation` machinery: the engine's real
//!   event wrappers are private to `bindings.rs`.
//! * `send()` on a `GET`/`HEAD` mutes the body, as the spec says; the
//!   `user`/`password` arguments of `open()` are accepted and ignored
//!   (no URL credential plumbing).
//! * `withCredentials` is stored and never enforced: this client sends no
//!   cookies at all (the jar lives in the private fetch path).
//! * A relative URL resolves against
//!   [`WebApis::base_url`](crate::bindings::WebApis) when the context is
//!   registered (production), and throws `SyntaxError` in a bare test
//!   heap.
//!
//! # WIRING (orchestrator)
//!
//! This is an unwired island. The orchestrator adds, and nothing else:
//!
//! * `lib.rs`: `mod bindings_xhr;` (with a doc line, alphabetical next
//!   to `bindings_url`).
//! * `bindings.rs`, in `install_web_apis_inner`:
//!   `crate::bindings_xhr::install_xhr(heap, global, ContextId(id), apis.event_loop.clone(), apis.invoker.clone())?;`
//! * `bindings.rs`, in `remove_context`:
//!   `crate::bindings_xhr::remove_xhr_context(id);`
//! * `bindings.rs`, in `BindingRunner::try_run_task`'s `Task::FireTimer`
//!   chain (after the treewalk/blob entries):
//!   `if crate::bindings_xhr::try_run_xhr_task(self.heap, ctx, task) { return true; }`

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::builtin_object_array::{call_function, is_callable, to_number};
use crate::builtin_reflect_proxy::{js_num, new_native_constructor, typed_array_parts};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global holding this module's holder
/// object: an ordinary object whose hidden dense [`OPEN_KEY`] array roots
/// every in-flight `XMLHttpRequest`.
const XHR_HOLDER_KEY: &str = "\u{0}bowser:xhr";

/// Hidden property on the holder naming its context.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:xhr-holder-ctx";

/// Hidden dense-array property on the holder indexing in-flight
/// instances in send order (the idb `open`-array shape).
const OPEN_KEY: &str = "\u{0}bowser:xhr-open";

/// Hidden per-instance context tag (also the brand check every native
/// runs: the engine writes it, and it is non-configurable).
const XHR_ID_KEY: &str = "\u{0}bowser:xhr-id";

/// Hidden `readyState` int (0..=4).
const XHR_STATE_KEY: &str = "\u{0}bowser:xhr-state";

/// Hidden send-flag bool: `send()` was called for the current open.
const XHR_SENT_KEY: &str = "\u{0}bowser:xhr-sent";

/// Hidden upper-case request method (ASCII-uppercased at `open()`).
const XHR_METHOD_KEY: &str = "\u{0}bowser:xhr-method";

/// Hidden serialized absolute request URL (fragment-free).
const XHR_URL_KEY: &str = "\u{0}bowser:xhr-url";

/// Hidden dense array of `[name, value, name, value, ...]` request
/// header pairs, in `setRequestHeader` order.
const XHR_HEADERS_KEY: &str = "\u{0}bowser:xhr-headers";

/// Hidden timeout in milliseconds (`0` = no timeout).
const XHR_TIMEOUT_KEY: &str = "\u{0}bowser:xhr-timeout";

/// Hidden `withCredentials` bool (stored, never enforced — see the module
/// docs).
const XHR_WITH_CREDENTIALS_KEY: &str = "\u{0}bowser:xhr-with-credentials";

/// Hidden `responseType` string.
const XHR_RESPONSE_TYPE_KEY: &str = "\u{0}bowser:xhr-response-type";

/// Per-instance, per-event-type hidden dense array of listener functions,
/// keyed `{LISTENERS_KEY_PREFIX}{type}` (the idb per-type shape). One list
/// per type, created on first registration.
const LISTENERS_KEY_PREFIX: &str = "\u{0}bowser:xhr-l:";

/// Per-instance, per-event-type hidden slot for the `on<type>` attribute.
/// Kept apart from [`LISTENERS_KEY_PREFIX`] so assigning `onload` cannot
/// destroy `addEventListener("load", ...)` registrations; the attribute
/// is dispatched before the list (see the module docs).
const ON_KEY_PREFIX: &str = "\u{0}bowser:xhr-on:";

/// Every event type this module dispatches, in listener-installation
/// order. `readystatechange` is first because it is the one every state
/// transition fires.
const EVENT_TYPES: [&str; 8] = [
    "readystatechange",
    "loadstart",
    "progress",
    "load",
    "error",
    "timeout",
    "abort",
    "loadend",
];

/// Base offset of this module's callback ids. Sits above the blob
/// module's `0x8000_0000`; every live module's ids stay disjoint (see
/// `bindings_timers`'s id-space convention). Ids at and above
/// `0x8000_0000` exceed `i32::MAX`, so they *store* as negative `Int`
/// values — every comparison goes through `as u32`, the round-trip the
/// idb/blob modules use.
pub const FIRST_XHR_CALLBACK_ID: u32 = 0x9000_0000;

/// How often an in-flight request re-arms its completion poll, in
/// milliseconds. Small enough that loopback replies land within a frame,
/// large enough not to spin a headless pump.
const POLL_INTERVAL_MS: u64 = 4;

/// Concurrent flights per context: the 17th `send()` throws. See the
/// module docs' caps section.
pub const MAX_CONCURRENT_XHR: usize = 16;

/// Largest reply body this client will buffer, in bytes. A bigger reply
/// is reported as a network error rather than growing without bound.
pub const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Largest request body `send()` will accept, in bytes.
pub const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;

/// Retained response bodies per context, with FIFO eviction. Bounds the
/// host table's growth for instances the collector freed (see the module
/// docs' storage section).
const MAX_STORED_RESPONSES: usize = 64;

/// Thread stack size for a request worker: the parser recurses nowhere
/// and the buffers are heap-allocated, so 2 MiB is generous.
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;
// ---------------------------------------------------------------------------
// Wire-level outcome types
// ---------------------------------------------------------------------------

/// A completed response as the worker thread produced it: pure data, so it
/// can cross the thread boundary and sit in [`COMPLETED`].
#[derive(Clone, Debug)]
struct ResponseData {
    /// HTTP status code from the status line.
    status: u16,
    /// Status text from the status line (`"OK"`, `""` when the server sent
    /// none).
    status_text: String,
    /// Response header fields in arrival order, names lowercased (the
    /// `getAllResponseHeaders` serialization sorts them).
    headers: Vec<(String, String)>,
    /// The (already de-chunked) body bytes.
    body: Vec<u8>,
}

/// What a worker thread publishes when the request finishes: `Ok` carries
/// the response, `Err` a human-readable network-failure reason.
type Outcome = Result<ResponseData, String>;

/// Finished requests waiting for their poll to notice, keyed by
/// `(context, poll-callback)`. A `OnceLock` because the worker threads are
/// per-send `std::thread`s with no host access; the mutex is held only for
/// the insert / take, never across heap work.
fn completed_table() -> &'static Mutex<HashMap<(u32, u32), Outcome>> {
    static COMPLETED: OnceLock<Mutex<HashMap<(u32, u32), Outcome>>> = OnceLock::new();
    COMPLETED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// One in-flight request. Holds no `Gc` handles — the instance is rooted
/// through the holder's [`OPEN_KEY`] array and recovered by [`XHR_ID_KEY`]
/// at fire time.
struct InFlight {
    /// The instance's hidden id (the holder lookup key).
    xhr: u32,
    /// The armed completion poll.
    timer: TimerId,
    /// The armed timeout timer, when `timeout > 0`.
    timeout_timer: Option<TimerId>,
    /// Shared with the worker thread: set means "the page gave up on
    /// this request, drop the outcome instead of publishing it".
    cancel: Arc<AtomicBool>,
}

/// Per-page XHR state, keyed by context id: the in-flight map, the
/// response table, and the host anchors every native resolves state
/// through.
struct XhrHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Poll callback → flight.
    pending: HashMap<u32, InFlight>,
    /// Instance id → poll callback (so `abort()`/`open()` find the flight).
    by_xhr: HashMap<u32, u32>,
    /// Timeout callback → poll callback.
    timeouts: HashMap<u32, u32>,
    /// Instance id → the retained response body/status.
    responses: HashMap<u32, ResponseData>,
    /// FIFO order over `responses`, for the [`MAX_STORED_RESPONSES`] cap.
    response_order: VecDeque<u32>,
    next_id: u32,
    next_callback: u32,
}

impl XhrHost {
    /// Next instance id (dense, never reused).
    fn next_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = id.wrapping_add(1);
        id
    }

    /// Next callback id in this module's space; wraps back to
    /// [`FIRST_XHR_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_XHR_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }

    /// Record a response body under `xhr`, evicting the oldest entry when
    /// the table is full.
    fn store_response(&mut self, xhr: u32, data: ResponseData) {
        if self.responses.insert(xhr, data).is_none() {
            self.response_order.push_back(xhr);
        }
        while self.response_order.len() > MAX_STORED_RESPONSES {
            if let Some(old) = self.response_order.pop_front() {
                self.responses.remove(&old);
            }
        }
    }

    /// Drop a retained response (a re-`open()` invalidates it).
    fn drop_response(&mut self, xhr: u32) {
        self.responses.remove(&xhr);
        self.response_order.retain(|id| *id != xhr);
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, XhrHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install the `XMLHttpRequest` constructor and its prototype on the
/// page's global object.
///
/// `event_loop` carries the completion polls and the timeout timers;
/// `invoker` runs the registered listeners. The argument pair matches
/// [`install_blob`](crate::bindings_blob::install_blob).
///
/// Reinstalling for an installed `ctx` replaces the host (pending timers
/// of the previous host are cancelled by
/// [`remove_xhr_context`](remove_xhr_context)); install once per fresh
/// [`ContextId`].
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs).
pub(crate) fn install_xhr(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: an ordinary object whose hidden dense array roots every
    // in-flight instance (the idb holder shape; reachable from the
    // global, so everything under it survives collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let open = heap.new_dense_array()?;
        heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(open)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(
            global,
            XHR_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            XhrHost {
                event_loop,
                invoker,
                global,
                pending: HashMap::new(),
                by_xhr: HashMap::new(),
                timeouts: HashMap::new(),
                responses: HashMap::new(),
                response_order: VecDeque::new(),
                next_id: 0,
                next_callback: FIRST_XHR_CALLBACK_ID,
            },
        );
    });

    // The constructor: a native ctor (so `IsConstructor` holds and `new`
    // reaches it through `active_new_target`), plus the prototype with
    // every accessor and method.
    let ctor = new_native_constructor(heap, "XMLHttpRequest", n_xhr_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            // The prototype's parent is the realm's `Object.prototype`
            // when one exists (a bare test heap leaves the fresh object's
            // null prototype).
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            def_native(heap, proto, "open", n_open)?;
            def_native(heap, proto, "setRequestHeader", n_set_request_header)?;
            def_native(heap, proto, "send", n_send)?;
            def_native(heap, proto, "abort", n_abort)?;
            def_native(
                heap,
                proto,
                "getAllResponseHeaders",
                n_get_all_response_headers,
            )?;
            def_native(heap, proto, "getResponseHeader", n_get_response_header)?;
            def_native(heap, proto, "addEventListener", n_add_listener)?;
            def_native(heap, proto, "removeEventListener", n_remove_listener)?;
            def_accessor(heap, proto, "readyState", n_ready_state_get, n_readonly_set)?;
            def_accessor(heap, proto, "status", n_status_get, n_readonly_set)?;
            def_accessor(heap, proto, "statusText", n_status_text_get, n_readonly_set)?;
            def_accessor(
                heap,
                proto,
                "responseText",
                n_response_text_get,
                n_readonly_set,
            )?;
            def_accessor(
                heap,
                proto,
                "responseXML",
                n_response_xml_get,
                n_readonly_set,
            )?;
            def_accessor(heap, proto, "response", n_response_get, n_readonly_set)?;
            def_accessor(
                heap,
                proto,
                "responseType",
                n_response_type_get,
                n_response_type_set,
            )?;
            def_accessor(heap, proto, "timeout", n_timeout_get, n_timeout_set)?;
            def_accessor(
                heap,
                proto,
                "withCredentials",
                n_with_credentials_get,
                n_with_credentials_set,
            )?;
            for ty in EVENT_TYPES {
                let (get, set) = handler_pair(ty);
                def_accessor(heap, proto, handler_name(ty), get, set)?;
            }
            define_to_string_tag(heap, proto, "XMLHttpRequest")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(
            global,
            "XMLHttpRequest",
            Property::data(Value::Object(ctor)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// The `on<type>` attribute name for an event type.
fn handler_name(ty: &str) -> &'static str {
    match ty {
        "readystatechange" => "onreadystatechange",
        "loadstart" => "onloadstart",
        "progress" => "onprogress",
        "load" => "onload",
        "error" => "onerror",
        "timeout" => "ontimeout",
        "abort" => "onabort",
        _ => "onloadend",
    }
}

/// The `on<type>` accessor pair for an event type. A table of function
/// pointers because `def_accessor` takes plain `NativeFn`s and the eight
/// handlers differ only by the type string they read.
fn handler_pair(ty: &str) -> (crate::value::NativeFn, crate::value::NativeFn) {
    fn get_rs(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "readystatechange")
    }
    fn set_rs(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "readystatechange", a)
    }
    fn get_ls(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "loadstart")
    }
    fn set_ls(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "loadstart", a)
    }
    fn get_pg(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "progress")
    }
    fn set_pg(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "progress", a)
    }
    fn get_ld(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "load")
    }
    fn set_ld(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "load", a)
    }
    fn get_er(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "error")
    }
    fn set_er(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "error", a)
    }
    fn get_to(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "timeout")
    }
    fn set_to(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "timeout", a)
    }
    fn get_ab(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "abort")
    }
    fn set_ab(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "abort", a)
    }
    fn get_le(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "loadend")
    }
    fn set_le(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "loadend", a)
    }
    match ty {
        "readystatechange" => (get_rs, set_rs),
        "loadstart" => (get_ls, set_ls),
        "progress" => (get_pg, set_pg),
        "load" => (get_ld, set_ld),
        "error" => (get_er, set_er),
        "timeout" => (get_to, set_to),
        "abort" => (get_ab, set_ab),
        _ => (get_le, set_le),
    }
}

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key (the
/// `bindings_blob` twin — the builtin one is private to its module).
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag_str = heap.alloc_str(tag)?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag_str),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Tear down a context's XHR state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every in-flight worker (through its cancel flag) and
/// every armed timer, drops the response table, and forgets the host.
/// Safe for a context that never installed XHR, and idempotent.
pub(crate) fn remove_xhr_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for flight in host.pending.values() {
            host.event_loop.clear_timeout(flight.timer);
            if let Some(t) = flight.timeout_timer {
                host.event_loop.clear_timeout(t);
            }
        }
        // The workers still hold their sockets; setting the flag makes
        // each one drop its result instead of publishing it (and a worker
        // that publishes anyway is scrubbed by the sweep below).
        for flight in host.pending.values() {
            flight.cancel.store(true, Ordering::SeqCst);
        }
        clear_published_for(ctx.0);
    }
}

/// Drop every parked outcome for `ctx` (teardown path: nothing will ever
/// poll them).
fn clear_published_for(ctx: u32) {
    if let Ok(mut table) = completed_table().lock() {
        table.retain(|(c, _), _| *c != ctx);
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids so the embedder's runner can chain
/// this after [`try_run_blob_task`](crate::bindings_blob::try_run_blob_task).
///
/// Two of this module's timers land here: the completion poll (the
/// callback is a key into [`completed_table`]) and the timeout timer.
pub(crate) fn try_run_xhr_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Which of ours is it? Both maps are consulted under one borrow and
    // the answer copied out, so no host borrow is held across heap work
    // or JS invocation (a listener may re-enter `open()`/`send()`).
    enum Kind {
        Poll,
        Timeout(u32),
        Foreign,
    }
    let kind = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let Some(h) = hosts.get_mut(&ctx.0) else {
            return Kind::Foreign;
        };
        if h.pending.contains_key(&callback) {
            return Kind::Poll;
        }
        match h.timeouts.get(&callback) {
            Some(poll) => Kind::Timeout(*poll),
            None => Kind::Foreign,
        }
    });
    match kind {
        Kind::Foreign => false,
        Kind::Timeout(poll) => {
            fire_timeout(heap, ctx, callback, poll);
            true
        }
        Kind::Poll => {
            poll_completion(heap, ctx, callback);
            true
        }
    }
}

/// Run `f` against the calling context's [`XhrHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut XhrHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("XMLHttpRequest: context is gone"))
    })
}

/// The XHR holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(XHR_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("XMLHttpRequest: context is gone")),
        },
        None => Err(err_type("XMLHttpRequest: context is gone")),
    }
}

/// Find the instance whose hidden id matches `xhr` by scanning the
/// holder's open array (the handle lives only in the heap, never in
/// Rust-side state).
fn find_instance(heap: &Heap, ctx: ContextId, xhr: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx).ok()?;
    let Value::Object(open) = heap.get_property(holder, Wtf8::from_str(OPEN_KEY))?.value else {
        return None;
    };
    let len = heap.dense_len(open);
    for i in 0..len {
        let Some(Value::Object(inst)) = heap.dense_get(open, i) else {
            continue;
        };
        if read_hidden_int(heap, inst, XHR_ID_KEY) == Some(xhr as i32) {
            return Some(inst);
        }
    }
    None
}

/// Remove a fired instance from the holder's open array (page code may
/// keep its own reference; the holder's job ends at the delivery). The
/// dense store has no in-place delete, so the array is rebuilt without
/// the entry (the `removeEventListener` rebuild idiom).
fn unroot_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let open = match heap.get_property(holder, Wtf8::from_str(OPEN_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(err_type("XMLHttpRequest: context is gone")),
        },
        None => return Err(err_type("XMLHttpRequest: context is gone")),
    };
    let len = heap.dense_len(open);
    let mut found = false;
    for i in 0..len {
        if let Some(Value::Object(o)) = heap.dense_get(open, i)
            && o == inst
        {
            found = true;
            break;
        }
    }
    if !found {
        return Ok(());
    }
    let fresh = heap.new_dense_array()?;
    for i in 0..len {
        if let Some(v) = heap.dense_get(open, i) {
            if let Value::Object(o) = v
                && o == inst
            {
                continue;
            }
            heap.dense_push(fresh, v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
    }
    heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(fresh)))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(())
}

/// Root a just-built instance in the holder's open array.
fn root_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let Value::Object(open) = heap
        .get_property(holder, Wtf8::from_str(OPEN_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null)
    else {
        return Err(err_type("XMLHttpRequest: context is gone"));
    };
    heap.dense_push(open, Value::Object(inst))
        .map_err(|_| NativeError::OutOfMemory)
}
// ---------------------------------------------------------------------------
// Instance construction and brand helpers
// ---------------------------------------------------------------------------

/// `new XMLHttpRequest()`: resolve the realm and prototype through
/// `new.target` (the `bindings_blob` ctor shape) and build the instance.
///
/// Called without `new` fails the `new.target` gate (`TypeError`); the
/// constructor takes no arguments (the WebIDL `length` is 0).
fn n_xhr_ctor(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_context(heap, "XMLHttpRequest")?;
    let proto = ctor_proto(heap);
    let id = host(ctx.0, |h| h.next_id())?;
    let inst = build_instance(heap, ctx, id, proto)?;
    Ok(Value::Object(inst))
}

/// The realm id baked onto the constructor at install, reached through
/// `new.target` (a constructor call has no receiver to mine).
fn ctor_context(heap: &Heap, what: &str) -> Result<ContextId, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(err_type(format!(
            "{what}: constructor called without new.target (use new)"
        )));
    };
    match heap.get_property(ctor, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(ContextId(id as u32)),
            _ => Err(err_type(format!(
                "{what}: constructor called with invalid context"
            ))),
        },
        None => Err(err_type(format!(
            "{what}: constructor called without a context"
        ))),
    }
}

/// The prototype link for a construction: `new.target.prototype` when it
/// names an object (keeps `Reflect.construct` and subclasses honest), else
/// `None` (a bare heap's null-prototype shape).
fn ctor_proto(heap: &Heap) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    None
}

/// Build one `XMLHttpRequest` in its `UNSENT` state: hidden id/state
/// slots, the request-header pair array, and the defaults every getter
/// reads. The public members live on the prototype.
fn build_instance(
    heap: &mut Heap,
    ctx: ContextId,
    id: u32,
    proto: Option<Gc<Object>>,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(obj, Value::Object(p));
        }
        def_hidden(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, obj, XHR_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, obj, XHR_STATE_KEY, Value::Int(0))?;
        def_hidden(heap, obj, XHR_SENT_KEY, Value::Bool(false))?;
        let empty = heap.alloc_str("")?;
        def_hidden(heap, obj, XHR_METHOD_KEY, Value::Str(empty))?;
        def_hidden(heap, obj, XHR_URL_KEY, Value::Str(empty))?;
        def_hidden(heap, obj, XHR_RESPONSE_TYPE_KEY, Value::Str(empty))?;
        let headers = heap.new_dense_array()?;
        def_hidden(heap, obj, XHR_HEADERS_KEY, Value::Object(headers))?;
        def_hidden(heap, obj, XHR_TIMEOUT_KEY, Value::Int(0))?;
        def_hidden(heap, obj, XHR_WITH_CREDENTIALS_KEY, Value::Bool(false))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(obj)
}

/// A hidden (non-enumerable, non-configurable, engine-writable) data slot.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        key,
        Property {
            value: val,
            writable: true,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(NativeError::from)
}

/// Overwrite one hidden slot (the slot already exists, so this is a plain
/// write with no shape transition).
fn set_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    def_hidden(heap, obj, key, val)
}

/// Read a hidden int property, `None` when absent or not an int.
fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(i) => Some(i),
            _ => None,
        },
        None => None,
    }
}

/// Read a hidden string property, `None` when absent or not a string.
fn read_hidden_str(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<String> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Str(s) => Some(s.as_wtf8().to_string()),
            _ => None,
        },
        None => None,
    }
}

/// Read a hidden bool property, `None` when absent or not a bool.
fn read_hidden_bool(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<bool> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Bool(b) => Some(b),
            _ => None,
        },
        None => None,
    }
}

/// The receiver's `(context, instance id)` off its hidden slots: the brand
/// check every native runs (the slots are engine-written and
/// non-configurable, so a forged plain object fails it).
fn brand(heap: &Heap, this: Value, what: &str) -> Result<(ContextId, u32), NativeError> {
    let Value::Object(o) = this else {
        return Err(err_type(format!("XMLHttpRequest.{what}: invalid receiver")));
    };
    let ctx = read_hidden_int(heap, o, CTX_KEY)
        .ok_or_else(|| err_type(format!("XMLHttpRequest.{what}: invalid receiver")))?;
    let id = read_hidden_int(heap, o, XHR_ID_KEY)
        .ok_or_else(|| err_type(format!("XMLHttpRequest.{what}: invalid receiver")))?;
    Ok((ContextId(ctx as u32), id as u32))
}

/// The receiver's current `readyState`.
fn state_of(heap: &Heap, o: Gc<Object>) -> i32 {
    read_hidden_int(heap, o, XHR_STATE_KEY).unwrap_or(0)
}

/// Set `readyState` and fire `readystatechange` (the spec's "set state"
/// step: the slot is written *before* the event, so a listener reading
/// `readyState` inside its own callback sees the new value).
fn set_state(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>, state: i32) {
    if set_hidden(heap, inst, XHR_STATE_KEY, Value::Int(state)).is_err() {
        return;
    }
    fire_event(heap, ctx, inst, "readystatechange", 0, 0);
}

/// The readonly no-op setter every attribute pairs with: assignments are
/// silently ignored in sloppy mode and throw in strict mode (the
/// engine-wide `n_readonly_set` convention; that native is private to
/// `bindings.rs`, so this is the module's twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// open / setRequestHeader / send / abort
// ---------------------------------------------------------------------------

/// `open(method, url, async?, user?, password?)`.
///
/// * `method` must be an HTTP token; `CONNECT`/`TRACK`/`TRACE` throw.
/// * `async === false` throws: this engine has no synchronous XHR.
/// * `url` resolves against the context's base URL; an unparseable URL is
///   a `SyntaxError`.
/// * `user`/`password` are accepted and ignored (no credential plumbing).
///
/// Any in-flight request is cancelled **silently** (no events), the
/// previous response body is dropped, header registrations are cleared,
/// and the instance lands in `OPENED` with a `readystatechange` fire.
fn n_open(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "open")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    // Method: a token, uppercased; the forbidden trio throws.
    let raw_method = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if !is_token(&raw_method) {
        return Err(err_type(format!(
            "Failed to execute 'open' on 'XMLHttpRequest': '{}' is not a valid HTTP method.",
            raw_method
        )));
    }
    let method = raw_method.to_ascii_uppercase();
    if matches!(method.as_str(), "CONNECT" | "TRACK" | "TRACE") {
        return Err(err_type(format!(
            "Failed to execute 'open' on 'XMLHttpRequest': '{}' HTTP method is unsupported.",
            method
        )));
    }
    // Async flag: absent means true; `false` is unsupported here.
    if let Some(flag) = args.get(2)
        && !flag.is_truthy()
        && !flag.is_undefined()
    {
        return Err(err_type(
            "Failed to execute 'open' on 'XMLHttpRequest': Synchronous requests are not supported.",
        ));
    }
    // URL resolution against the context's base URL.
    let raw_url = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    let base = crate::bindings::web_apis(ctx).map(|apis| apis.borrow().base_url.clone());
    let parsed = bowser_url::parse(&raw_url, base.as_ref())
        .map_err(|e| NativeError::SyntaxError(format!("XMLHttpRequest.open: invalid URL: {e}")))?;

    // Silent cancel of anything in flight (the spec terminates the fetch
    // without firing events), then the state reset.
    cancel_flight(heap, ctx, id, false);
    let serialized = parsed.serialize_without_fragment();
    let method_str = heap
        .alloc_str(&method)
        .map_err(|_| NativeError::OutOfMemory)?;
    let url_str = heap
        .alloc_str(&serialized)
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, this, |heap| {
        set_hidden(heap, inst, XHR_METHOD_KEY, Value::Str(method_str))?;
        set_hidden(heap, inst, XHR_URL_KEY, Value::Str(url_str))?;
        set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(false))?;
        let fresh = heap.new_dense_array()?;
        set_hidden(heap, inst, XHR_HEADERS_KEY, Value::Object(fresh))?;
        Ok::<(), NativeError>(())
    })?;
    set_state(heap, ctx, inst, 1);
    Ok(Value::Undefined)
}

/// `setRequestHeader(name, value)`.
///
/// Runs only while `OPENED` and unsent (`TypeError` otherwise, the spec's
/// `InvalidStateError`); rejects a non-token name and a value carrying
/// control bytes other than HTAB; silently ignores the forbidden header
/// names (browsers do the same, so page code cannot observe the refusal).
/// Duplicate names accumulate, per the spec.
fn n_set_request_header(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, _id) = brand(heap, this, "setRequestHeader")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    if state_of(heap, inst) != 1 || read_hidden_bool(heap, inst, XHR_SENT_KEY) == Some(true) {
        return Err(err_type(
            "Failed to execute 'setRequestHeader' on 'XMLHttpRequest': The object's state must be OPENED.",
        ));
    }
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let mut value = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    if !is_token(&name) {
        return Err(err_type(
            "Failed to execute 'setRequestHeader' on 'XMLHttpRequest': Invalid name",
        ));
    }
    trim_ows(&mut value);
    if !is_valid_header_value(&value) {
        return Err(err_type(
            "Failed to execute 'setRequestHeader' on 'XMLHttpRequest': Invalid value",
        ));
    }
    if is_forbidden_request_header(&name) {
        return Ok(Value::Undefined);
    }
    let _ = ctx;
    let Value::Object(pairs) = heap
        .get_property(inst, Wtf8::from_str(XHR_HEADERS_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null)
    else {
        return Err(err_type("XMLHttpRequest: context is gone"));
    };
    with_temp_root(heap, Value::Object(pairs), |heap| {
        let n = heap.alloc_str(&name)?;
        let v = heap.alloc_str(&value)?;
        heap.dense_push(pairs, Value::Str(n))
            .map_err(|_| NativeError::OutOfMemory)?;
        heap.dense_push(pairs, Value::Str(v))
            .map_err(|_| NativeError::OutOfMemory)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Undefined)
}

/// `send(body?)`.
///
/// Body conversions: string → UTF-8 (lone surrogates replaced),
/// `ArrayBuffer` → its whole store, typed-array view → its live span;
/// `null`/`undefined` → no body; anything else throws. `GET`/`HEAD`
/// bodies are muted. Fires `loadstart` synchronously, then hands the
/// request to a worker thread.
fn n_send(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "send")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    if state_of(heap, inst) != 1 || read_hidden_bool(heap, inst, XHR_SENT_KEY) == Some(true) {
        return Err(err_type(
            "Failed to execute 'send' on 'XMLHttpRequest': The object's state must be OPENED.",
        ));
    }
    let method = read_hidden_str(heap, inst, XHR_METHOD_KEY).unwrap_or_default();
    let url = read_hidden_str(heap, inst, XHR_URL_KEY).unwrap_or_default();
    let mut body = body_bytes(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let mut body_content_type: Option<String> = None;
    if let Some((_, ty)) = &body {
        body_content_type = ty.clone();
    }
    if matches!(method.as_str(), "GET" | "HEAD") {
        body = None;
        body_content_type = None;
    }
    if let Some((b, _)) = &body
        && b.len() > MAX_REQUEST_BYTES
    {
        return Err(err_type(format!(
            "Failed to execute 'send' on 'XMLHttpRequest': The request body exceeds {MAX_REQUEST_BYTES} bytes."
        )));
    }
    // Header pairs, plus the spec's default Content-Type for the methods
    // that carry a body.
    let mut header_pairs = header_pairs_of(heap, inst);
    // Multipart bodies carry a load-bearing `boundary` parameter in
    // `body_content_type`; a FormData body must get its Content-Type
    // header regardless of the method (e.g. `send(fd)` after
    // `open("DELETE", ...)`). Strings keep the spec's method gate.
    let carries_body = (body_content_type.is_some()
        || matches!(method.as_str(), "POST" | "PUT" | "PATCH"))
        && body.as_ref().is_some_and(|(b, _)| !b.is_empty());
    if carries_body
        && !header_pairs
            .iter()
            .any(|(n, _)| n.eq_ignore_ascii_case("content-type"))
    {
        header_pairs.push((
            "Content-Type".to_string(),
            body_content_type.unwrap_or_else(|| "text/plain;charset=UTF-8".to_string()),
        ));
    }
    // Concurrency cap before any state lands.
    let over_cap = host(ctx.0, |h| h.pending.len() >= MAX_CONCURRENT_XHR)?;
    if over_cap {
        return Err(err_type(format!(
            "XMLHttpRequest: this context already has {MAX_CONCURRENT_XHR} requests in flight"
        )));
    }
    // Arm the poll and the optional timeout, and record the flight.
    let cancel = Arc::new(AtomicBool::new(false));
    let timeout_ms = read_hidden_int(heap, inst, XHR_TIMEOUT_KEY)
        .unwrap_or(0)
        .max(0) as u64;
    let poll = host(ctx.0, |h| {
        let poll = h.next_callback();
        let timer = h.event_loop.set_timeout(poll, POLL_INTERVAL_MS);
        let timeout_timer = if timeout_ms > 0 {
            let tcb = h.next_callback();
            let t = h.event_loop.set_timeout(tcb, timeout_ms);
            h.timeouts.insert(tcb, poll);
            Some(t)
        } else {
            None
        };
        h.pending.insert(
            poll,
            InFlight {
                xhr: id,
                timer,
                timeout_timer,
                cancel: Arc::clone(&cancel),
            },
        );
        h.by_xhr.insert(id, poll);
        poll
    })?;
    // The delivery path recovers the instance by scanning the holder's
    // open array for its hidden id (no Gc handle crosses a thread
    // boundary), so root it now — the `id` stamped at construction is
    // the one `find_instance` matches.
    root_instance(heap, ctx, inst)?;
    set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(true))?;
    // `loadstart` fires synchronously from `send()` (the spec's
    // "handle the fetch" step ordering).
    fire_event(heap, ctx, inst, "loadstart", 0, 0);
    spawn_worker(
        (ctx.0, poll),
        method,
        url,
        header_pairs,
        body.map(|(bytes, _)| bytes),
        Arc::clone(&cancel),
    );
    Ok(Value::Undefined)
}

/// `abort()`.
///
/// A flight in progress is cancelled (the worker drops its outcome) and
/// the spec's "request error steps for `abort`" run: `readystatechange`
/// (state `DONE`), `progress`, `abort`, `loadend`. With nothing in flight,
/// a completed request is reset to `UNSENT` with no events (spec step 3).
fn n_abort(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "abort")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    cancel_flight(heap, ctx, id, true);
    if state_of(heap, inst) != 0 {
        set_hidden(heap, inst, XHR_STATE_KEY, Value::Int(0))?;
        set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(false))?;
    }
    Ok(Value::Undefined)
}

/// Cancel the instance's in-flight request, if any. Returns whether a
/// flight was cancelled. When `events` is set the abort error steps run
/// (with the state already advanced to `DONE`); otherwise the cancel is
/// silent (`open()`'s reset).
fn cancel_flight(heap: &mut Heap, ctx: ContextId, id: u32, events: bool) {
    let Some(_poll) = take_flight(ctx, id) else {
        return;
    };
    if events {
        // The instance is still rooted (it is removed below), so the
        // event dispatch can safely allocate.
        if let Some(inst) = find_instance(heap, ctx, id) {
            let _ = unroot_instance(heap, ctx, inst);
            set_hidden(heap, inst, XHR_STATE_KEY, Value::Int(4)).ok();
            // No `progress` here: the spec's request error steps fire
            // `readystatechange` (state → DONE), the named error event,
            // and `loadend` — nothing else.
            fire_event(heap, ctx, inst, "readystatechange", 0, 0);
            fire_event(heap, ctx, inst, "abort", 0, 0);
            fire_event(heap, ctx, inst, "loadend", 0, 0);
            let _ = set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(false));
        }
    }
}

/// Remove `id`'s flight from the host, cancel its worker, and clear all
/// of its timers. Returns `(poll callback, ())` when a flight existed.
fn take_flight(ctx: ContextId, id: u32) -> Option<(u32, ())> {
    let poll = host(ctx.0, |h| h.by_xhr.remove(&id)).ok().flatten()?;
    host(ctx.0, |h| {
        if let Some(flight) = h.pending.remove(&poll) {
            h.event_loop.clear_timeout(flight.timer);
            if let Some(t) = flight.timeout_timer {
                h.event_loop.clear_timeout(t);
            }
            flight.cancel.store(true, Ordering::SeqCst);
        }
        h.timeouts.retain(|_, p| *p != poll);
        h.drop_response(id);
    })
    .ok()?;
    if let Ok(mut table) = completed_table().lock() {
        table.remove(&(ctx.0, poll));
    }
    Some((poll, ()))
}

/// Read the request-header pair array back as owned `(name, value)`
/// strings.
fn header_pairs_of(heap: &Heap, inst: Gc<Object>) -> Vec<(String, String)> {
    let Some(Value::Object(pairs)) = heap
        .get_property(inst, Wtf8::from_str(XHR_HEADERS_KEY))
        .map(|p| p.value)
    else {
        return Vec::new();
    };
    let len = heap.dense_len(pairs);
    let mut out = Vec::with_capacity(len as usize / 2);
    let mut i = 0;
    while i + 1 < len {
        let name = match heap.dense_get(pairs, i) {
            Some(Value::Str(s)) => s.as_wtf8().to_string(),
            _ => break,
        };
        let value = match heap.dense_get(pairs, i + 1) {
            Some(Value::Str(s)) => s.as_wtf8().to_string(),
            _ => break,
        };
        out.push((name, value));
        i += 2;
    }
    out
}

/// Convert a `send()` body argument to bytes: string → UTF-8 (lossy for
/// lone surrogates), `ArrayBuffer` → whole store, typed-array view → live
/// byte span (clamped against a detached or shrunk buffer — the
/// `getRandomValues` resolution discipline, never a read into freed
/// bytes). `null`/`undefined` mean "no body".
type BodyBytes = (Vec<u8>, Option<String>);

fn body_bytes(heap: &mut Heap, arg: Value) -> Result<Option<BodyBytes>, NativeError> {
    match arg {
        Value::Undefined | Value::Null => Ok(None),
        Value::Str(s) => Ok(Some((
            s.as_wtf8().to_utf8_lossy().into_owned().into_bytes(),
            None,
        ))),
        Value::Object(o) => match object_kind(o) {
            ObjectKind::ArrayBuffer => Ok(Some((
                heap.object_bytes(o).map(<[u8]>::to_vec).unwrap_or_default(),
                None,
            ))),
            ObjectKind::TypedArrayView { .. } => {
                let Some((buffer, byte_offset, len_elems, etype)) = typed_array_parts(heap, o)
                else {
                    return Err(err_type("XMLHttpRequest.send: invalid typed array body"));
                };
                let buf_len = heap
                    .object_bytes(buffer)
                    .map(|b| b.len() as u64)
                    .unwrap_or(0);
                let span = len_elems
                    .saturating_mul(etype.size() as u64)
                    .min(buf_len.saturating_sub(byte_offset)) as usize;
                let start = byte_offset as usize;
                let end = start + span;
                Ok(Some((
                    heap.object_bytes(buffer)
                        .map(|b| b[start..end].to_vec())
                        .unwrap_or_default(),
                    None,
                )))
            }
            _ => {
                // FormData: multipart/form-data through the sibling seam.
                if let Some(r) = crate::bindings_form_data::multipart_body_of(heap, arg) {
                    let body = r?;
                    let ty = body.content_type();
                    return Ok(Some((body.bytes, Some(ty))));
                }
                Err(err_type(
                    "Failed to execute 'send' on 'XMLHttpRequest': The provided value is not of type '(ArrayBufferView or ArrayBuffer or string)'.",
                ))
            }
        },
        _ => Err(err_type(
            "Failed to execute 'send' on 'XMLHttpRequest': The provided value is not of type '(ArrayBufferView or ArrayBuffer or string)'.",
        )),
    }
}
// ---------------------------------------------------------------------------
// Enumerability helpers (token / OWS / forbidden headers)
// ---------------------------------------------------------------------------

/// Is `s` an HTTP token (RFC 9110 `tchar`+)? Byte-level, so non-ASCII
/// fails immediately.
fn is_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_tchar_byte)
}

/// One `tchar`: `!#$%&'*+-.^_`|~`, DIGIT, ALPHA.
fn is_tchar_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Strip HTTP optional whitespace from both ends of a header value, in
/// place.
fn trim_ows(s: &mut String) {
    let trimmed = s
        .trim_matches(|c: char| matches!(c, ' ' | '\t'))
        .to_string();
    *s = trimmed;
}

/// A header value may not carry control bytes other than HTAB (and no
/// bare CR/LF, which the token-level check below rules out anyway).
fn is_valid_header_value(s: &str) -> bool {
    s.bytes().all(|b| b == b'\t' || (0x20..=0x7E).contains(&b))
}

/// The spec's forbidden request-header names, plus the browser-implied
/// `Proxy-`/`Sec-` prefixes. Matched case-insensitively.
fn is_forbidden_request_header(name: &str) -> bool {
    const FORBIDDEN: [&str; 17] = [
        "accept-charset",
        "accept-encoding",
        "access-control-request-headers",
        "access-control-request-method",
        "connection",
        "content-length",
        "cookie",
        "cookie2",
        "date",
        "dnt",
        "expect",
        "host",
        "keep-alive",
        "origin",
        "referer",
        "te",
        "trailer",
    ];
    let lower = name.to_ascii_lowercase();
    if FORBIDDEN.contains(&lower.as_str()) {
        return true;
    }
    if lower.starts_with("proxy-") || lower.starts_with("sec-") {
        return true;
    }
    matches!(lower.as_str(), "transfer-encoding" | "upgrade" | "via")
}

// ---------------------------------------------------------------------------
// Response delivery: poll, timeout, event dispatch
// ---------------------------------------------------------------------------

/// One completion poll fired. Present in [`completed_table`] means the
/// request finished — deliver it; absent means keep polling (unless the
/// flight already vanished, in which case the timer is simply dropped).
fn poll_completion(heap: &mut Heap, ctx: ContextId, poll: u32) {
    let parked = completed_table()
        .lock()
        .ok()
        .and_then(|mut t| t.remove(&(ctx.0, poll)));
    let Some(outcome) = parked else {
        // Still in flight: re-arm for another interval, recording the new
        // timer id so teardown cancels the live one (the old id fired).
        let armed = host(ctx.0, |h| {
            if !h.pending.contains_key(&poll) {
                return false;
            }
            let timer = h.event_loop.set_timeout(poll, POLL_INTERVAL_MS);
            if let Some(flight) = h.pending.get_mut(&poll) {
                flight.timer = timer;
            }
            true
        })
        .unwrap_or(false);
        let _ = armed;
        return;
    };
    // The flight is done: clear its slot bookkeeping (the cancel flag and
    // timer ids), keeping the instance rooted until the events finish.
    let flight = host(ctx.0, |h| h.pending.remove(&poll)).ok().flatten();
    let Some(flight) = flight else {
        return; // cancelled underneath us: nothing to deliver
    };
    host(ctx.0, |h| {
        h.by_xhr.remove(&flight.xhr);
        h.timeouts.retain(|_, p| *p != poll);
        if let Some(t) = flight.timeout_timer {
            h.event_loop.clear_timeout(t);
        }
    })
    .ok();
    let Some(inst) = find_instance(heap, ctx, flight.xhr) else {
        return;
    };
    let _ = unroot_instance(heap, ctx, inst);
    deliver(heap, ctx, inst, flight.xhr, outcome);
}

/// Deliver a finished request: store the body, advance the state, and
/// fire the spec's event sequence for success or failure.
fn deliver(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>, xhr: u32, outcome: Outcome) {
    match outcome {
        Ok(data) => {
            host(ctx.0, |h| h.store_response(xhr, data.clone())).ok();
            // `readystatechange` (HEADERS_RECEIVED) then `readystatechange`
            // (DONE) — the LOADING state is never observable here.
            set_state(heap, ctx, inst, 2);
            set_state(heap, ctx, inst, 4);
            let total = host(ctx.0, |h| h.responses.get(&xhr).map(|d| d.body.len()))
                .ok()
                .flatten()
                .unwrap_or(0) as u64;
            fire_event(heap, ctx, inst, "progress", total, total);
            fire_event(heap, ctx, inst, "load", total, total);
            fire_event(heap, ctx, inst, "loadend", total, total);
        }
        Err(_reason) => {
            host(ctx.0, |h| h.drop_response(xhr)).ok();
            set_hidden(heap, inst, XHR_STATE_KEY, Value::Int(4)).ok();
            // No `progress` on the error path — see the abort branch.
            fire_event(heap, ctx, inst, "readystatechange", 0, 0);
            fire_event(heap, ctx, inst, "error", 0, 0);
            fire_event(heap, ctx, inst, "loadend", 0, 0);
        }
    }
    let _ = set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(false));
}

/// The timeout timer fired: cancel the worker, then run the spec's
/// "request error steps for `timeout`".
fn fire_timeout(heap: &mut Heap, ctx: ContextId, callback: u32, poll: u32) {
    // Consume the timeout registration and the flight in one step.
    let flight = host(ctx.0, |h| {
        h.timeouts.remove(&callback);
        h.by_xhr.remove(&h.pending.get(&poll)?.xhr);
        h.pending.remove(&poll)
    })
    .ok()
    .flatten();
    let Some(flight) = flight else {
        return;
    };
    host(ctx.0, |h| {
        h.event_loop.clear_timeout(flight.timer);
        h.drop_response(flight.xhr);
    })
    .ok();
    flight.cancel.store(true, Ordering::SeqCst);
    if let Ok(mut table) = completed_table().lock() {
        table.remove(&(ctx.0, poll));
    }
    let Some(inst) = find_instance(heap, ctx, flight.xhr) else {
        return;
    };
    let _ = unroot_instance(heap, ctx, inst);
    set_hidden(heap, inst, XHR_STATE_KEY, Value::Int(4)).ok();
    // No `progress` on the error path — see the abort branch above.
    fire_event(heap, ctx, inst, "readystatechange", 0, 0);
    fire_event(heap, ctx, inst, "timeout", 0, 0);
    fire_event(heap, ctx, inst, "loadend", 0, 0);
    let _ = set_hidden(heap, inst, XHR_SENT_KEY, Value::Bool(false));
}

/// Fire one event type on `inst`: the `on<type>` attribute first, then the
/// `addEventListener` list in registration order (the DOM's "event
/// handlers are the first listener" ordering). A throwing listener is
/// report-and-continue, the discipline every dispatch path in this crate
/// follows.
fn fire_event(
    heap: &mut Heap,
    ctx: ContextId,
    inst: Gc<Object>,
    ty: &str,
    loaded: u64,
    total: u64,
) {
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    // Snapshot both listener sources before any invocation: a listener may
    // add or remove listeners, which rewrites the hidden arrays.
    let attribute = heap
        .get_property(inst, Wtf8::from_str(&format!("{ON_KEY_PREFIX}{ty}")))
        .map(|p| p.value)
        .filter(|v| is_callable(heap, *v));
    let listed = listener_snapshot(heap, inst, ty);
    let Some(attribute) = attribute else {
        for cb in listed {
            invoke_listener(heap, ctx, &invoker, inst, cb, ty, loaded, total);
        }
        return;
    };
    invoke_listener(heap, ctx, &invoker, inst, attribute, ty, loaded, total);
    for cb in listed {
        invoke_listener(heap, ctx, &invoker, inst, cb, ty, loaded, total);
    }
}

/// Build the (inert) event object for one dispatch and invoke one
/// listener with it. A fresh event per listener keeps a listener that
/// mutates the object from leaking state into its siblings, and lets the
/// build failure drop only this invocation.
#[allow(clippy::too_many_arguments)]
fn invoke_listener(
    heap: &mut Heap,
    ctx: ContextId,
    invoker: &Rc<RefCell<dyn JsInvoker>>,
    inst: Gc<Object>,
    cb: Value,
    ty: &str,
    loaded: u64,
    total: u64,
) {
    let Ok(event) = make_event(heap, inst, ty, loaded, total) else {
        return;
    };
    let event = Value::Object(event);
    if let Err(msg) =
        invoker
            .borrow()
            .call(heap, cb, Value::Object(inst), std::slice::from_ref(&event))
    {
        // Report and continue; the remaining listeners still run.
        if let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone()) {
            event_loop.console_log(crate::event_loop::ConsoleLevel::Error, &[&msg.0]);
        }
    }
}

/// Build the plain event object handed to a listener. See the module docs'
/// divergence note: no real event wrapper machinery is reachable from a
/// bindings island, so this is an inert object carrying the fields page
/// code reads.
fn make_event(
    heap: &mut Heap,
    inst: Gc<Object>,
    ty: &str,
    loaded: u64,
    total: u64,
) -> Result<Gc<Object>, AllocError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // Unreachable until the invoker receives it, so root it across the
    // string allocations and `def`s below.
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str(ty)?;
        def(heap, event, "type", Value::Str(type_str))?;
        let progress = matches!(ty, "progress" | "load" | "loadend");
        def(
            heap,
            event,
            "lengthComputable",
            Value::Bool(progress && total > 0),
        )?;
        def(heap, event, "loaded", js_num(loaded as f64))?;
        def(heap, event, "total", js_num(total as f64))?;
        def(heap, event, "target", Value::Object(inst))?;
        def(heap, event, "currentTarget", Value::Object(inst))?;
        def(heap, event, "bubbles", Value::Bool(false))?;
        def(heap, event, "cancelable", Value::Bool(false))?;
        def(heap, event, "isTrusted", Value::Bool(true))?;
        def(heap, event, "eventPhase", Value::Int(0))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(event)
}

/// Define `target[name] = val` as an ordinary writable data property (the
/// event objects are plain, page-mutable objects by design).
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// Snapshot one per-type listener array before any invocation.
fn listener_snapshot(heap: &Heap, inst: Gc<Object>, ty: &str) -> Vec<Value> {
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    let Some(Value::Object(arr)) = heap
        .get_property(inst, Wtf8::from_str(&key))
        .map(|p| p.value)
    else {
        return Vec::new();
    };
    let len = heap.dense_len(arr);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        if let Some(v) = heap.dense_get(arr, i) {
            out.push(v);
        }
    }
    out
}

/// The per-type listener array on `inst`, created on first use.
fn listeners_of(heap: &mut Heap, inst: Gc<Object>, ty: &str) -> Result<Gc<Object>, NativeError> {
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    if let Some(Value::Object(arr)) = heap
        .get_property(inst, Wtf8::from_str(&key))
        .map(|p| p.value)
    {
        return Ok(arr);
    }
    let arr = heap.new_dense_array()?;
    def_hidden(heap, inst, &key, Value::Object(arr))?;
    Ok(arr)
}

/// `addEventListener(type, listener)`: appends to the per-type array,
/// ignoring a duplicate registration (the DOM's listener identity rule) and
/// a non-callable listener (silently, per the spec).
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "addEventListener")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_callable(heap, cb) {
        return Ok(Value::Undefined);
    }
    if !EVENT_TYPES.contains(&ty.as_str()) {
        return Ok(Value::Undefined);
    }
    let arr = listeners_of(heap, inst, &ty)?;
    let len = heap.dense_len(arr);
    for i in 0..len {
        if heap.dense_get(arr, i) == Some(cb) {
            return Ok(Value::Undefined);
        }
    }
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Undefined)
}

/// `removeEventListener(type, listener)`: drop every matching registration.
/// The dense store has no in-place delete, so the array is rebuilt (the
/// `bindings_media` rebuild idiom).
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "removeEventListener")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    if !EVENT_TYPES.contains(&ty.as_str()) {
        return Ok(Value::Undefined);
    }
    let arr = listeners_of(heap, inst, &ty)?;
    let len = heap.dense_len(arr);
    let mut kept = Vec::new();
    let mut removed = false;
    for i in 0..len {
        match heap.dense_get(arr, i) {
            Some(v) if v == cb => removed = true,
            Some(v) => kept.push(v),
            None => {}
        }
    }
    if !removed {
        return Ok(Value::Undefined);
    }
    let fresh = heap.new_dense_array()?;
    for v in kept {
        heap.dense_push(fresh, v)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    def_hidden(heap, inst, &key, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

/// The `on<type>` getter: the registered handler, or `null`.
fn handler_get(heap: &mut Heap, this: Value, ty: &str) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "on")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(heap
        .get_property(inst, Wtf8::from_str(&format!("{ON_KEY_PREFIX}{ty}")))
        .map(|p| p.value)
        .filter(|v| is_callable(heap, *v))
        .unwrap_or(Value::Null))
}

/// The `on<type>` setter: store a callable, else clear (the DOM's
/// "assigning a non-callable clears the handler" rule).
fn handler_set(
    heap: &mut Heap,
    this: Value,
    ty: &str,
    args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "on")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    let val = if is_callable(heap, cb) {
        cb
    } else {
        Value::Null
    };
    def_hidden(heap, inst, &format!("{ON_KEY_PREFIX}{ty}"), val)?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Response getters
// ---------------------------------------------------------------------------

/// `readyState`: `0` UNSENT, `1` OPENED, `2` HEADERS_RECEIVED, `3` LOADING
/// (never observed — see the module docs), `4` DONE.
fn n_ready_state_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "readyState")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Int(state_of(heap, inst)))
}

/// The retained response for the receiver, if any.
fn response_of(heap: &Heap, this: Value, what: &str) -> Result<Option<ResponseData>, NativeError> {
    let (ctx, id) = brand(heap, this, what)?;
    if state_of(heap, this_object(this)?) != 4 {
        return Ok(None);
    }
    Ok(host(ctx.0, |h| h.responses.get(&id).cloned())
        .ok()
        .flatten())
}

/// The receiver as an object or the shared invalid-receiver error.
fn this_object(this: Value) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type("XMLHttpRequest: invalid receiver")),
    }
}

/// `status`: the HTTP status, `0` before the headers arrive (and for a
/// request that failed).
fn n_status_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "status")?;
    Ok(match response_of(heap, this, "status")? {
        Some(r) => Value::Int(r.status as i32),
        None => Value::Int(0),
    })
}

/// `statusText`: the reason phrase, `""` before the headers arrive.
fn n_status_text_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "statusText")?;
    let text = match response_of(heap, this, "statusText")? {
        Some(r) => r.status_text,
        None => String::new(),
    };
    heap.alloc_str(&text)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `responseText`: the body decoded lossily as UTF-8. Throws when
/// `responseType` is neither `""` nor `"text"` (the spec's
/// `InvalidStateError`), and reads back as `""` before `DONE`.
fn n_response_text_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "responseText")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = read_hidden_str(heap, inst, XHR_RESPONSE_TYPE_KEY).unwrap_or_default();
    if !matches!(ty.as_str(), "" | "text") {
        return Err(err_type(
            "Failed to read the 'responseText' property from 'XMLHttpRequest': The value is only accessible if the object's 'responseType' is '' or 'text'.",
        ));
    }
    let text = match response_of(heap, this, "responseText")? {
        Some(r) => String::from_utf8_lossy(&r.body).into_owned(),
        None => String::new(),
    };
    heap.alloc_str(&text)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `responseXML`: always `null`. This engine has no `Document` parser
/// reachable from a bindings island, and the mission's surface treats the
/// property as present-but-unsupported (rather than lying with a
/// half-built document).
fn n_response_xml_get(
    _heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(_heap, this, "responseXML")?;
    Ok(Value::Null)
}

/// `response`: whatever `responseType` selects — the text, a parsed JSON
/// value, or an `ArrayBuffer`. Before `DONE`: `""`, `null`, or `null`.
fn n_response_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "response")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let (ctx, _id) = brand(heap, this, "response")?;
    let ty = read_hidden_str(heap, inst, XHR_RESPONSE_TYPE_KEY).unwrap_or_default();
    let data = response_of(heap, this, "response")?;
    match ty.as_str() {
        "json" => match data {
            None => Ok(Value::Null),
            Some(r) => {
                let text = String::from_utf8_lossy(&r.body).into_owned();
                // Re-enter the realm's own `JSON.parse` (see the module
                // docs' divergence note): a page that replaced it sees its
                // own function, and an unparseable body reads as `null`
                // instead of throwing (the spec swallows the SyntaxError).
                let Some(parse) = json_parse_fn(heap, ctx) else {
                    return Ok(Value::Null);
                };
                let Ok(arg) = heap.alloc_str(&text) else {
                    return Ok(Value::Null);
                };
                match call_function(heap, parse, Value::Undefined, &[Value::Str(arg)]) {
                    Ok(v) => Ok(v),
                    Err(_) => Ok(Value::Null),
                }
            }
        },
        "arraybuffer" => match data {
            None => Ok(Value::Null),
            Some(r) => array_buffer_value(heap, &r.body),
        },
        _ => match data {
            None => {
                let s = heap.alloc_str("").map_err(|_| NativeError::OutOfMemory)?;
                Ok(Value::Str(s))
            }
            Some(r) => {
                let text = String::from_utf8_lossy(&r.body).into_owned();
                heap.alloc_str(&text)
                    .map(Value::Str)
                    .map_err(|_| NativeError::OutOfMemory)
            }
        },
    }
}

/// The realm's `JSON.parse`, when `JSON` is installed on the global.
fn json_parse_fn(heap: &Heap, ctx: ContextId) -> Option<Value> {
    // The page global this host stashed at install time (a fresh
    // heap-for-heap; `Heap` exposes no global-this accessor).
    let global = host(ctx.0, |h| h.global).ok()?;
    let json = heap.get_property(global, Wtf8::from_str("JSON"))?.value;
    let Value::Object(j) = json else {
        return None;
    };
    let f = heap.get_property(j, Wtf8::from_str("parse"))?.value;
    is_callable(heap, f).then_some(f)
}

/// A fresh `ArrayBuffer` carrying `bytes` (the `bindings_blob`
/// `build_array_buffer_value` twin: one fallible zeroed allocation plus one
/// `memcpy`, proto-linked so `instanceof ArrayBuffer` holds).
fn array_buffer_value(heap: &mut Heap, bytes: &[u8]) -> Result<Value, NativeError> {
    if bytes.len() > u32::MAX as usize {
        return Err(NativeError::RangeError(
            "ArrayBuffer length exceeds maximum".into(),
        ));
    }
    let mut store = Vec::new();
    store
        .try_reserve_exact(bytes.len())
        .map_err(|_| NativeError::OutOfMemory)?;
    store.resize(bytes.len(), 0);
    store.copy_from_slice(bytes);
    let mut obj = Object::new(ObjectKind::ArrayBuffer);
    obj.set_bytes(Some(store.into_boxed_slice()));
    let buf = heap.alloc_object(obj).map_err(NativeError::from)?;
    heap.define_property_str(
        buf,
        "byteLength",
        Property {
            value: js_num(bytes.len() as f64),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(NativeError::from)?;
    if let Some(p) = heap.arraybuffer_prototype {
        heap.set_prototype(buf, Value::Object(p));
    }
    Ok(Value::Object(buf))
}

/// `responseType`: `""`, `"text"`, `"json"`, or `"arraybuffer"`. Any other
/// value is coerced to `""` (the spec's "set to the empty string" step)
/// except `"blob"`/`"document"`, which throw — no `Blob` machinery is
/// wired into this island and the document type is unsupported.
fn n_response_type_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "responseType")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    if matches!(state_of(heap, inst), 3 | 4) {
        return Err(err_type(
            "Failed to set the 'responseType' property on 'XMLHttpRequest': The response type cannot be set if the object's state is LOADING or DONE.",
        ));
    }
    let raw = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let normalized = match raw.as_str() {
        "arraybuffer" | "json" | "text" => raw,
        "blob" => {
            return Err(err_type(
                "Failed to set the 'responseType' property on 'XMLHttpRequest': The provided value 'blob' is not a valid enum value of type XMLHttpRequestResponseType: Blob is not supported.",
            ));
        }
        _ => String::new(),
    };
    let s = heap
        .alloc_str(&normalized)
        .map_err(|_| NativeError::OutOfMemory)?;
    def_hidden(heap, inst, XHR_RESPONSE_TYPE_KEY, Value::Str(s))?;
    Ok(Value::Undefined)
}

/// `responseType` getter.
fn n_response_type_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "responseType")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let ty = read_hidden_str(heap, inst, XHR_RESPONSE_TYPE_KEY).unwrap_or_default();
    heap.alloc_str(&ty)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `timeout` getter, in milliseconds.
fn n_timeout_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "timeout")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Int(
        read_hidden_int(heap, inst, XHR_TIMEOUT_KEY).unwrap_or(0),
    ))
}

/// `timeout` setter: WebIDL `unsigned long`, so the value is coerced with
/// `ToNumber` and clamped into the unsigned range (negative and `NaN`
/// become 0, fractions truncate). `Infinity` is rejected, as in browsers.
fn n_timeout_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "timeout")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let n = to_number(args.first().copied().unwrap_or(Value::Undefined))?;
    if n.is_infinite() {
        return Err(NativeError::RangeError(
            "Failed to set the 'timeout' property on 'XMLHttpRequest': The value provided is infinite.".into(),
        ));
    }
    let ms = if n.is_nan() || n <= 0.0 {
        0.0
    } else {
        n.trunc().min(i32::MAX as f64)
    };
    def_hidden(heap, inst, XHR_TIMEOUT_KEY, Value::Int(ms as i32))?;
    Ok(Value::Undefined)
}

/// `withCredentials` getter. Stored and never enforced: this client sends
/// no cookies (see the module docs).
fn n_with_credentials_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "withCredentials")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Bool(
        read_hidden_bool(heap, inst, XHR_WITH_CREDENTIALS_KEY).unwrap_or(false),
    ))
}

/// `withCredentials` setter.
fn n_with_credentials_set(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "withCredentials")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    let on = args
        .first()
        .copied()
        .unwrap_or(Value::Undefined)
        .is_truthy();
    def_hidden(heap, inst, XHR_WITH_CREDENTIALS_KEY, Value::Bool(on))?;
    Ok(Value::Undefined)
}

/// `getAllResponseHeaders()`: `""` before the headers arrive, else one
/// `name: value\r\n` line per field with lowercased names, sorted by name
/// (the `sort and combine` step), CRLF-terminated throughout.
fn n_get_all_response_headers(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "getAllResponseHeaders")?;
    let data = response_of(heap, this, "getAllResponseHeaders")?;
    let text = match data {
        None => String::new(),
        Some(r) => serialize_headers(&r.headers),
    };
    heap.alloc_str(&text)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// The `getAllResponseHeaders` serialization: lowercase names, sorted by
/// name, duplicates combined with `", "`, each line CRLF-terminated.
fn serialize_headers(headers: &[(String, String)]) -> String {
    let mut sorted: Vec<(&str, &str)> = headers
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_str()))
        .collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    let mut out = String::new();
    let mut i = 0;
    while i < sorted.len() {
        let name = sorted[i].0;
        let mut value = String::from(sorted[i].1);
        i += 1;
        while i < sorted.len() && sorted[i].0 == name {
            value.push_str(", ");
            value.push_str(sorted[i].1);
            i += 1;
        }
        out.push_str(name);
        out.push_str(": ");
        out.push_str(&value);
        out.push_str("\r\n");
    }
    out
}

/// `getResponseHeader(name)`: the matching field(s) combined with `", "`,
/// or `null` when absent (and before the headers arrive).
fn n_get_response_header(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let _ = brand(heap, this, "getResponseHeader")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let data = response_of(heap, this, "getResponseHeader")?;
    let Some(r) = data else {
        return Ok(Value::Null);
    };
    let joined: Vec<&str> = r
        .headers
        .iter()
        .filter(|(n, _)| n.eq_ignore_ascii_case(&name))
        .map(|(_, v)| v.as_str())
        .collect();
    if joined.is_empty() {
        return Ok(Value::Null);
    }
    let text = joined.join(", ");
    heap.alloc_str(&text)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}
// ---------------------------------------------------------------------------
// The worker: a hand-rolled HTTP/1.1 exchange on its own thread
// ---------------------------------------------------------------------------

/// Move the request onto a worker thread. The thread owns its copies of
/// everything it needs (no heap access, no host access) and publishes its
/// outcome into [`completed_table`] under `(ctx, poll)` unless the cancel
/// flag went up underneath it.
fn spawn_worker(
    key: (u32, u32),
    method: String,
    url: String,
    headers: Vec<(String, String)>,
    body: Option<Vec<u8>>,
    cancel: Arc<AtomicBool>,
) {
    let name = format!("bowser-xhr-{}", key.1);
    let spawn = std::thread::Builder::new()
        .name(name)
        .stack_size(WORKER_STACK_BYTES)
        .spawn(move || {
            let outcome = exchange(&method, &url, &headers, body.as_deref());
            if cancel.load(Ordering::SeqCst) {
                // The page gave up while the socket was open.
                return;
            }
            if let Ok(mut table) = completed_table().lock() {
                table.insert(key, outcome);
            }
            // Close the race from the other side: the cancel may have
            // landed between the load above and the insert, in which case
            // the abort path's sweep already ran and cannot see this entry.
            if cancel.load(Ordering::SeqCst)
                && let Ok(mut table) = completed_table().lock()
            {
                table.remove(&key);
            }
        });
    if spawn.is_err() {
        // No thread available: publish the failure immediately so the poll
        // turns it into an `error` event instead of polling forever.
        if let Ok(mut table) = completed_table().lock() {
            table.insert(key, Err("could not start a request worker".to_string()));
        }
    }
}

/// One HTTP/1.1 exchange: connect, write the request, read and parse the
/// reply. Runs on the worker thread only.
fn exchange(method: &str, url: &str, headers: &[(String, String)], body: Option<&[u8]>) -> Outcome {
    let parsed = bowser_url::parse(url, None).map_err(|e| format!("invalid URL: {e}"))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err(format!("unsupported URL scheme '{scheme}'"));
    }
    if scheme == "https" {
        // `std` has no TLS: an https URL is a network error here (see the
        // module docs).
        return Err("https is not supported by this client".to_string());
    }
    let host = parsed
        .host()
        .ok_or_else(|| "URL has no host".to_string())?
        .to_string();
    let port = parsed.port().unwrap_or(80);
    let dial = format!("{host}:{port}");
    let mut path = parsed.path().to_string();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(q) = parsed.query() {
        path.push('?');
        path.push_str(q);
    }
    let mut request = build_request(method, &host, port, &path, headers, body).into_bytes();
    // Head and body go out in one write: one syscall, one segment —
    // like a browser (the body is known before the dial).
    if let Some(b) = body
        && !b.is_empty()
    {
        request.extend_from_slice(b);
    }
    let mut stream = TcpStream::connect(&dial).map_err(|e| format!("connect failed: {e}"))?;
    stream
        .set_nodelay(true)
        .map_err(|e| format!("socket setup failed: {e}"))?;
    stream
        .write_all(&request)
        .map_err(|e| format!("write failed: {e}"))?;
    stream.flush().map_err(|e| format!("flush failed: {e}"))?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                // Stop as soon as the parser has a complete response, so a
                // server that never closes the connection still finishes.
                if raw.len() >= 4 && response_is_complete(&raw) {
                    break;
                }
                if raw.len() > MAX_RESPONSE_BYTES + 64 * 1024 {
                    return Err(format!(
                        "response exceeds the {MAX_RESPONSE_BYTES}-byte limit"
                    ));
                }
            }
            Err(e) => return Err(format!("read failed: {e}")),
        }
    }
    parse_response(&raw)
}

/// The request head (plus `Connection: close` and the body's
/// `Content-Length`) as a `String`. Header names keep the page's casing;
/// the forbidden ones never reach here (`setRequestHeader` filtered them).
fn build_request(
    method: &str,
    host: &str,
    port: u16,
    path: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str(method);
    out.push(' ');
    out.push_str(path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(host);
    if port != 80 {
        out.push(':');
        out.push_str(&port.to_string());
    }
    out.push_str("\r\nConnection: close\r\n");
    let has_length = headers
        .iter()
        .any(|(n, _)| n.eq_ignore_ascii_case("content-length"));
    if let Some(b) = body
        && !b.is_empty()
        && !has_length
    {
        out.push_str("Content-Length: ");
        out.push_str(&b.len().to_string());
        out.push_str("\r\n");
    }
    for (name, value) in headers {
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    out.push_str("\r\n");
    out
}

/// Cheap completeness probe used to stop reading early: a `Content-Length`
/// reply is complete once the header block plus that many body bytes are
/// buffered; a `chunked` one once the terminating zero chunk arrived. A
/// header block that never terminates is "incomplete" (the read loop then
/// ends at EOF or the size cap).
fn response_is_complete(raw: &[u8]) -> bool {
    let Some(head_end) = find_head_end(raw) else {
        return false;
    };
    let head = String::from_utf8_lossy(&raw[..head_end]).to_ascii_lowercase();
    let chunked = head
        .lines()
        .skip(1)
        .any(|l| l.starts_with("transfer-encoding:") && l.contains("chunked"));
    if chunked {
        return chunked_body_complete(&raw[head_end..]);
    }
    match content_length_of(&head) {
        Some(len) => raw.len() >= head_end + len,
        // No length: the body runs to EOF.
        None => false,
    }
}

/// Full chunked-decode probe: walk the chunks; `true` when the terminating
/// zero chunk arrived (the trailer section is not inspected — a zero chunk
/// means the body is complete and `decode_chunked` discards the rest).
fn chunked_body_complete(body: &[u8]) -> bool {
    let mut i = 0usize;
    loop {
        let Some(lf) = body
            .get(i..)
            .and_then(|b| b.iter().position(|b| *b == b'\n'))
        else {
            return false;
        };
        let line_end = i + lf;
        let line = String::from_utf8_lossy(&body[i..line_end]).into_owned();
        let size_text = line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let Ok(size) = usize::from_str_radix(&size_text, 16) else {
            return false;
        };
        i = line_end + 1;
        if size == 0 {
            return true;
        }
        if body.len() < i + size {
            return false;
        }
        i += size;
        // Skip the CRLF (or bare LF) after the chunk data.
        if body.get(i) == Some(&b'\r') {
            i += 1;
        }
        if body.get(i) == Some(&b'\n') {
            i += 1;
        }
    }
}

/// Offset just past the blank line ending the header block.
fn find_head_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
        .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|p| p + 2))
}

/// The `content-length` value from a header block, if the field is
/// well-formed.
fn content_length_of(head: &str) -> Option<usize> {
    for line in head.lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            return value.trim().parse::<usize>().ok();
        }
    }
    None
}

/// Parse one HTTP/1.1 response: status line, headers, body by
/// `Content-Length`, `chunked` transfer-coding, or read-to-EOF. Anything
/// malformed is a network error (the request fails, an `error` event
/// fires).
fn parse_response(raw: &[u8]) -> Outcome {
    let head_end =
        find_head_end(raw).ok_or_else(|| "response head never terminated".to_string())?;
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let mut lines = head.lines();
    let status_line = lines.next().ok_or_else(|| "empty response".to_string())?;
    let (status, status_text) = parse_status_line(status_line)?;
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut chunked = false;
    for line in lines {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err("malformed response header".to_string());
        };
        let name_lower = name.trim().to_ascii_lowercase();
        if name_lower.is_empty() || !is_token(&name_lower) {
            return Err("malformed response header name".to_string());
        }
        let value = value.trim_matches(|c: char| c == ' ' || c == '\t');
        if name_lower == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        }
        headers.push((name_lower, value.to_string()));
    }
    let payload = &raw[head_end..];
    // 204/304 and 1xx carry no body by definition.
    let bodyless = status == 204 || status == 304 || (100..200).contains(&status);
    let body = if bodyless {
        Vec::new()
    } else if chunked {
        decode_chunked(payload)?
    } else {
        match content_length_of(&head) {
            Some(len) => {
                if payload.len() < len {
                    return Err(format!(
                        "truncated body: expected {len} bytes, got {}",
                        payload.len()
                    ));
                }
                payload[..len].to_vec()
            }
            None => payload.to_vec(),
        }
    };
    if body.len() > MAX_RESPONSE_BYTES {
        return Err(format!(
            "response exceeds the {MAX_RESPONSE_BYTES}-byte limit"
        ));
    }
    Ok(ResponseData {
        status,
        status_text,
        headers,
        body,
    })
}

/// Split `HTTP/1.1 200 OK` into `(200, "OK")`. A status line without a
/// reason phrase yields an empty string.
fn parse_status_line(line: &str) -> Result<(u16, String), String> {
    let line = line.trim_end_matches('\r');
    let mut parts = line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(format!("malformed status line: {line:?}"));
    }
    let code = parts.next().unwrap_or("");
    let status: u16 = code
        .parse()
        .map_err(|_| format!("malformed status code: {code:?}"))?;
    Ok((status, parts.next().unwrap_or("").to_string()))
}

/// Decode a `chunked` body: sizes in hex (extensions ignored), data, then
/// a zero chunk, after which the trailer section is discarded.
fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let lf = body
            .iter()
            .position(|b| *b == b'\n')
            .ok_or_else(|| "truncated chunk size line".to_string())?;
        let line = String::from_utf8_lossy(&body[..lf]).into_owned();
        let size_text = line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let size = usize::from_str_radix(&size_text, 16)
            .map_err(|_| format!("invalid chunk size {size_text:?}"))?;
        body = &body[lf + 1..];
        if size == 0 {
            return Ok(out);
        }
        if body.len() < size {
            return Err("truncated chunk data".to_string());
        }
        out.extend_from_slice(&body[..size]);
        if out.len() > MAX_RESPONSE_BYTES {
            return Err(format!(
                "response exceeds the {MAX_RESPONSE_BYTES}-byte limit"
            ));
        }
        body = &body[size..];
        // Consume the CRLF (or bare LF) after the chunk data.
        if body.starts_with(b"\r\n") {
            body = &body[2..];
        } else if body.starts_with(b"\n") {
            body = &body[1..];
        }
    }
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    // -- fixture -----------------------------------------------------------

    /// A recording invoker that also *runs* native listeners, so the log
    /// below fills exactly the way production dispatch would.
    #[derive(Default)]
    struct RecInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
    }

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = object_kind(o)
            {
                f(heap, this, args).map_err(|e| InvokeError(format!("listener failed: {e:?}")))?;
            }
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing XHR tasks to [`try_run_xhr_task`] (mirrors how
    /// `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_xhr_task(self.heap, self.ctx, &task);
        }
    }

    thread_local! {
        /// Event log: `"{type}:{readyState}"` per listener invocation.
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn log_clear() {
        LOG.with(|l| l.borrow_mut().clear());
    }

    fn log() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    /// The shared listener: records `type:readyState` for the event it
    /// received on the instance it was called on.
    fn record(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let ty = match args.first() {
            Some(Value::Object(e)) => heap
                .get_property(*e, Wtf8::from_str("type"))
                .map(|p| match p.value {
                    Value::Str(s) => s.as_wtf8().to_string(),
                    _ => "<non-string>".to_string(),
                })
                .unwrap_or_else(|| "<missing>".to_string()),
            Some(_) => "<non-object>".to_string(),
            None => "<no-arg>".to_string(),
        };
        let state = match this {
            Value::Object(o) => state_of(heap, o),
            _ => -1,
        };
        LOG.with(|l| l.borrow_mut().push(format!("{ty}:{state}")));
        Ok(Value::Undefined)
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<RecInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table (and the process-wide
            // completion table) from leaking across tests.
            remove_xhr_context(self.ctx);
            log_clear();
        }
    }

    /// A fresh context id per fixture, so the process-wide completion table
    /// never confuses two tests.
    fn next_ctx() -> ContextId {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(4000);
        ContextId(NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = next_ctx();
        let invoker = Rc::new(RefCell::new(RecInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        // A real clock: the workers do real socket I/O, so the poll timers
        // must advance with wall time.
        let event_loop = Rc::new(EventLoop::new());
        install_xhr(&mut heap, global, ctx, event_loop.clone(), invoker_obj).expect("install");
        log_clear();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    /// The fixture with `JSON` installed (for the `responseType = "json"`
    /// path, which re-enters the realm's own `JSON.parse`).
    fn setup_with_json() -> Fx {
        let mut fx = setup();
        crate::builtin_json::install(&mut fx.heap, fx.global).expect("JSON install");
        fx
    }

    fn ctor(fx: &mut Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("XMLHttpRequest"))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn proto(fx: &mut Fx) -> Gc<Object> {
        let Value::Object(c) = ctor(fx) else {
            panic!("XMLHttpRequest ctor missing");
        };
        match fx.heap.get_property(c, Wtf8::from_str("prototype")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("prototype is not an object: {v:?}"),
            },
            None => panic!("prototype missing"),
        }
    }

    /// `new XMLHttpRequest()` through the constructor native with the
    /// `new.target` the engine would set.
    fn construct(fx: &mut Fx) -> Gc<Object> {
        let c = ctor(fx);
        let prev = crate::vm::set_new_target(Some(c));
        let r = n_xhr_ctor(&mut fx.heap, Value::Undefined, &[]);
        crate::vm::set_new_target(prev);
        match r.unwrap_or_else(|e| panic!("new XMLHttpRequest failed: {e:?}")) {
            Value::Object(o) => o,
            v => panic!("instance is not an object: {v:?}"),
        }
    }

    /// Drive a prototype method by name.
    fn call_method(
        fx: &mut Fx,
        name: &str,
        this: Gc<Object>,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let p = proto(fx);
        let f = match fx.heap.get_property(p, Wtf8::from_str(name)) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("{name} is not a function: {v:?}"),
            },
            None => panic!("prototype.{name} missing"),
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, Value::Object(this), args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Read an accessor's getter result.
    fn get_attr(fx: &mut Fx, name: &str, this: Gc<Object>) -> Result<Value, NativeError> {
        let p = proto(fx);
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("no {name} accessor"));
        let Value::Object(g) = acc.get else {
            panic!("{name} getter not callable");
        };
        match object_kind(g) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, Value::Object(this), &[]),
            k => panic!("{name} getter is not a native: {k:?}"),
        }
    }

    /// Write through an accessor's setter.
    fn set_attr(fx: &mut Fx, name: &str, this: Gc<Object>, v: Value) -> Result<Value, NativeError> {
        let p = proto(fx);
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("no {name} accessor"));
        let Value::Object(s) = acc.set else {
            panic!("{name} setter not callable");
        };
        match object_kind(s) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, Value::Object(this), &[v]),
            k => panic!("{name} setter is not a native: {k:?}"),
        }
    }

    fn s(fx: &mut Fx, text: &str) -> Value {
        Value::Str(fx.heap.alloc_str(text).unwrap())
    }

    /// Short-string variant of [`s`]: small literals pack inline, so no
    /// heap mutation and borrowable while `fx` is already mutably
    /// borrowed elsewhere in the same expression.
    fn sv(text: &str) -> Value {
        Value::Str(crate::value::Str::inline(text).expect("test literal too long for inline str"))
    }

    fn str_of(v: Value) -> String {
        match v {
            Value::Str(g) => g.as_wtf8().to_string(),
            other => panic!("not a string: {other:?}"),
        }
    }

    /// A callable listener value (the shared `record` native).
    fn listener(fx: &mut Fx) -> Value {
        let f = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
            .unwrap();
        if let Some(fp) = fx.heap.function_prototype {
            fx.heap.set_prototype(f, Value::Object(fp));
        }
        Value::Object(f)
    }

    /// Run the loop until nothing is pending, or `deadline` elapses.
    fn pump(fx: &mut Fx, deadline: Duration) {
        let start = Instant::now();
        loop {
            {
                let mut runner = Runner {
                    heap: &mut fx.heap,
                    ctx: fx.ctx,
                };
                fx.event_loop.run_until_idle(&mut runner);
            }
            if !fx.event_loop.has_pending_work() {
                return;
            }
            if start.elapsed() > deadline {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // -- canned servers ----------------------------------------------------

    /// Serve exactly one connection with `reply`, then close. Returns the
    /// port.
    fn serve_once(reply: &'static str) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 16384];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(reply.as_bytes());
                let _ = stream.flush();
            }
        });
        port
    }

    /// Serve one connection, capturing the raw request bytes.
    fn serve_capture(reply: &'static str) -> (u16, Arc<Mutex<Vec<u8>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 16384];
                if let Ok(n) = stream.read(&mut buf) {
                    sink.lock().unwrap().extend_from_slice(&buf[..n]);
                }
                let _ = stream.write_all(reply.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, captured)
    }

    /// Accept one connection, then reply only after `delay`. Used by the
    /// timeout and abort tests.
    fn serve_slow(reply: &'static str, delay: Duration) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 16384];
                let _ = stream.read(&mut buf);
                std::thread::sleep(delay);
                let _ = stream.write_all(reply.as_bytes());
                let _ = stream.flush();
            }
        });
        port
    }

    /// Accept connections and hold them open (a stalled peer), replying to
    /// nobody. Returns the port; the accept loop lives for `life`.
    fn serve_stalled(life: Duration) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let deadline = Instant::now() + life;
            let mut held = Vec::new();
            while Instant::now() < deadline {
                if let Ok((stream, _)) = listener.accept() {
                    held.push(stream);
                }
            }
        });
        port
    }

    /// A port with nothing listening on it.
    fn dead_port() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        port
    }

    fn url(port: u16, path: &str) -> String {
        format!("http://127.0.0.1:{port}{path}")
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn ctor_surface_name_length_and_to_string_tag() {
        let mut fx = setup();
        let c = ctor(&mut fx);
        let Value::Object(co) = c else {
            panic!("XMLHttpRequest is not an object");
        };
        assert!(matches!(object_kind(co), ObjectKind::NativeFunction(_)));
        let name = fx
            .heap
            .get_property(co, Wtf8::from_str("name"))
            .unwrap()
            .value;
        assert_eq!(str_of(name), "XMLHttpRequest");
        let length = fx
            .heap
            .get_property(co, Wtf8::from_str("length"))
            .unwrap()
            .value;
        assert_eq!(length, Value::Int(0));
        // Symbol.toStringTag on the prototype.
        let p = proto(&mut fx);
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        let tag = fx
            .heap
            .get_property_key(p, PropKey::Symbol(sym))
            .unwrap()
            .value;
        assert_eq!(str_of(tag), "XMLHttpRequest");
        // `constructor` links back, and calling without `new` throws.
        let link = fx
            .heap
            .get_property(p, Wtf8::from_str("constructor"))
            .unwrap()
            .value;
        assert!(matches!(link, Value::Object(o) if o == co));
        let prev = crate::vm::set_new_target(None);
        let r = n_xhr_ctor(&mut fx.heap, Value::Undefined, &[]);
        crate::vm::set_new_target(prev);
        assert!(matches!(r, Err(NativeError::TypeError(_))));
    }

    #[test]
    fn initial_state_defaults() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(0)
        );
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
        assert_eq!(str_of(get_attr(&mut fx, "statusText", inst).unwrap()), "");
        assert_eq!(str_of(get_attr(&mut fx, "responseText", inst).unwrap()), "");
        assert_eq!(get_attr(&mut fx, "responseXML", inst).unwrap(), Value::Null);
        assert_eq!(str_of(get_attr(&mut fx, "response", inst).unwrap()), "");
        assert_eq!(str_of(get_attr(&mut fx, "responseType", inst).unwrap()), "");
        assert_eq!(get_attr(&mut fx, "timeout", inst).unwrap(), Value::Int(0));
        assert_eq!(
            get_attr(&mut fx, "withCredentials", inst).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            str_of(call_method(&mut fx, "getAllResponseHeaders", inst, &[]).unwrap()),
            ""
        );
        assert_eq!(
            call_method(&mut fx, "getResponseHeader", inst, &[sv("content-type")]).unwrap(),
            Value::Null
        );
        // Every `on*` attribute starts `null`.
        for ty in EVENT_TYPES {
            let name = handler_name(ty);
            assert_eq!(
                get_attr(&mut fx, name, inst).unwrap(),
                Value::Null,
                "{name} should start null"
            );
        }
    }

    // -- happy path --------------------------------------------------------

    #[test]
    fn happy_path_text_get_events_in_order() {
        const REPLY: &str =
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n\r\nhello";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        set_attr(&mut fx, "onreadystatechange", inst, cb).unwrap();
        set_attr(&mut fx, "onloadstart", inst, cb).unwrap();
        set_attr(&mut fx, "onprogress", inst, cb).unwrap();
        set_attr(&mut fx, "onload", inst, cb).unwrap();
        set_attr(&mut fx, "onloadend", inst, cb).unwrap();
        log_clear();
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(1)
        );
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:2",
                "readystatechange:4",
                "progress:4",
                "load:4",
                "loadend:4",
            ]
        );
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(4)
        );
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(200));
        assert_eq!(str_of(get_attr(&mut fx, "statusText", inst).unwrap()), "OK");
        assert_eq!(
            str_of(get_attr(&mut fx, "responseText", inst).unwrap()),
            "hello"
        );
        assert_eq!(
            str_of(get_attr(&mut fx, "response", inst).unwrap()),
            "hello"
        );
    }

    #[test]
    fn add_event_listener_and_on_handler_both_fire_on_handler_first() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let a = listener(&mut fx);
        let b = listener(&mut fx);
        // Two registrations of the same type through the two surfaces.
        call_method(&mut fx, "addEventListener", inst, &[sv("load"), a]).unwrap();
        set_attr(&mut fx, "onload", inst, b).unwrap();
        for ty in ["readystatechange", "loadstart", "progress", "loadend"] {
            let l = listener(&mut fx);
            set_attr(&mut fx, handler_name(ty), inst, l).unwrap();
        }
        log_clear();
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        // The `onload` attribute fires before the registered listener.
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:2",
                "readystatechange:4",
                "progress:4",
                "load:4",
                "load:4",
                "loadend:4"
            ]
        );
        // removeEventListener drops exactly one registration.
        log_clear();
        call_method(&mut fx, "removeEventListener", inst, &[sv("load"), a]).unwrap();
        call_method(&mut fx, "open", inst, &[sv("GET"), sv("")]).ok();
        // (URL is garbage here; the point is only that removal worked.)
        let remaining = listener_snapshot(&fx.heap, inst, "load");
        assert!(remaining.is_empty());
    }

    #[test]
    fn header_serialization_is_lowercase_sorted_and_crlf_terminated() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nX-Zed: last\r\nContent-Type: text/plain\r\nSet-Cookie: a=1\r\nSet-Cookie: b=2\r\nContent-Length: 0\r\n\r\n";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        let all = str_of(call_method(&mut fx, "getAllResponseHeaders", inst, &[]).unwrap());
        assert_eq!(
            all,
            "content-length: 0\r\ncontent-type: text/plain\r\nset-cookie: a=1, b=2\r\nx-zed: last\r\n"
        );
        // Case-insensitive lookup, duplicates joined.
        let v = call_method(&mut fx, "getResponseHeader", inst, &[sv("SET-COOKIE")]).unwrap();
        assert_eq!(str_of(v), "a=1, b=2");
        let ct = call_method(&mut fx, "getResponseHeader", inst, &[sv("Content-Type")]).unwrap();
        assert_eq!(str_of(ct), "text/plain");
        // Absent header reads `null`.
        assert_eq!(
            call_method(&mut fx, "getResponseHeader", inst, &[sv("nope")]).unwrap(),
            Value::Null
        );
    }

    #[test]
    fn post_body_and_default_content_type() {
        const REPLY: &str = "HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n";
        let (port, captured) = serve_capture(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/submit"));
        call_method(&mut fx, "open", inst, &[sv("post"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[sv("a=1")]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(201));
        let raw = String::from_utf8_lossy(&captured.lock().unwrap()).into_owned();
        assert!(raw.starts_with("POST /submit HTTP/1.1\r\n"), "{raw:?}");
        assert!(
            raw.contains("\r\nContent-Type: text/plain;charset=UTF-8\r\n"),
            "{raw:?}"
        );
        assert!(raw.contains("\r\nContent-Length: 3\r\n"), "{raw:?}");
        assert!(raw.ends_with("\r\n\r\na=1"), "{raw:?}");
        assert!(
            raw.contains(&format!("\r\nHost: 127.0.0.1:{port}\r\n")),
            "{raw:?}"
        );
    }

    #[test]
    fn custom_request_headers_are_sent_and_forbidden_ones_dropped() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
        let (port, captured) = serve_capture(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(
            &mut fx,
            "setRequestHeader",
            inst,
            &[sv("X-Trace"), sv("abc")],
        )
        .unwrap();
        // Forbidden: silently ignored, not an error.
        call_method(
            &mut fx,
            "setRequestHeader",
            inst,
            &[sv("Cookie"), sv("secret=1")],
        )
        .unwrap();
        call_method(
            &mut fx,
            "setRequestHeader",
            inst,
            &[sv("Sec-Fetch-Mode"), sv("cors")],
        )
        .unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        let raw = String::from_utf8_lossy(&captured.lock().unwrap()).into_owned();
        assert!(raw.contains("\r\nX-Trace: abc\r\n"), "{raw:?}");
        assert!(!raw.contains("Cookie:"), "{raw:?}");
        assert!(!raw.contains("Sec-Fetch-Mode"), "{raw:?}");
    }

    #[test]
    fn status_404_still_fires_load() {
        const REPLY: &str = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n\r\nnot found";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        for ty in ["readystatechange", "loadstart", "load", "error", "loadend"] {
            set_attr(&mut fx, handler_name(ty), inst, cb).unwrap();
        }
        log_clear();
        let u = s(&mut fx, &url(port, "/missing"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(404));
        assert_eq!(
            str_of(get_attr(&mut fx, "statusText", inst).unwrap()),
            "Not Found"
        );
        assert_eq!(
            str_of(get_attr(&mut fx, "responseText", inst).unwrap()),
            "not found"
        );
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:2",
                "readystatechange:4",
                "load:4",
                "loadend:4"
            ]
        );
    }

    #[test]
    fn network_refused_fires_error_then_loadend_with_status_zero() {
        let port = dead_port();
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        for ty in ["readystatechange", "loadstart", "error", "load", "loadend"] {
            set_attr(&mut fx, handler_name(ty), inst, cb).unwrap();
        }
        log_clear();
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:4",
                "error:4",
                "loadend:4"
            ]
        );
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(4)
        );
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
        assert_eq!(str_of(get_attr(&mut fx, "statusText", inst).unwrap()), "");
        assert_eq!(str_of(get_attr(&mut fx, "responseText", inst).unwrap()), "");
    }

    #[test]
    fn https_is_a_network_error_without_tls() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        set_attr(&mut fx, "onerror", inst, cb).unwrap();
        log_clear();
        let u_long0 = s(&mut fx, "https://example.com/");
        let u = u_long0;
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert!(log().contains(&"error:4".to_string()));
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
    }

    #[test]
    fn timeout_fires_timeout_and_loadend() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        let port = serve_slow(REPLY, Duration::from_millis(400));
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        for ty in [
            "readystatechange",
            "loadstart",
            "timeout",
            "load",
            "loadend",
        ] {
            set_attr(&mut fx, handler_name(ty), inst, cb).unwrap();
        }
        set_attr(&mut fx, "timeout", inst, Value::Int(30)).unwrap();
        assert_eq!(get_attr(&mut fx, "timeout", inst).unwrap(), Value::Int(30));
        log_clear();
        let u = s(&mut fx, &url(port, "/slow"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:4",
                "timeout:4",
                "loadend:4"
            ]
        );
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(4)
        );
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
    }

    #[test]
    fn abort_mid_flight_fires_abort_then_loadend() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        let port = serve_slow(REPLY, Duration::from_millis(400));
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        for ty in ["readystatechange", "loadstart", "abort", "load", "loadend"] {
            set_attr(&mut fx, handler_name(ty), inst, cb).unwrap();
        }
        log_clear();
        let u = s(&mut fx, &url(port, "/slow"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        assert_eq!(host(fx.ctx.0, |h| h.pending.len()).unwrap(), 1);
        call_method(&mut fx, "abort", inst, &[]).unwrap();
        // No `progress` on the abort path; `readyState` ends UNSENT (0),
        // the same reset the abort-after-completion test pins.
        assert_eq!(
            log(),
            vec![
                "readystatechange:1",
                "loadstart:1",
                "readystatechange:4",
                "abort:4",
                "loadend:4"
            ]
        );
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(0)
        );
        // Nothing is left in flight, and the socket work was cancelled.
        assert_eq!(host(fx.ctx.0, |h| h.pending.len()).unwrap(), 0);
        // A late poll must not resurrect the request.
        pump(&mut fx, Duration::from_secs(1));
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
    }

    #[test]
    fn abort_after_completion_resets_to_unsent_silently() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(4)
        );
        let cb = listener(&mut fx);
        set_attr(&mut fx, "onabort", inst, cb).unwrap();
        log_clear();
        call_method(&mut fx, "abort", inst, &[]).unwrap();
        // No events; the state drops back to UNSENT.
        assert_eq!(log(), Vec::<String>::new());
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(0)
        );
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
    }

    // -- responseType ------------------------------------------------------

    #[test]
    fn response_type_json_parses_through_the_realm_json() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
        let port = serve_once(REPLY);
        let mut fx = setup_with_json();
        let inst = construct(&mut fx);
        set_attr(&mut fx, "responseType", inst, sv("json")).unwrap();
        assert_eq!(
            str_of(get_attr(&mut fx, "responseType", inst).unwrap()),
            "json"
        );
        let u = s(&mut fx, &url(port, "/data"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        let resp = get_attr(&mut fx, "response", inst).unwrap();
        let Value::Object(ro) = resp else {
            panic!("response is not an object: {resp:?}");
        };
        assert_eq!(
            fx.heap
                .get_property(ro, Wtf8::from_str("ok"))
                .unwrap()
                .value,
            Value::Bool(true)
        );
        // `responseText` throws once `responseType` is not ""/"text".
        assert!(matches!(
            get_attr(&mut fx, "responseText", inst),
            Err(NativeError::TypeError(_))
        ));
    }

    #[test]
    fn response_type_json_is_null_for_unparseable_body() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nnope";
        let port = serve_once(REPLY);
        let mut fx = setup_with_json();
        let inst = construct(&mut fx);
        set_attr(&mut fx, "responseType", inst, sv("json")).unwrap();
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(get_attr(&mut fx, "response", inst).unwrap(), Value::Null);
    }

    #[test]
    fn response_type_arraybuffer_yields_a_buffer_with_the_bytes() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        set_attr(&mut fx, "responseType", inst, sv("arraybuffer")).unwrap();
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        let resp = get_attr(&mut fx, "response", inst).unwrap();
        let Value::Object(buf) = resp else {
            panic!("response is not an object: {resp:?}");
        };
        assert!(matches!(object_kind(buf), ObjectKind::ArrayBuffer));
        assert_eq!(
            fx.heap.object_bytes(buf).map(<[u8]>::to_vec),
            Some(b"abc".to_vec())
        );
        let len = fx
            .heap
            .get_property(buf, Wtf8::from_str("byteLength"))
            .unwrap()
            .value;
        assert_eq!(len, Value::Int(3));
    }

    #[test]
    fn response_type_blob_throws_and_unknown_values_normalize_to_empty() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        assert!(matches!(
            set_attr(&mut fx, "responseType", inst, sv("blob")),
            Err(NativeError::TypeError(_))
        ));
        set_attr(&mut fx, "responseType", inst, sv("document")).unwrap();
        assert_eq!(str_of(get_attr(&mut fx, "responseType", inst).unwrap()), "");
        // Setting it after DONE throws.
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
        let port = serve_once(REPLY);
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert!(matches!(
            set_attr(&mut fx, "responseType", inst, sv("text")),
            Err(NativeError::TypeError(_))
        ));
    }

    // -- open / setRequestHeader validation --------------------------------

    #[test]
    fn open_validates_method_url_and_async_flag() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        // Non-token method.
        let bad = sv("GE T");
        assert!(matches!(
            call_method(&mut fx, "open", inst, &[bad, sv("http://x.test/")]),
            Err(NativeError::TypeError(_))
        ));
        // Forbidden methods.
        for m in ["CONNECT", "TRACE", "track"] {
            let method = s(&mut fx, m);
            assert!(
                matches!(
                    call_method(&mut fx, "open", inst, &[method, sv("http://x.test/")]),
                    Err(NativeError::TypeError(_))
                ),
                "{m} should be refused"
            );
        }
        // Synchronous flag.
        let r = call_method(
            &mut fx,
            "open",
            inst,
            &[sv("GET"), sv("http://x.test/"), Value::Bool(false)],
        );
        assert!(matches!(r, Err(NativeError::TypeError(_))), "{r:?}");
        // Relative URL with no registered context base: SyntaxError.
        let r = call_method(&mut fx, "open", inst, &[sv("GET"), sv("/relative")]);
        assert!(matches!(r, Err(NativeError::SyntaxError(_))), "{r:?}");
        // A valid absolute URL: state advances to OPENED, method uppercased.
        let u_long0 = s(&mut fx, "http://x.test/a?b=c#frag");
        call_method(&mut fx, "open", inst, &[sv("get"), u_long0]).unwrap();
        assert_eq!(
            get_attr(&mut fx, "readyState", inst).unwrap(),
            Value::Int(1)
        );
        assert_eq!(
            read_hidden_str(&fx.heap, inst, XHR_METHOD_KEY).unwrap(),
            "GET"
        );
        // The fragment never reaches the wire.
        assert_eq!(
            read_hidden_str(&fx.heap, inst, XHR_URL_KEY).unwrap(),
            "http://x.test/a?b=c"
        );
        // `send()` twice in a row throws the second time.
        let u = s(&mut fx, &url(dead_port(), "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        assert!(matches!(
            call_method(&mut fx, "send", inst, &[]),
            Err(NativeError::TypeError(_))
        ));
        pump(&mut fx, Duration::from_secs(3));
    }

    #[test]
    fn set_request_header_validates_state_name_and_value() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        // Before open(): wrong state.
        assert!(matches!(
            call_method(&mut fx, "setRequestHeader", inst, &[sv("X-A"), sv("1")]),
            Err(NativeError::TypeError(_))
        ));
        call_method(&mut fx, "open", inst, &[sv("GET"), sv("http://x.test/")]).unwrap();
        // Bad name (a token violation).
        assert!(matches!(
            call_method(
                &mut fx,
                "setRequestHeader",
                inst,
                &[sv("Bad Name"), sv("1")]
            ),
            Err(NativeError::TypeError(_))
        ));
        // Bad value (a control byte).
        assert!(matches!(
            call_method(
                &mut fx,
                "setRequestHeader",
                inst,
                &[sv("X-A"), sv("a\u{1}b")]
            ),
            Err(NativeError::TypeError(_))
        ));
        // Duplicates accumulate, values are OWS-trimmed.
        call_method(&mut fx, "setRequestHeader", inst, &[sv("X-A"), sv("  1  ")]).unwrap();
        call_method(&mut fx, "setRequestHeader", inst, &[sv("X-A"), sv("2")]).unwrap();
        assert_eq!(
            header_pairs_of(&fx.heap, inst),
            vec![
                ("X-A".to_string(), "1".to_string()),
                ("X-A".to_string(), "2".to_string())
            ]
        );
        // After send(): wrong state again.
        let u = s(&mut fx, &url(dead_port(), "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        assert!(matches!(
            call_method(&mut fx, "setRequestHeader", inst, &[sv("X-B"), sv("1")]),
            Err(NativeError::TypeError(_))
        ));
        pump(&mut fx, Duration::from_secs(3));
    }

    #[test]
    fn timeout_and_with_credentials_store_their_values() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        set_attr(&mut fx, "timeout", inst, Value::Float(12.9)).unwrap();
        assert_eq!(get_attr(&mut fx, "timeout", inst).unwrap(), Value::Int(12));
        set_attr(&mut fx, "timeout", inst, Value::Int(-5)).unwrap();
        assert_eq!(get_attr(&mut fx, "timeout", inst).unwrap(), Value::Int(0));
        assert!(matches!(
            set_attr(&mut fx, "timeout", inst, Value::Float(f64::INFINITY)),
            Err(NativeError::RangeError(_))
        ));
        set_attr(&mut fx, "withCredentials", inst, Value::Int(1)).unwrap();
        assert_eq!(
            get_attr(&mut fx, "withCredentials", inst).unwrap(),
            Value::Bool(true)
        );
        // Resetting `timeout` to 0 means "no timeout" (no timer armed).
        let port = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        let u = s(&mut fx, &url(port, "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        assert_eq!(host(fx.ctx.0, |h| h.timeouts.len()).unwrap(), 0);
        pump(&mut fx, Duration::from_secs(5));
    }

    // -- caps and teardown -------------------------------------------------

    #[test]
    fn concurrency_cap_is_sixteen() {
        let port = serve_stalled(Duration::from_millis(2500));
        let mut fx = setup();
        let insts: Vec<Gc<Object>> = (0..MAX_CONCURRENT_XHR)
            .map(|_| construct(&mut fx))
            .collect();
        for inst in &insts {
            let u = s(&mut fx, &url(port, "/stall"));
            call_method(&mut fx, "open", *inst, &[sv("GET"), u]).unwrap();
            call_method(&mut fx, "send", *inst, &[]).unwrap();
        }
        assert_eq!(
            host(fx.ctx.0, |h| h.pending.len()).unwrap(),
            MAX_CONCURRENT_XHR
        );
        // The 17th throws before any state lands.
        let extra = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/stall"));
        call_method(&mut fx, "open", extra, &[sv("GET"), u]).unwrap();
        let r = call_method(&mut fx, "send", extra, &[]);
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("in flight")),
            "{r:?}"
        );
        assert_eq!(read_hidden_bool(&fx.heap, extra, XHR_SENT_KEY), Some(false));
    }

    #[test]
    fn remove_xhr_context_cancels_in_flight_requests() {
        let port = serve_slow(
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
            Duration::from_millis(200),
        );
        let mut fx = setup();
        let inst = construct(&mut fx);
        let cb = listener(&mut fx);
        set_attr(&mut fx, "onload", inst, cb).unwrap();
        let u = s(&mut fx, &url(port, "/slow"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        log_clear();
        remove_xhr_context(fx.ctx);
        assert!(host(fx.ctx.0, |h| h.pending.len()).is_err());
        // Let the cancelled worker finish; nothing must be delivered.
        std::thread::sleep(Duration::from_millis(400));
        pump(&mut fx, Duration::from_secs(1));
        assert!(
            !log().iter().any(|e| e.starts_with("load")),
            "events fired after teardown: {:?}",
            log()
        );
        assert!(
            completed_table().lock().unwrap().is_empty() || {
                // Anything left must belong to another test's context.
                !completed_table()
                    .lock()
                    .unwrap()
                    .keys()
                    .any(|(c, _)| *c == fx.ctx.0)
            }
        );
    }

    #[test]
    fn reopen_drops_headers_and_the_previous_response() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\none";
        let port = serve_once(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(port, "/one"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        call_method(&mut fx, "setRequestHeader", inst, &[sv("X-A"), sv("1")]).unwrap();
        call_method(&mut fx, "send", inst, &[]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        assert_eq!(
            str_of(get_attr(&mut fx, "responseText", inst).unwrap()),
            "one"
        );
        // A second open: the header list resets, the body is dropped.
        let u_long0 = s(&mut fx, "http://127.0.0.1:1/never");
        call_method(&mut fx, "open", inst, &[sv("GET"), u_long0]).unwrap();
        assert!(header_pairs_of(&fx.heap, inst).is_empty());
        assert_eq!(str_of(get_attr(&mut fx, "responseText", inst).unwrap()), "");
        assert_eq!(get_attr(&mut fx, "status", inst).unwrap(), Value::Int(0));
    }

    // -- wire-level units --------------------------------------------------

    #[test]
    fn chunked_response_is_decoded() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        let r = parse_response(raw).expect("chunked parse");
        assert_eq!(r.status, 200);
        assert_eq!(r.body, b"Wikipedia".to_vec());
        // Chunk extensions are ignored.
        let raw =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3;foo=bar\r\nabc\r\n0\r\n\r\n";
        assert_eq!(parse_response(raw).unwrap().body, b"abc".to_vec());
        // Truncated chunk data is an error.
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab";
        assert!(parse_response(raw).is_err());
        // A bodyless status ignores whatever follows.
        let raw = b"HTTP/1.1 204 No Content\r\nContent-Length: 5\r\n\r\nxxxxx";
        assert!(parse_response(raw).unwrap().body.is_empty());
        // A truncated Content-Length body is an error.
        let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort";
        assert!(parse_response(raw).is_err());
        // A reply with no length reads to EOF.
        let raw = b"HTTP/1.1 200 OK\r\n\r\nrest-of-body";
        assert_eq!(parse_response(raw).unwrap().body, b"rest-of-body".to_vec());
        // A malformed status line is an error.
        assert!(parse_response(b"BLARG\r\n\r\n").is_err());
    }

    #[test]
    fn request_head_serialization() {
        let head = build_request(
            "POST",
            "example.test",
            8080,
            "/path?q=1",
            &[("X-A".to_string(), "1".to_string())],
            Some(b"body"),
        );
        assert_eq!(
            head,
            "POST /path?q=1 HTTP/1.1\r\nHost: example.test:8080\r\nConnection: close\r\nContent-Length: 4\r\nX-A: 1\r\n\r\n"
        );
        // Default port is omitted from the Host header; no body, no length.
        let head = build_request("GET", "example.test", 80, "/", &[], None);
        assert_eq!(
            head,
            "GET / HTTP/1.1\r\nHost: example.test\r\nConnection: close\r\n\r\n"
        );
        // An explicit Content-Length wins over the implicit one.
        let head = build_request(
            "POST",
            "h",
            80,
            "/",
            &[("Content-Length".to_string(), "9".to_string())],
            Some(b"body"),
        );
        assert_eq!(head.matches("Content-Length").count(), 1);
        // The completeness probe: complete once the length is satisfied.
        assert!(!response_is_complete(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhel"
        ));
        assert!(response_is_complete(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
        ));
        assert!(!response_is_complete(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel"
        ));
        assert!(response_is_complete(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        ));
    }

    #[test]
    fn header_serialization_sorts_and_combines() {
        let headers = vec![
            ("b".to_string(), "2".to_string()),
            ("a".to_string(), "1".to_string()),
            ("a".to_string(), "0".to_string()),
        ];
        assert_eq!(
            serialize_headers(&headers),
            "a: 0, 1\r\nb: 2\r\n".to_string()
        );
        assert_eq!(serialize_headers(&[]), "");
    }

    #[test]
    fn show_error_when_sending_a_non_body_value() {
        let mut fx = setup();
        let inst = construct(&mut fx);
        let u = s(&mut fx, &url(dead_port(), "/x"));
        call_method(&mut fx, "open", inst, &[sv("GET"), u]).unwrap();
        assert!(matches!(
            call_method(&mut fx, "send", inst, &[Value::Int(7)]),
            Err(NativeError::TypeError(_))
        ));
        pump(&mut fx, Duration::from_secs(1));
    }

    #[test]
    fn array_buffer_body_is_sent_verbatim() {
        const REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
        let (port, captured) = serve_capture(REPLY);
        let mut fx = setup();
        let inst = construct(&mut fx);
        let mut obj = Object::new(ObjectKind::ArrayBuffer);
        obj.set_bytes(Some(b"BLOB".to_vec().into_boxed_slice()));
        let buf = fx.heap.alloc_object(obj).unwrap();
        let u = s(&mut fx, &url(port, "/put"));
        call_method(&mut fx, "open", inst, &[sv("PUT"), u]).unwrap();
        call_method(&mut fx, "send", inst, &[Value::Object(buf)]).unwrap();
        pump(&mut fx, Duration::from_secs(5));
        let raw = String::from_utf8_lossy(&captured.lock().unwrap()).into_owned();
        assert!(raw.ends_with("\r\n\r\nBLOB"), "{raw:?}");
        assert!(
            raw.contains("\r\nContent-Type: text/plain;charset=UTF-8\r\n"),
            "{raw:?}"
        );
    }
}
