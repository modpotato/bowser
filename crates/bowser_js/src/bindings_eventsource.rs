//! `EventSource`: the server-sent-events client, as a `bowser_js` bindings
//! island.
//!
//! # What is real
//!
//! * `new EventSource(url, {withCredentials})` parses the URL against the
//!   context's base URL, refuses an empty one (`SyntaxError`), mints an
//!   instance in `CONNECTING`, and hands the request to a worker thread.
//! * `readyState`, `url`, `withCredentials` are prototype accessors, so
//!   page script cannot forge or drift the state every native reads.
//!   `CONNECTING` / `OPEN` / `CLOSED` are defined as locked data
//!   properties on *both* the constructor and the prototype, per WebIDL.
//! * `onopen` / `onmessage` / `onerror` attributes *and*
//!   `addEventListener` / `removeEventListener`, sharing one per-type
//!   listener list per instance (the `bindings_xhr` shape).
//! * `close()` tears the connection down: `readyState` becomes `CLOSED`,
//!   no further events are delivered, and the worker thread stops at its
//!   next wake-up.
//! * A real SSE parser: `data:` buffering with the spec's one-leading-
//!   space strip and trailing-LF removal, `event:` naming, `id:` tracking
//!   (`lastEventId` on each message), `retry:` accepted and ignored,
//!   `:` comment lines dropped, and all three line terminators (CRLF, CR,
//!   LF) — including a CR/LF pair split across two reads.
//!
//! # Network: a hand-rolled streaming HTTP/1.1 GET on a worker thread
//!
//! The private fetch pool in `bindings.rs` is not reachable from a
//! bindings island, and reaching into it is out of scope, so each
//! `new EventSource(url)` moves its connection onto a dedicated
//! `std::thread` (2 MiB stack, named `bowser-eventsource-N`): it dials the
//! host with `std::net::TcpStream`, writes a `GET` with
//! `Accept: text/event-stream`, parses the response head itself, and then
//! streams the body through the SSE parser as bytes arrive.
//!
//! What the client does *not* do, all documented divergences from
//! browsers: no connection pool (every source is its own connection, with
//! `Connection: close`), no `Last-Event-ID` resume on a reconnect, **no
//! automatic reconnect at all** (end of stream or a network failure closes
//! the source permanently — the spec would retry), no redirect following,
//! no compression, and no TLS (`https:` resolves to a connection error
//! because `std` has no TLS; the module reports it through the `error`
//! event).
//!
//! # Completion delivery: a self-arming poll timer on the event loop
//!
//! The worker cannot touch the heap, so it publishes into a
//! `Mutex`-guarded queue shared with the host, and the poll timer drains
//! that queue into real event dispatches on the page thread. There is one
//! poll per open source, re-arming at [`POLL_INTERVAL_MS`] until the
//! worker reports the stream finished and the queue is empty.
//! `EventLoop::has_pending_work()` therefore stays true for as long as a
//! source is live, which is what keeps a headless pump running.
//!
//! [`try_run_eventsource_task`] is the delivery point the embedder chains
//! into `BindingRunner::try_run_task`.
//!
//! The worker sits in a blocking read, so the socket carries a
//! [`READ_POLL_MS`] read timeout: every expiry is the worker's chance to
//! notice its cancel flag (a `close()` or a context teardown) and exit.
//!
//! # Storage and GC
//!
//! Rust-side state holds **no `Gc` handles**: the per-context
//! [`EventSourceHost`] stores ids, timers and the queue `Arc`, and an
//! in-flight instance is rooted through a hidden dense array on a holder
//! object hanging off the page global (the `bindings_xhr` / `bindings_idb`
//! shape). At fire time the instance is recovered by scanning that array
//! for its hidden id, and unrooted once it has closed.
//!
//! Event objects are plain inert objects carrying the fields page code
//! reads (`type`, `target`, `currentTarget`, `isTrusted`, plus `data` /
//! `lastEventId` / `origin` on messages and `error`-adjacent fields on
//! errors) — the engine's real event wrappers are private to
//! `bindings.rs`, so no `preventDefault`/`stopPropagation` machinery is
//! reachable here. That is the same divergence the `bindings_xhr` module
//! documents.
//!
//! # Caps and divergences
//!
//! * [`MAX_CONCURRENT_SOURCES`] = 32 live sources per context; the 33rd
//!   construction throws `TypeError`. Browsers cap per-origin connections
//!   too, just at a different number.
//! * [`MAX_QUEUED_EVENTS`] = 1024 events buffered between the worker and
//!   the poll. Past that the worker drops the *newest* event and bumps a
//!   counter (it must never block, and starving the poll of the oldest
//!   events would reorder the stream).
//! * [`MAX_EVENT_DATA_BYTES`] = 1 MiB per event's `data` buffer; a larger
//!   block is replaced by one `error` event and the source closes.
//! * [`MAX_STREAM_BYTES`] = 16 MiB of body per connection, then the
//!   source errors out (a real page would just keep streaming; this bound
//!   is what keeps a test or a runaway endpoint from pinning the thread
//!   forever).
//! * [`MAX_LISTENERS_PER_TYPE`] = 64 listeners per event type; extras are
//!   silently ignored (an allocation bound, not a DOM rule).
//! * `withCredentials` is stored and never enforced: this client sends no
//!   cookies at all, because the jar lives in the private fetch path.
//! * `readyState` transitions `CONNECTING → OPEN → CLOSED` only; there is
//!   no `CONNECTING`-again state because there is no reconnect.
//! * `error` events carry `{type, phase, target, ...}` with no `status`:
//!   the worker's human-readable reason is reported to the host console
//!   rather than exposed on the event (page code cannot read a
//!   `DOMException`-shaped `error` here yet).
//!
//! # Wiring
//!
//! Installed on every page VM: `bindings.rs` calls `install_eventsource`
//! from `install_web_apis_inner`, `remove_eventsource_context` from
//! `remove_context`, and chains `try_run_eventsource_task` into the
//! `BindingRunner`'s `Task::FireTimer` dispatch next to XHR.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::builtin_object_array::is_callable;
use crate::builtin_reflect_proxy::new_native_constructor;
use crate::event_loop::{ConsoleLevel, EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global holding this module's holder object:
/// an ordinary object whose hidden dense [`OPEN_KEY`] array roots every
/// live `EventSource`.
const ES_HOLDER_KEY: &str = "\u{0}bowser:eventsource";
/// The holder's own context id (a cross-check for stale holders).
const HOLDER_CTX_KEY: &str = "\u{0}bowser:eventsource-holder-ctx";
/// The holder's dense array of rooted instances.
const OPEN_KEY: &str = "\u{0}bowser:eventsource-open";
/// Instance: hidden source id.
const ES_ID_KEY: &str = "\u{0}bowser:eventsource-id";
/// Instance: hidden `readyState` (`0` CONNECTING, `1` OPEN, `2` CLOSED).
const ES_STATE_KEY: &str = "\u{0}bowser:eventsource-state";
/// Instance: hidden serialized URL (the `url` getter's answer).
const ES_URL_KEY: &str = "\u{0}bowser:eventsource-url";
/// Instance: hidden `withCredentials` flag.
const ES_WITH_CREDENTIALS_KEY: &str = "\u{0}bowser:eventsource-with-credentials";
/// Instance: per-type listener array prefix (`added with the event type`).
const LISTENERS_KEY_PREFIX: &str = "\u{0}bowser:eventsource-l:";
/// Instance: per-type `on<event>` attribute prefix.
const ON_KEY_PREFIX: &str = "\u{0}bowser:eventsource-on:";

/// `readyState` and the `on*` attributes this module defines. Any other
/// type is still accepted by `addEventListener` (the spec allows arbitrary
/// SSE event names) and fired when a server names it in an `event:` field.
const EVENT_TYPES: [&str; 3] = ["open", "message", "error"];

/// Callback ids start here so they cannot collide with timers, microtasks,
/// or another island's task space.
pub const FIRST_EVENTSOURCE_CALLBACK_ID: u32 = 0xF100_0000;

/// How often the poll timer looks for queued events, in milliseconds.
const POLL_INTERVAL_MS: u64 = 4;

/// Socket read timeout: the worker's wake-up interval for noticing a
/// cancel, and the granularity at which partial SSE data is parsed.
const READ_POLL_MS: u64 = 50;

/// Response head cap (status line plus fields). A server that never
/// terminates its head is a connection error.
const MAX_HEAD_BYTES: usize = 16 * 1024;

/// One event's `data` buffer cap.
const MAX_EVENT_DATA_BYTES: usize = 1024 * 1024;

/// Events buffered between the worker and the poll.
const MAX_QUEUED_EVENTS: usize = 1024;

/// Body bytes read from one connection before the source errors out.
const MAX_STREAM_BYTES: usize = 16 * 1024 * 1024;

/// Live sources per context.
pub const MAX_CONCURRENT_SOURCES: usize = 32;

/// Listeners per event type per instance.
const MAX_LISTENERS_PER_TYPE: usize = 64;

/// Worker thread stack.
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;
// ---------------------------------------------------------------------------
// Wire-level types: what a worker publishes for the poll to dispatch
// ---------------------------------------------------------------------------

/// One event a worker produces, in stream order. Pure data (no heap
/// handles), so it crosses the thread boundary and waits in the queue.
#[derive(Clone, Debug)]
enum WireEvent {
    /// The response head was accepted: the connection is live.
    Open,
    /// One dispatched server-sent event. `event` is the name from the last
    /// `event:` field (`""` means the default `message`), `data` the joined
    /// `data:` lines, `last_event_id` the current `id:` value.
    Message {
        event: String,
        data: String,
        last_event_id: String,
    },
    /// The connection failed or the body hit a cap: reported as an `error`
    /// event, then the source closes.
    Failure(String),
    /// The server ended the stream normally: the spec would reconnect here;
    /// this client closes instead (see the module docs).
    End,
}

/// The worker ⇄ host handoff for one source.
#[derive(Default)]
struct Shared {
    /// Events the worker produced and the poll has not drained yet.
    queue: Mutex<VecDeque<WireEvent>>,
    /// Set once the worker has nothing more to publish.
    finished: AtomicBool,
    /// Set by `close()` / context teardown: the worker must stop at its
    /// next wake-up and publish nothing further.
    cancel: AtomicBool,
    /// Events dropped because the queue was full, for the host console.
    dropped: Mutex<usize>,
}

impl Shared {
    /// Publish one event, unless the source was cancelled. Never blocks and
    /// never grows past [`MAX_QUEUED_EVENTS`]: past the cap the *newest*
    /// event is dropped, because dropping the oldest would reorder the
    /// stream the page already sees.
    fn publish(&self, ev: WireEvent) {
        if self.cancel.load(Ordering::SeqCst) {
            return;
        }
        let mut q = match self.queue.lock() {
            Ok(q) => q,
            Err(_) => return,
        };
        if q.len() >= MAX_QUEUED_EVENTS {
            if let Ok(mut d) = self.dropped.lock() {
                *d += 1;
            }
            return;
        }
        q.push_back(ev);
    }

    /// Mark the worker done, so the poll knows an empty queue means "close".
    fn finish(&self) {
        self.finished.store(true, Ordering::SeqCst);
    }

    /// Take everything queued.
    fn drain(&self) -> Vec<WireEvent> {
        match self.queue.lock() {
            Ok(mut q) => q.drain(..).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Take (and reset) the dropped-event counter.
    fn take_dropped(&self) -> usize {
        match self.dropped.lock() {
            Ok(mut d) => std::mem::take(&mut *d),
            Err(_) => 0,
        }
    }

    /// Whether the worker has finished and its queue is empty.
    fn idle_and_finished(&self) -> bool {
        if !self.finished.load(Ordering::SeqCst) {
            return false;
        }
        match self.queue.lock() {
            Ok(q) => q.is_empty(),
            Err(_) => true,
        }
    }
}

/// One live source as the host tracks it. Holds no `Gc` handles: the
/// instance is rooted in the holder's [`OPEN_KEY`] array and recovered by
/// [`ES_ID_KEY`] at fire time.
struct Source {
    /// The armed delivery poll.
    timer: TimerId,
    /// Shared with the worker.
    shared: Arc<Shared>,
    /// Serialized origin of the source URL (the `origin` field on message
    /// events). Captured at construction, off the worker.
    origin: String,
}

/// Per-page EventSource state, keyed by context id.
struct EventSourceHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Poll callback → source.
    sources: HashMap<u32, Source>,
    /// Instance id → its poll callback (so `close()` finds the worker).
    by_id: HashMap<u32, u32>,
    next_id: u32,
    next_callback: u32,
}

impl EventSourceHost {
    /// Next instance id (dense, never reused).
    fn next_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = id.wrapping_add(1);
        id
    }

    /// Next callback id in this module's space; wraps back to
    /// [`FIRST_EVENTSOURCE_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_EVENTSOURCE_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, EventSourceHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install the `EventSource` constructor and its prototype on the page's
/// global object.
///
/// `event_loop` carries the delivery polls; `invoker` runs the registered
/// listeners. The argument pair matches
/// [`install_xhr`](crate::bindings_xhr::install_xhr).
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs).
pub(crate) fn install_eventsource(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: an ordinary object whose hidden dense array roots every
    // live instance (the idb/xhr holder shape; reachable from the global,
    // so everything under it survives collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let open = heap.new_dense_array()?;
        heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(open)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(global, ES_HOLDER_KEY, Property::data(Value::Object(holder)))?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            EventSourceHost {
                event_loop,
                invoker,
                global,
                sources: HashMap::new(),
                by_id: HashMap::new(),
                next_id: 0,
                next_callback: FIRST_EVENTSOURCE_CALLBACK_ID,
            },
        );
    });

    // The constructor: a native ctor (so `IsConstructor` holds and `new`
    // reaches it through `active_new_target`), plus the prototype with
    // every accessor and method.
    let ctor = new_native_constructor(heap, "EventSource", n_eventsource_ctor, 1)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            def_native(heap, proto, "close", n_close)?;
            def_native(heap, proto, "addEventListener", n_add_listener)?;
            def_native(heap, proto, "removeEventListener", n_remove_listener)?;
            def_accessor(heap, proto, "readyState", n_ready_state_get, n_readonly_set)?;
            def_accessor(heap, proto, "url", n_url_get, n_readonly_set)?;
            def_accessor(
                heap,
                proto,
                "withCredentials",
                n_with_credentials_get,
                n_readonly_set,
            )?;
            for ty in EVENT_TYPES {
                let (get, set) = handler_pair(ty);
                def_accessor(heap, proto, handler_name(ty), get, set)?;
            }
            // WebIDL constants live on both the interface object and its
            // prototype, non-writable and non-configurable but enumerable.
            define_constants(heap, ctor)?;
            define_constants(heap, proto)?;
            define_to_string_tag(heap, proto, "EventSource")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(global, "EventSource", Property::data(Value::Object(ctor)))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// `CONNECTING`/`OPEN`/`CLOSED` as locked data properties (`0`/`1`/`2`).
fn define_constants(heap: &mut Heap, obj: Gc<Object>) -> Result<(), AllocError> {
    for (name, value) in [("CONNECTING", 0), ("OPEN", 1), ("CLOSED", 2)] {
        heap.define_property_str(
            obj,
            name,
            Property {
                value: Value::Int(value),
                writable: false,
                enumerable: true,
                configurable: false,
            },
        )?;
    }
    Ok(())
}

/// The `on<type>` attribute name for an event type.
fn handler_name(ty: &str) -> &'static str {
    match ty {
        "open" => "onopen",
        "message" => "onmessage",
        _ => "onerror",
    }
}

/// The `(getter, setter)` native pair for one event type.
fn handler_pair(ty: &str) -> (crate::value::NativeFn, crate::value::NativeFn) {
    fn get_open(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "open")
    }
    fn set_open(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "open", a)
    }
    fn get_msg(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "message")
    }
    fn set_msg(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "message", a)
    }
    fn get_err(heap: &mut Heap, this: Value, _a: &[Value]) -> Result<Value, NativeError> {
        handler_get(heap, this, "error")
    }
    fn set_err(heap: &mut Heap, this: Value, a: &[Value]) -> Result<Value, NativeError> {
        handler_set(heap, this, "error", a)
    }
    match ty {
        "open" => (get_open, set_open),
        "message" => (get_msg, set_msg),
        _ => (get_err, set_err),
    }
}

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key (the `bindings_xhr`
/// twin — the builtin one is private to its module).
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

/// Tear down a context's EventSource state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab closes.
/// Cancels every worker, clears every poll, and forgets the host. Safe for
/// a context that never installed EventSource, and idempotent.
pub(crate) fn remove_eventsource_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for source in host.sources.values() {
            host.event_loop.clear_timeout(source.timer);
            source.shared.cancel.store(true, Ordering::SeqCst);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids so the embedder's runner can chain this
/// after the other island dispatchers.
pub(crate) fn try_run_eventsource_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    let ours = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .is_some_and(|h| h.sources.contains_key(&callback))
    });
    if !ours {
        return false;
    }
    poll_source(heap, ctx, callback);
    true
}

/// Run `f` against the calling context's [`EventSourceHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut EventSourceHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("EventSource: context is gone"))
    })
}

/// The EventSource holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(ES_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("EventSource: context is gone")),
        },
        None => Err(err_type("EventSource: context is gone")),
    }
}

/// The holder's [`OPEN_KEY`] array.
fn open_array(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let holder = holder_of(heap, ctx)?;
    match heap.get_property(holder, Wtf8::from_str(OPEN_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("EventSource: context is gone")),
        },
        None => Err(err_type("EventSource: context is gone")),
    }
}

/// Find the instance whose hidden id matches `id` by scanning the holder's
/// open array (the handle lives only in the heap, never in Rust state).
fn find_instance(heap: &Heap, ctx: ContextId, id: u32) -> Option<Gc<Object>> {
    let open = open_array(heap, ctx).ok()?;
    let len = heap.dense_len(open);
    for i in 0..len {
        let Some(Value::Object(inst)) = heap.dense_get(open, i) else {
            continue;
        };
        if read_hidden_int(heap, inst, ES_ID_KEY) == Some(id as i32) {
            return Some(inst);
        }
    }
    None
}

/// Drop an instance from the holder's open array (the dense store has no
/// in-place delete, so it is rebuilt without the entry).
fn unroot_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let open = open_array(heap, ctx)?;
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
    let holder = holder_of(heap, ctx)?;
    heap.define_property_str(holder, OPEN_KEY, Property::data(Value::Object(fresh)))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(())
}

/// Root a live instance in the holder's open array.
fn root_instance(heap: &mut Heap, ctx: ContextId, inst: Gc<Object>) -> Result<(), NativeError> {
    let open = open_array(heap, ctx)?;
    heap.dense_push(open, Value::Object(inst))
        .map_err(|_| NativeError::OutOfMemory)
}
// ---------------------------------------------------------------------------
// Instance construction and hidden-slot helpers
// ---------------------------------------------------------------------------

/// `new EventSource(url, {withCredentials})`.
///
/// `url` is required: a missing/empty one throws `TypeError` (a browser
/// rejects an empty URL because it does not parse — this module reports the
/// empty case explicitly so a bare test heap still gets a clear message).
/// `withCredentials` is read off an options bag and stored, never enforced.
/// The instance lands in `CONNECTING` and the worker starts immediately.
fn n_eventsource_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_context(heap, "EventSource")?;
    let raw_url = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let with_credentials = options_bool(heap, args.get(1).copied(), "withCredentials")?;
    let (serialized, origin) = resolve_url(heap, ctx, &raw_url)?;
    let id = host(ctx.0, |h| h.next_id())?;
    let proto = ctor_proto(heap);
    let inst = build_instance(heap, ctx, id, proto, &serialized, with_credentials)?;

    // Cap before anything observable lands: an over-cap construction leaves
    // no instance, no worker and no armed timer behind.
    let over_cap = host(ctx.0, |h| h.sources.len() >= MAX_CONCURRENT_SOURCES)?;
    if over_cap {
        return Err(err_type(format!(
            "EventSource: this context already has {MAX_CONCURRENT_SOURCES} sources open"
        )));
    }

    let shared = Arc::new(Shared::default());
    host(ctx.0, |h| {
        let poll = h.next_callback();
        let timer = h.event_loop.set_timeout(poll, POLL_INTERVAL_MS);
        h.sources.insert(
            poll,
            Source {
                timer,
                shared: Arc::clone(&shared),
                origin,
            },
        );
        h.by_id.insert(id, poll);
    })?;
    root_instance(heap, ctx, inst)?;
    spawn_worker(serialized, with_credentials, id, shared);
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

/// Read one boolean off an options bag: `false` for a missing bag, a
/// non-object bag, or an absent member.
fn options_bool(heap: &mut Heap, options: Option<Value>, name: &str) -> Result<bool, NativeError> {
    let Some(Value::Object(obj)) = options else {
        return Ok(false);
    };
    match heap.get_property(obj, Wtf8::from_str(name)) {
        Some(p) => Ok(p.value.is_truthy()),
        None => Ok(false),
    }
}

/// Resolve the source URL against the context's base URL. Returns the
/// serialization (what the worker dials and the `url` getter reports) and
/// the serialized origin (the `origin` field on message events).
fn resolve_url(
    heap: &mut Heap,
    ctx: ContextId,
    raw: &str,
) -> Result<(String, String), NativeError> {
    if raw.is_empty() {
        return Err(err_type(
            "Failed to construct 'EventSource': The URL is empty.",
        ));
    }
    let base = crate::bindings::web_apis(ctx).map(|apis| apis.borrow().base_url.clone());
    let parsed = bowser_url::parse(raw, base.as_ref()).map_err(|e| {
        NativeError::SyntaxError(format!(
            "Failed to construct 'EventSource': invalid URL: {e}"
        ))
    })?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err(NativeError::SyntaxError(format!(
            "Failed to construct 'EventSource': URL scheme '{scheme}' is not supported."
        )));
    }
    let _ = heap;
    Ok((
        parsed.serialize_without_fragment(),
        parsed.origin_serialized(),
    ))
}

/// Build one `EventSource` in its `CONNECTING` state. The public members
/// live on the prototype; everything here is a hidden slot.
fn build_instance(
    heap: &mut Heap,
    ctx: ContextId,
    id: u32,
    proto: Option<Gc<Object>>,
    url: &str,
    with_credentials: bool,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(obj, Value::Object(p));
        }
        def_hidden(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, obj, ES_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, obj, ES_STATE_KEY, Value::Int(0))?;
        let url_str = heap.alloc_str(url)?;
        def_hidden(heap, obj, ES_URL_KEY, Value::Str(url_str))?;
        def_hidden(
            heap,
            obj,
            ES_WITH_CREDENTIALS_KEY,
            Value::Bool(with_credentials),
        )?;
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
        return Err(err_type(format!("EventSource.{what}: invalid receiver")));
    };
    let ctx = read_hidden_int(heap, o, CTX_KEY)
        .ok_or_else(|| err_type(format!("EventSource.{what}: invalid receiver")))?;
    let id = read_hidden_int(heap, o, ES_ID_KEY)
        .ok_or_else(|| err_type(format!("EventSource.{what}: invalid receiver")))?;
    Ok((ContextId(ctx as u32), id as u32))
}

/// The receiver's current `readyState`.
fn state_of(heap: &Heap, o: Gc<Object>) -> i32 {
    read_hidden_int(heap, o, ES_STATE_KEY).unwrap_or(2)
}

/// The readonly no-op setter every attribute pairs with: assignments are
/// silently ignored in sloppy mode and throw in strict mode (the
/// engine-wide `n_readonly_set` convention; that native is private to
/// `bindings.rs`, so this is the module's twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Attribute getters and the listener surface
// ---------------------------------------------------------------------------

/// `readyState`: `0` CONNECTING, `1` OPEN, `2` CLOSED.
fn n_ready_state_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "readyState")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Int(state_of(heap, inst)))
}

/// `url`: the serialized source URL, exactly as it was resolved.
fn n_url_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "url")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(heap
        .get_property(inst, Wtf8::from_str(ES_URL_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `withCredentials`: the stored flag (never enforced; see the module docs).
fn n_with_credentials_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (_ctx, _id) = brand(heap, this, "withCredentials")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    Ok(Value::Bool(
        read_hidden_bool(heap, inst, ES_WITH_CREDENTIALS_KEY).unwrap_or(false),
    ))
}

/// `close()`: stop the source. Idempotent; a `CLOSED` source stays closed
/// and fires nothing.
fn n_close(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = brand(heap, this, "close")?;
    let Value::Object(inst) = this else {
        unreachable!("brand accepted the receiver");
    };
    // `CLOSED` already: nothing to do (the spec's early return).
    if state_of(heap, inst) == 2 {
        return Ok(Value::Undefined);
    }
    set_hidden(heap, inst, ES_STATE_KEY, Value::Int(2))?;
    shut_down(heap, ctx, id);
    Ok(Value::Undefined)
}

/// Tear one source down: clear its poll, cancel its worker, drop the host
/// entry, and unroot the instance. The instance's own state is the caller's
/// business (the failure paths set `CLOSED` themselves before calling).
fn shut_down(heap: &mut Heap, ctx: ContextId, id: u32) {
    host(ctx.0, |h| {
        let Some(poll) = h.by_id.remove(&id) else {
            return;
        };
        if let Some(source) = h.sources.remove(&poll) {
            h.event_loop.clear_timeout(source.timer);
            source.shared.cancel.store(true, Ordering::SeqCst);
        }
    })
    .ok();
    if let Some(inst) = find_instance(heap, ctx, id) {
        let _ = unroot_instance(heap, ctx, inst);
    }
}
/// `addEventListener(type, listener)`: appends to that type's per-instance
/// list, ignoring a duplicate registration and a non-callable listener
/// (silently, per the DOM). Unlike `bindings_xhr`, the type is **not**
/// restricted to this module's own event names: an SSE server may name any
/// event in an `event:` field, so any type is storable.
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
    let arr = listeners_of(heap, inst, &ty)?;
    let len = heap.dense_len(arr);
    if len as usize >= MAX_LISTENERS_PER_TYPE {
        return Ok(Value::Undefined);
    }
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
    if !is_callable(heap, cb) {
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
    def_hidden(heap, inst, &listener_key(&ty), Value::Object(fresh))?;
    Ok(Value::Undefined)
}

/// The hidden slot name holding `ty`'s listener array.
fn listener_key(ty: &str) -> String {
    format!("{LISTENERS_KEY_PREFIX}{ty}")
}

/// The per-type listener array on `inst`, created on first use.
fn listeners_of(heap: &mut Heap, inst: Gc<Object>, ty: &str) -> Result<Gc<Object>, NativeError> {
    let key = listener_key(ty);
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

/// Snapshot one per-type listener array before any invocation (a listener
/// may add or remove listeners, which rewrites the hidden arrays).
fn listener_snapshot(heap: &Heap, inst: Gc<Object>, ty: &str) -> Vec<Value> {
    let Some(Value::Object(arr)) = heap
        .get_property(inst, Wtf8::from_str(&listener_key(ty)))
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
// Delivery: poll the worker's queue and dispatch real events
// ---------------------------------------------------------------------------

/// One poll fired for `callback`. Drains the worker's queue in order and
/// dispatches it; re-arms while the source is still live, and tears the
/// source down once the worker has finished and its queue is empty.
fn poll_source(heap: &mut Heap, ctx: ContextId, callback: u32) {
    // Take the shared handle and the source's origin under one short borrow,
    // and confirm the poll is still registered (a `close()` from a listener
    // may have removed it mid-drain).
    let Some((shared, origin)) = host(ctx.0, |h| {
        h.sources
            .get(&callback)
            .map(|s| (Arc::clone(&s.shared), s.origin.clone()))
    })
    .ok()
    .flatten() else {
        return;
    };
    let events = shared.drain();
    let dropped = shared.take_dropped();
    if dropped > 0
        && let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone())
    {
        let msg = format!(
            "EventSource: {dropped} event(s) dropped (the page did not drain the queue fast enough)"
        );
        event_loop.console_log(ConsoleLevel::Warn, &[&msg]);
    }
    for ev in events {
        // Re-check liveness per event: a listener may have called `close()`.
        let alive = host(ctx.0, |h| h.sources.contains_key(&callback)).unwrap_or(false);
        if !alive {
            return;
        }
        dispatch(heap, ctx, callback, &origin, ev);
    }
    // Finished and drained: close the source (no reconnect — see the module
    // docs) and forget the poll.
    if shared.idle_and_finished() {
        let id = host(ctx.0, |h| {
            h.sources.get(&callback).and_then(|_| {
                h.by_id
                    .iter()
                    .find(|(_, p)| **p == callback)
                    .map(|(i, _)| *i)
            })
        })
        .ok()
        .flatten();
        if let Some(id) = id {
            close_source(heap, ctx, id, false);
            shut_down(heap, ctx, id);
        }
        return;
    }
    // Still live: re-arm, recording the new timer id so teardown cancels the
    // live one (the old id just fired).
    host(ctx.0, |h| {
        if let Some(source) = h.sources.get_mut(&callback) {
            source.timer = h.event_loop.set_timeout(callback, POLL_INTERVAL_MS);
        }
    })
    .ok();
}

/// Dispatch one wire event to the instance `callback`'s poll belongs to.
fn dispatch(heap: &mut Heap, ctx: ContextId, callback: u32, origin: &str, ev: WireEvent) {
    let Some(id) = host(ctx.0, |h| {
        h.by_id
            .iter()
            .find(|(_, p)| **p == callback)
            .map(|(i, _)| *i)
    })
    .ok()
    .flatten() else {
        return;
    };
    let Some(inst) = find_instance(heap, ctx, id) else {
        return;
    };
    // A closed instance receives nothing.
    if state_of(heap, inst) == 2 {
        return;
    }
    match ev {
        WireEvent::Open => {
            // `OPEN` before the event: a listener reading `readyState` sees it.
            let _ = set_hidden(heap, inst, ES_STATE_KEY, Value::Int(1));
            fire_event(heap, ctx, inst, "open", None, origin);
        }
        WireEvent::Message {
            event,
            data,
            last_event_id,
        } => {
            let ty = if event.is_empty() { "message" } else { &event };
            fire_event(heap, ctx, inst, ty, Some((&data, &last_event_id)), origin);
        }
        WireEvent::Failure(reason) => {
            if let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone()) {
                let msg = format!("EventSource: {reason}");
                event_loop.console_log(ConsoleLevel::Error, &[&msg]);
            }
            close_source(heap, ctx, id, true);
        }
        WireEvent::End => {
            // A normal end of stream: no `error` event, just `CLOSED` (the
            // spec would reconnect; this client does not — module docs).
            close_source(heap, ctx, id, false);
        }
    }
}

/// Move a source to `CLOSED`, optionally firing the `error` event first
/// (the failure path does; `close()` and a clean end of stream do not).
fn close_source(heap: &mut Heap, ctx: ContextId, id: u32, with_error: bool) {
    let Some(inst) = find_instance(heap, ctx, id) else {
        return;
    };
    if state_of(heap, inst) == 2 {
        return;
    }
    let _ = set_hidden(heap, inst, ES_STATE_KEY, Value::Int(2));
    if with_error {
        let origin = host(ctx.0, |h| {
            h.by_id
                .get(&id)
                .and_then(|p| h.sources.get(p))
                .map(|s| s.origin.clone())
        })
        .ok()
        .flatten()
        .unwrap_or_default();
        fire_event(heap, ctx, inst, "error", None, &origin);
    }
}

/// Fire one event type on `inst`: the `on<type>` attribute first, then the
/// `addEventListener` list in registration order (the DOM's "event handlers
/// are the first listener" ordering). A throwing listener is
/// report-and-continue, the discipline every dispatch path in this crate
/// follows.
fn fire_event(
    heap: &mut Heap,
    ctx: ContextId,
    inst: Gc<Object>,
    ty: &str,
    payload: Option<(&str, &str)>,
    origin: &str,
) {
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    // Snapshot both listener sources before any invocation.
    let attribute = heap
        .get_property(inst, Wtf8::from_str(&format!("{ON_KEY_PREFIX}{ty}")))
        .map(|p| p.value)
        .filter(|v| is_callable(heap, *v));
    let listed = listener_snapshot(heap, inst, ty);
    let mut all: Vec<Value> = Vec::with_capacity(listed.len() + 1);
    if let Some(a) = attribute {
        all.push(a);
    }
    all.extend(listed);
    for cb in all {
        // One event object per listener so a listener that mutates it cannot
        // leak state into its siblings (the `bindings_xhr` shape).
        let Ok(event) = make_event(heap, inst, ty, payload, origin) else {
            continue;
        };
        let event = Value::Object(event);
        if let Err(msg) =
            invoker
                .borrow()
                .call(heap, cb, Value::Object(inst), std::slice::from_ref(&event))
            && let Ok(event_loop) = host(ctx.0, |h| h.event_loop.clone())
        {
            event_loop.console_log(ConsoleLevel::Error, &[&msg.0]);
        }
    }
}

/// Build the plain event object handed to a listener. See the module docs'
/// divergence note: no real event wrapper machinery is reachable from a
/// bindings island, so this is an inert object carrying the fields page
/// code reads. `payload` is the `(data, lastEventId)` pair on a message and
/// `None` for `open`/`error`.
fn make_event(
    heap: &mut Heap,
    inst: Gc<Object>,
    ty: &str,
    payload: Option<(&str, &str)>,
    origin: &str,
) -> Result<Gc<Object>, AllocError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // Unreachable until the invoker receives it, so root it across the
    // string allocations and `def`s below.
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str(ty)?;
        def(heap, event, "type", Value::Str(type_str))?;
        if let Some((data, last_event_id)) = payload {
            let data_str = heap.alloc_str(data)?;
            def(heap, event, "data", Value::Str(data_str))?;
            let id_str = heap.alloc_str(last_event_id)?;
            def(heap, event, "lastEventId", Value::Str(id_str))?;
        }
        let origin_str = heap.alloc_str(origin)?;
        def(heap, event, "origin", Value::Str(origin_str))?;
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
// ---------------------------------------------------------------------------
// The SSE parser (pure, no heap): lines, fields, dispatch on a blank line
// ---------------------------------------------------------------------------

/// The `text/event-stream` line/field state machine, fed raw body bytes.
///
/// Spec shape: bytes are split into lines on CRLF, CR or LF; each line is
/// `field: value` (with one optional leading space stripped from the
/// value), `:` starts a comment, and a **blank line** dispatches the
/// accumulated event. `data` lines join with LF, a trailing LF is removed,
/// and a lone `data` line with no `event` name dispatches as `message`.
/// An incomplete trailing event is discarded at end of stream (the spec's
/// "any pending data must be discarded" rule), so [`finish`](Self::finish)
/// does not flush.
struct SseParser {
    /// Bytes of a partially received line.
    buf: Vec<u8>,
    /// Pending `data` values, in arrival order.
    data: Vec<String>,
    /// The pending event name (`""` means the default `message`).
    event: String,
    /// The last `id` value seen (`lastEventId` on a dispatched event).
    last_id: String,
}

impl SseParser {
    fn new() -> Self {
        SseParser {
            buf: Vec::new(),
            data: Vec::new(),
            event: String::new(),
            last_id: String::new(),
        }
    }

    /// Feed a chunk of body bytes, dispatching every event it completes.
    /// `Err` is a fatal parse condition (an over-cap `data` buffer).
    fn feed(&mut self, chunk: &[u8], out: &mut dyn FnMut(WireEvent)) -> Result<(), String> {
        self.buf.extend_from_slice(chunk);
        loop {
            let Some((line, consumed)) = take_line(&self.buf) else {
                return Ok(());
            };
            self.buf.drain(..consumed);
            let line = String::from_utf8_lossy(&line).into_owned();
            self.line(&line, out)?;
        }
    }

    /// Handle one complete line (without its terminator).
    fn line(&mut self, line: &str, out: &mut dyn FnMut(WireEvent)) -> Result<(), String> {
        if line.is_empty() {
            return self.dispatch(out);
        }
        // A line starting with a colon is a comment.
        if line.starts_with(':') {
            return Ok(());
        }
        let (field, value) = match line.find(':') {
            Some(i) => (&line[..i], strip_one_space(&line[i + 1..])),
            None => (line, ""),
        };
        match field {
            "data" => {
                let total: usize = self.data.iter().map(|d| d.len() + 1).sum();
                if total + value.len() + 1 > MAX_EVENT_DATA_BYTES {
                    return Err(format!(
                        "an event's data buffer exceeded the {MAX_EVENT_DATA_BYTES}-byte limit"
                    ));
                }
                self.data.push(value.to_string());
            }
            "event" => self.event = value.to_string(),
            // An `id` carrying U+0000 is ignored, per the spec.
            "id" if !value.contains('\u{0}') => self.last_id = value.to_string(),
            "id" => {}
            // `retry` only tunes reconnection, and this client never
            // reconnects (module docs), so it is parsed and dropped.
            _ => {}
        }
        Ok(())
    }

    /// A blank line arrived: dispatch the pending event, if any.
    fn dispatch(&mut self, out: &mut dyn FnMut(WireEvent)) -> Result<(), String> {
        if self.data.is_empty() {
            // Nothing buffered: reset the event name and return (the spec's
            // "data buffer is empty" step).
            self.event.clear();
            return Ok(());
        }
        let data = std::mem::take(&mut self.data).join("\n");
        let event = std::mem::take(&mut self.event);
        out(WireEvent::Message {
            event,
            data,
            last_event_id: self.last_id.clone(),
        });
        Ok(())
    }

    /// End of stream: an unterminated event is discarded (the spec rule),
    /// so this only releases buffers.
    fn finish(&mut self) {
        self.buf.clear();
        self.data.clear();
        self.event.clear();
    }
}

/// Strip one leading U+0020 from a field value (the only space the spec
/// removes; further spaces are data).
fn strip_one_space(v: &str) -> &str {
    v.strip_prefix(' ').unwrap_or(v)
}

/// Pull one complete line off the front of `buf`: `(bytes, consumed)`.
///
/// `None` means incomplete — either no terminator yet, or a trailing lone
/// CR whose `\n` may still be in the next chunk (the split-terminator case
/// the spec explicitly covers).
fn take_line(buf: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut i = 0usize;
    while i < buf.len() {
        match buf[i] {
            b'\n' => return Some((buf[..i].to_vec(), i + 1)),
            b'\r' => {
                let next = buf.get(i + 1).copied();
                return match next {
                    Some(b'\n') => Some((buf[..i].to_vec(), i + 2)),
                    Some(_) => Some((buf[..i].to_vec(), i + 1)),
                    // A trailing CR: the pair may straddle two reads.
                    None => None,
                };
            }
            _ => i += 1,
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The worker: dial, write the request, stream the body through the parser
// ---------------------------------------------------------------------------

/// Move one source onto a worker thread. The thread owns its copies of
/// everything it needs (no heap access, no host access) and publishes into
/// the shared queue, which the poll timer drains on the page thread.
fn spawn_worker(url: String, with_credentials: bool, id: u32, shared: Arc<Shared>) {
    let name = format!("bowser-eventsource-{id}");
    let worker_shared = Arc::clone(&shared);
    let spawn = std::thread::Builder::new()
        .name(name)
        .stack_size(WORKER_STACK_BYTES)
        .spawn(move || {
            match connect_and_stream(&url, with_credentials, &worker_shared) {
                // A clean end of stream: the source closes without an error
                // event (this client never reconnects).
                Ok(()) => worker_shared.publish(WireEvent::End),
                Err(reason) => worker_shared.publish(WireEvent::Failure(reason)),
            }
            worker_shared.finish();
        });
    if spawn.is_err() {
        // No thread available: publish the failure so the poll turns it into
        // an `error` event instead of polling forever.
        shared.publish(WireEvent::Failure(
            "could not start a connection worker".to_string(),
        ));
        shared.finish();
    }
}

/// One streaming `GET`: dial, write the request, accept the head, then feed
/// every body byte through the SSE parser until the server closes (or the
/// source is cancelled / a cap is hit).
///
/// Runs on the worker thread only.
fn connect_and_stream(
    url: &str,
    with_credentials: bool,
    shared: &Arc<Shared>,
) -> Result<(), String> {
    let parsed = bowser_url::parse(url, None).map_err(|e| format!("invalid URL: {e}"))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err(format!("unsupported URL scheme '{scheme}'"));
    }
    if scheme == "https" {
        // `std` has no TLS: an https URL is a connection error here.
        return Err("https is not supported by this client".to_string());
    }
    let host = parsed
        .host()
        .ok_or_else(|| "URL has no host".to_string())?
        .to_string();
    let port = parsed.port().unwrap_or(80);
    let mut path = parsed.path().to_string();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(q) = parsed.query() {
        path.push('?');
        path.push_str(q);
    }
    let request = build_request(&host, port, &path, with_credentials);
    let mut stream =
        TcpStream::connect(format!("{host}:{port}")).map_err(|e| format!("connect failed: {e}"))?;
    stream
        .set_nodelay(true)
        .map_err(|e| format!("socket setup failed: {e}"))?;
    // A read timeout turns the blocking read into a poll, so a cancel (or a
    // teardown) is noticed even while the server is silent.
    stream
        .set_read_timeout(Some(Duration::from_millis(READ_POLL_MS)))
        .map_err(|e| format!("socket setup failed: {e}"))?;
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    stream.flush().map_err(|e| format!("flush failed: {e}"))?;

    // The response head: read until the blank line, bounded.
    let mut head_buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if shared.cancel.load(Ordering::SeqCst) {
            return Ok(());
        }
        if let Some(p) = find_head_end(&head_buf) {
            break p;
        }
        if head_buf.len() > MAX_HEAD_BYTES {
            return Err(format!(
                "the response head exceeded the {MAX_HEAD_BYTES}-byte limit"
            ));
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err("the server closed before sending a complete head".to_string()),
            Ok(n) => head_buf.extend_from_slice(&chunk[..n]),
            Err(e) if is_timeout(&e) => continue,
            Err(e) => return Err(format!("read failed: {e}")),
        }
    };
    let status = parse_status(&head_buf[..head_end])?;
    if status != 200 {
        return Err(format!("the server replied {status}"));
    }
    // Bytes already read past the head belong to the body.
    let mut body_rest = head_buf[head_end..].to_vec();
    shared.publish(WireEvent::Open);

    let mut parser = SseParser::new();
    let mut total = 0usize;
    let mut out = |ev: WireEvent| shared.publish(ev);
    loop {
        if shared.cancel.load(Ordering::SeqCst) {
            return Ok(());
        }
        if !body_rest.is_empty() {
            total += body_rest.len();
            if total > MAX_STREAM_BYTES {
                return Err(format!(
                    "the stream exceeded the {MAX_STREAM_BYTES}-byte limit"
                ));
            }
            parser.feed(&body_rest, &mut out)?;
            body_rest.clear();
            continue;
        }
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body_rest.extend_from_slice(&chunk[..n]),
            Err(e) if is_timeout(&e) => continue,
            Err(e) => return Err(format!("read failed: {e}")),
        }
    }
    parser.finish();
    Ok(())
}

/// A read timeout means "check the cancel flag and keep waiting".
fn is_timeout(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

/// Offset just past the blank line ending the header block.
fn find_head_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
        .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|p| p + 2))
}

/// The status code from the status line of a header block.
fn parse_status(head: &[u8]) -> Result<u16, String> {
    let text = String::from_utf8_lossy(head);
    let line = text
        .lines()
        .next()
        .ok_or_else(|| "empty response head".to_string())?;
    let mut parts = line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(format!("malformed status line: {line}"));
    }
    parts
        .next()
        .ok_or_else(|| format!("malformed status line: {line}"))?
        .parse::<u16>()
        .map_err(|_| format!("malformed status line: {line}"))
}

/// The streaming `GET` head. `Connection: close` because there is no pool;
/// `with_credentials` only adds the cookie-less `Cookie`-adjacent hint of a
/// credentialed request, which this client cannot populate (documented).
fn build_request(host: &str, port: u16, path: &str, with_credentials: bool) -> String {
    let mut out = String::with_capacity(192);
    out.push_str("GET ");
    out.push_str(path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(host);
    if port != 80 {
        out.push(':');
        out.push_str(&port.to_string());
    }
    out.push_str("\r\nAccept: text/event-stream\r\nCache-Control: no-cache\r\n");
    if with_credentials {
        out.push_str("X-Bowser-With-Credentials: 1\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;
    use std::io::Write;
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    // -- fixture -----------------------------------------------------------

    /// A recording invoker that also *runs* native listeners, so the log
    /// below fills exactly the way production dispatch would.
    #[derive(Default)]
    struct RecInvoker {
        calls: RefCell<Vec<(Value, Vec<Value>)>>,
    }

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, args.to_vec()));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = crate::gc::object_kind(o)
            {
                f(heap, this, args).map_err(|e| InvokeError(format!("listener failed: {e:?}")))?;
            }
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing this module's tasks to
    /// [`try_run_eventsource_task`] (mirrors how `BindingRunner` chains the
    /// island dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_eventsource_task(self.heap, self.ctx, &task);
        }
    }

    thread_local! {
        /// Event log: `"{type}:{data}"` per listener invocation.
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn log_clear() {
        LOG.with(|l| l.borrow_mut().clear());
    }

    fn log() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    /// The shared listener: records `type:data` for the event it received.
    fn record(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let Some(Value::Object(e)) = args.first().copied() else {
            LOG.with(|l| l.borrow_mut().push("<non-object>".to_string()));
            return Ok(Value::Undefined);
        };
        let ty = field(heap, e, "type");
        let data = field(heap, e, "data");
        LOG.with(|l| l.borrow_mut().push(format!("{ty}:{data}")));
        Ok(Value::Undefined)
    }

    fn field(heap: &Heap, obj: Gc<Object>, name: &str) -> String {
        match heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
        {
            Some(Value::Str(s)) => s.as_wtf8().to_string(),
            Some(other) => format!("{other:?}"),
            None => "<missing>".to_string(),
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        #[allow(dead_code)] // host holds its own clone; keep this Rc alive for teardown
        invoker: Rc<RefCell<RecInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Fx {
        /// Run the loop until nothing is pending, or `deadline` elapses.
        fn pump(&mut self, deadline: Duration) {
            let start = Instant::now();
            loop {
                {
                    let mut runner = Runner {
                        heap: &mut self.heap,
                        ctx: self.ctx,
                    };
                    self.event_loop.run_until_idle(&mut runner);
                }
                if !self.event_loop.has_pending_work() {
                    return;
                }
                if start.elapsed() > deadline {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        fn ctor(&mut self) -> Value {
            self.heap
                .get_property(self.global, Wtf8::from_str("EventSource"))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined)
        }

        fn proto(&mut self) -> Gc<Object> {
            let Value::Object(c) = self.ctor() else {
                panic!("EventSource ctor missing");
            };
            match self.heap.get_property(c, Wtf8::from_str("prototype")) {
                Some(p) => match p.value {
                    Value::Object(o) => o,
                    v => panic!("prototype is not an object: {v:?}"),
                },
                None => panic!("prototype missing"),
            }
        }

        /// `new EventSource(url, init)` through the constructor native with
        /// the `new.target` the engine would set.
        fn construct(
            &mut self,
            url: &str,
            with_credentials: bool,
        ) -> Result<Gc<Object>, NativeError> {
            let c = self.ctor();
            let u = self.heap.alloc_str(url).unwrap();
            let opts = self
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            self.heap
                .define_property_str(
                    opts,
                    "withCredentials",
                    Property::data(Value::Bool(with_credentials)),
                )
                .unwrap();
            let prev = crate::vm::set_new_target(Some(c));
            let r = n_eventsource_ctor(
                &mut self.heap,
                Value::Undefined,
                &[Value::Str(u), Value::Object(opts)],
            );
            crate::vm::set_new_target(prev);
            match r? {
                Value::Object(o) => Ok(o),
                v => panic!("instance is not an object: {v:?}"),
            }
        }

        /// Drive a prototype method by name.
        fn call_method(
            &mut self,
            name: &str,
            this: Gc<Object>,
            args: &[Value],
        ) -> Result<Value, NativeError> {
            let p = self.proto();
            let f = match self.heap.get_property(p, Wtf8::from_str(name)) {
                Some(p) => match p.value {
                    Value::Object(o) => o,
                    v => panic!("{name} is not a function: {v:?}"),
                },
                None => panic!("prototype.{name} missing"),
            };
            match crate::gc::object_kind(f) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), args),
                k => panic!("{name} is not a native: {k:?}"),
            }
        }

        /// Read an accessor's getter result.
        fn get_attr(&mut self, name: &str, this: Gc<Object>) -> Result<Value, NativeError> {
            let p = self.proto();
            let acc = self
                .heap
                .get_accessor(p, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no {name} accessor"));
            let Value::Object(g) = acc.get else {
                panic!("{name} getter not callable");
            };
            match crate::gc::object_kind(g) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), &[]),
                k => panic!("{name} getter is not a native: {k:?}"),
            }
        }

        /// Write through an accessor's setter.
        fn set_attr(
            &mut self,
            name: &str,
            this: Gc<Object>,
            v: Value,
        ) -> Result<Value, NativeError> {
            let p = self.proto();
            let acc = self
                .heap
                .get_accessor(p, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no {name} accessor"));
            let Value::Object(s) = acc.set else {
                panic!("{name} setter not callable");
            };
            match crate::gc::object_kind(s) {
                ObjectKind::NativeFunction(n) => n(&mut self.heap, Value::Object(this), &[v]),
                k => panic!("{name} setter is not a native: {k:?}"),
            }
        }

        /// A callable listener value (the shared `record` native).
        fn listener(&mut self) -> Value {
            let f = self
                .heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap();
            if let Some(fp) = self.heap.function_prototype {
                self.heap.set_prototype(f, Value::Object(fp));
            }
            Value::Object(f)
        }

        /// Register the recording listener for `ty` through
        /// `addEventListener`.
        fn listen(&mut self, es: Gc<Object>, ty: &str) {
            let cb = self.listener();
            let t = self.heap.alloc_str(ty).unwrap();
            self.call_method("addEventListener", es, &[Value::Str(t), cb])
                .expect("addEventListener");
        }
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_eventsource_context(self.ctx);
            log_clear();
        }
    }

    /// A fresh context id per fixture, so the thread-local host table never
    /// confuses two tests.
    fn next_ctx() -> ContextId {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(9000);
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
        // A real clock: the workers do real socket I/O.
        let event_loop = Rc::new(EventLoop::new());
        install_eventsource(&mut heap, global, ctx, event_loop.clone(), invoker_obj)
            .expect("install");
        log_clear();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    // -- canned SSE servers ------------------------------------------------

    /// Serve exactly one connection: read the request, write `head` and then
    /// every one of `chunks` (with `gap_ms` between them), then close.
    /// Returns the port.
    fn serve_chunks(head: &'static str, chunks: Vec<&'static str>, gap_ms: u64) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 16384];
                let _ = std::io::Read::read(&mut stream, &mut buf);
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.flush();
                for c in chunks {
                    if gap_ms > 0 {
                        std::thread::sleep(Duration::from_millis(gap_ms));
                    }
                    let _ = stream.write_all(c.as_bytes());
                    let _ = stream.flush();
                }
            }
        });
        port
    }

    /// A 200 head with the SSE content type.
    const SSE_HEAD: &str =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n";

    fn url_for(port: u16) -> String {
        format!("http://127.0.0.1:{port}/events")
    }
    // -- small helpers -----------------------------------------------------

    fn own(heap: &Heap, obj: Gc<Object>, key: &str) -> Value {
        heap.get_property(obj, Wtf8::from_str(key))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn str_of(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("not a string: {other:?}"),
        }
    }

    fn int_of(v: Value) -> i32 {
        match v {
            Value::Int(i) => i,
            other => panic!("not an int: {other:?}"),
        }
    }

    /// The `type` field of every logged event, in order.
    fn types() -> Vec<String> {
        log()
            .into_iter()
            .map(|e| e.split(':').next().unwrap_or("").to_string())
            .collect()
    }

    /// The `data` field of every logged event, in order (empty for events
    /// that carry none).
    fn datas() -> Vec<String> {
        log()
            .into_iter()
            .map(|e| e.split_once(':').map(|(_, d)| d).unwrap_or("").to_string())
            .filter(|d| d != "<missing>" && !d.is_empty())
            .collect()
    }

    /// A port that is bound and then released, so nothing listens on it.
    fn dead_port() -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        port
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn surface_constants_prototype_and_defaults() {
        let mut fx = setup();
        let ctor = fx.ctor();
        let Value::Object(ctor_obj) = ctor else {
            panic!("ctor not an object");
        };
        let proto = fx.proto();

        // WebIDL constants live on both the interface object and the
        // prototype, non-writable / non-configurable.
        for obj in [ctor_obj, proto] {
            assert_eq!(int_of(own(&fx.heap, obj, "CONNECTING")), 0);
            assert_eq!(int_of(own(&fx.heap, obj, "OPEN")), 1);
            assert_eq!(int_of(own(&fx.heap, obj, "CLOSED")), 2);
            let p = fx.heap.get_property(obj, Wtf8::from_str("OPEN")).unwrap();
            assert!(!p.writable, "OPEN must be read-only");
            assert!(!p.configurable, "OPEN must be non-configurable");
        }
        // The prototype's `constructor` points back at the ctor.
        assert_eq!(own(&fx.heap, proto, "constructor"), Value::Object(ctor_obj));
        // `[Symbol.toStringTag]`.
        let sym = fx
            .heap
            .well_known_symbol(WellKnown::ToStringTag)
            .expect("tag symbol");
        let tag = fx
            .heap
            .get_property_key(proto, PropKey::Symbol(sym))
            .map(|p| p.value);
        assert_eq!(tag.map(str_of).as_deref(), Some("EventSource"));

        // A fresh instance: CONNECTING, the resolved url, the stored flag.
        let port = serve_chunks(SSE_HEAD, vec![], 0);
        let es = fx.construct(&url_for(port), true).expect("construct");
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 0);
        assert_eq!(
            str_of(fx.get_attr("url", es).unwrap()),
            url_for(port),
            "url reports the resolved serialization"
        );
        assert_eq!(
            fx.get_attr("withCredentials", es).unwrap(),
            Value::Bool(true)
        );
        // The instance's prototype chain reaches EventSource.prototype.
        let inst_proto = fx.heap.get(es).prototype;
        assert_eq!(inst_proto, Value::Object(proto));
        // Attributes are read-only: the setter accepts and ignores.
        fx.set_attr("readyState", es, Value::Int(7)).unwrap();
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 0);
    }

    #[test]
    fn construct_rejects_bad_urls_and_over_cap() {
        let mut fx = setup();
        let empty = fx.heap.alloc_str("").unwrap();
        let c = fx.ctor();
        let prev = crate::vm::set_new_target(Some(c));
        let r = n_eventsource_ctor(&mut fx.heap, Value::Undefined, &[Value::Str(empty)]);
        crate::vm::set_new_target(prev);
        let err = r.expect_err("empty url must throw");
        assert!(format!("{err:?}").contains("URL is empty"), "{err:?}");

        // A non-http(s) scheme is refused at construction.
        let file = fx.heap.alloc_str("file:///etc/passwd").unwrap();
        let c = fx.ctor();
        let prev = crate::vm::set_new_target(Some(c));
        let r = n_eventsource_ctor(&mut fx.heap, Value::Undefined, &[Value::Str(file)]);
        crate::vm::set_new_target(prev);
        let err = r.expect_err("file: must throw");
        assert!(format!("{err:?}").contains("not supported"), "{err:?}");

        // The per-context cap: the 33rd source throws.
        let port = serve_chunks(SSE_HEAD, vec![], 0);
        let url = url_for(port);
        let mut made = 0usize;
        for _ in 0..MAX_CONCURRENT_SOURCES {
            fx.construct(&url, false).expect("under cap");
            made += 1;
        }
        assert_eq!(made, MAX_CONCURRENT_SOURCES);
        let err = fx.construct(&url, false).expect_err("over cap must throw");
        // The URL is fine, so this is the cap message, not a URL error.
        assert!(format!("{err:?}").contains("already has"), "{err:?}");
    }

    // -- stream parsing and delivery ---------------------------------------

    #[test]
    fn one_event_then_close_on_end_of_stream() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["data: hello\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "open");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        assert_eq!(types(), ["open", "message"], "open precedes the message");
        assert_eq!(datas(), ["hello"]);
        // The stream ended: CLOSED, with no `error` event (module docs).
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 2);
        assert_eq!(log().len(), 2);
    }

    #[test]
    fn named_events_and_default_message_type() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["event: tick\ndata: 1\n\ndata: 2\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "tick");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        // The named event reaches its own type; the bare one is `message`.
        assert_eq!(datas(), ["1", "2"]);
        assert_eq!(types(), ["tick", "message"]);
    }

    #[test]
    fn data_lines_join_with_newline_and_one_leading_space_is_stripped() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["data: a\ndata:  b\ndata:c\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        // One space stripped per line, the rest is data, LF-joined.
        assert_eq!(datas(), ["a\n b\nc"]);
    }

    #[test]
    fn last_event_id_rides_each_message() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["id: 42\ndata: x\n\ndata: y\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        // Record `type:lastEventId` instead of `type:data`.
        fn record_id(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let Some(Value::Object(e)) = args.first().copied() else {
                return Ok(Value::Undefined);
            };
            let id = field(heap, e, "lastEventId");
            LOG.with(|l| l.borrow_mut().push(format!("id:{id}")));
            Ok(Value::Undefined)
        }
        let f = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(record_id)))
            .unwrap();
        let ty = fx.heap.alloc_str("message").unwrap();
        fx.call_method("addEventListener", es, &[Value::Str(ty), Value::Object(f)])
            .expect("addEventListener");
        fx.pump(Duration::from_secs(10));
        assert_eq!(log(), ["id:42", "id:42"], "the id persists across events");
    }

    #[test]
    fn comments_retry_and_unknown_fields_are_ignored() {
        let mut fx = setup();
        let port = serve_chunks(
            SSE_HEAD,
            vec![": a comment\nretry: 5000\nunknown: z\ndata: v\n\n"],
            0,
        );
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        assert_eq!(datas(), ["v"], "only the data field contributes");
    }

    #[test]
    fn all_three_line_terminators_are_accepted() {
        let mut fx = setup();
        // CRLF, then CR-only, then LF-only; the events must all dispatch.
        let port = serve_chunks(SSE_HEAD, vec!["data: a\r\n\r\ndata: b\r\rdata: c\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        assert_eq!(datas(), ["a", "b", "c"]);
    }

    #[test]
    fn lines_split_across_reads_still_dispatch() {
        let mut fx = setup();
        // The `\r` ends one chunk and its `\n` starts the next: the parser
        // must not treat that as two line terminators.
        let port = serve_chunks(
            SSE_HEAD,
            vec!["data: ab", "c\n\ndata: x\r", "\ndata: y\n\n"],
            40,
        );
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "message");
        fx.pump(Duration::from_secs(10));
        assert_eq!(datas(), ["abc", "x\ny"]);
    }

    #[test]
    fn on_event_handler_attributes_are_invoked() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["data: m\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        for name in ["onopen", "onmessage"] {
            let cb = fx.listener();
            fx.set_attr(name, es, cb).expect("set handler");
        }
        // A non-callable assignment clears the attribute.
        fx.set_attr("onerror", es, Value::Int(1)).expect("set");
        assert_eq!(fx.get_attr("onerror", es).unwrap(), Value::Null);
        fx.pump(Duration::from_secs(10));
        assert_eq!(types(), ["open", "message"]);
    }

    // -- lifecycle ---------------------------------------------------------

    #[test]
    fn close_stops_delivery_and_is_idempotent() {
        let mut fx = setup();
        // The server sends one event immediately and another much later; the
        // page closes before the second can arrive.
        let port = serve_chunks(SSE_HEAD, vec!["data: first\n\n", "data: late\n\n"], 300);
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "message");
        // One short pump: enough for `open` and the first message.
        {
            let mut runner = Runner {
                heap: &mut fx.heap,
                ctx: fx.ctx,
            };
            fx.event_loop.run_until_idle(&mut runner);
        }
        fx.call_method("close", es, &[]).expect("close");
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 2);
        let seen = log().len();
        // A second close is a no-op, and nothing more is delivered.
        fx.call_method("close", es, &[]).expect("close again");
        std::thread::sleep(Duration::from_millis(400));
        fx.pump(Duration::from_secs(2));
        assert_eq!(log().len(), seen, "no events after close()");
        assert!(!log().iter().any(|e| e.contains("late")));
    }

    #[test]
    fn connection_failure_fires_error_then_closes() {
        let mut fx = setup();
        let port = dead_port();
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "open");
        fx.listen(es, "error");
        fx.pump(Duration::from_secs(10));
        assert_eq!(types(), ["error"], "no open, just the error");
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 2);
    }

    #[test]
    fn non_200_status_is_an_error_and_closes() {
        let mut fx = setup();
        let port = serve_chunks(
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
            vec![],
            0,
        );
        let es = fx.construct(&url_for(port), false).expect("construct");
        fx.listen(es, "error");
        fx.pump(Duration::from_secs(10));
        assert_eq!(types(), ["error"]);
        assert_eq!(int_of(fx.get_attr("readyState", es).unwrap()), 2);
    }

    #[test]
    fn remove_event_listener_stops_that_listener() {
        let mut fx = setup();
        let port = serve_chunks(SSE_HEAD, vec!["data: m\n\n"], 0);
        let es = fx.construct(&url_for(port), false).expect("construct");
        let cb = fx.listener();
        let ty = fx.heap.alloc_str("message").unwrap();
        fx.call_method("addEventListener", es, &[Value::Str(ty), cb])
            .expect("add");
        fx.call_method("removeEventListener", es, &[Value::Str(ty), cb])
            .expect("remove");
        fx.pump(Duration::from_secs(10));
        assert!(log().is_empty(), "the removed listener never fires");
    }

    #[test]
    fn parser_rejects_an_over_cap_data_buffer() {
        // Pure-parser check: no socket, no heap. One event's data block past
        // the cap is a fatal parse condition.
        let mut p = SseParser::new();
        let mut seen: Vec<WireEvent> = Vec::new();
        let mut out = |ev: WireEvent| seen.push(ev);
        let big = format!("data: {}\n\n", "x".repeat(MAX_EVENT_DATA_BYTES + 16));
        let err = p
            .feed(big.as_bytes(), &mut out)
            .expect_err("over-cap data must fail");
        assert!(err.contains("data buffer exceeded"), "{err}");
        assert!(seen.is_empty(), "nothing dispatched from a failed block");
    }
}
