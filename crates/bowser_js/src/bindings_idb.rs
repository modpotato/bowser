//! IndexedDB throw-not-implemented stub surface (v1).
//!
//! Every `open()`/`deleteDatabase()` call needs real storage, which the
//! engine does not have yet, so each returns an `IDBOpenDBRequest`-shaped
//! object that fires an `"error"` event (with a `DOMException`-shaped
//! `error` carrying `name: "NotSupportedError"`, `code: 0`) as soon as
//! control returns to the event loop — *never* synchronously inside the
//! call, because page code must get the chance to assign
//! `request.onerror` after `open()` returns. WPT's indexedDB tests rely
//! on exactly that pattern (`const rq = indexedDB.open("db"); rq.onerror
//! = ...` — a synchronous fire would burn the assignment before it
//! lands).
//!
//! What is real:
//! * `indexedDB.cmp(a, b)` — full IDB key comparison: number < date <
//!   string < array, dates compared by their time value, arrays compared
//!   lexicographically and recursively, holes invalid, invalid types
//!   throw `TypeError`. Returns -1/0/1.
//! * Request `addEventListener`/`removeEventListener` with DOM
//!   semantics: duplicate registrations collapse to one, fired in
//!   registration order with `this` = the request.
//! * `onerror`/`onsuccess` IDL attributes: `null` when nothing is set;
//!   assigning a callable installs it as the sole listener of that
//!   type; assigning anything else clears the type's set; the getter
//!   never exposes the hidden listener array.
//!
//! Deliberate divergences (real storage-layer work would subsume them):
//! * No real database semantics: every request errors with
//!   `NotSupportedError`, so `onsuccess` never fires and its getter
//!   returns `null` forever. The event's `error` is spec-shaped, so WPT
//!   asserts on `e.error.name` classify as expected-failure rather than
//!   timing out on an event that never arrives.
//! * String keys compare on their WTF-8 byte encoding, not at the
//!   code-point level exposed by JS (how `Str::as_wtf8` works here);
//!   for ASCII test purposes the difference is invisible.
//! * `indexedDB.databases()` is not installed: the promise-based
//!   variant would need the storage layer to resolve anything but an
//!   empty list, and lying about a list that is always `[]` buys
//!   nothing. Deferring.
//!
//! Dispatch model: each request's error event is a **delay-0 timer task**
//! on the page's [`EventLoop`], exactly how
//! [`bindings_idle`](crate::bindings_idle) rides
//! [`EventLoop::set_timeout`]. The request object is rooted through a
//! hidden dense holder array property on the page's global (it is
//! dropped from the holder when the task fires) so the collector keeps
//! it alive until then; the timer's `callback` id is a dense offset
//! from [`FIRST_IDB_CALLBACK_ID`], keeping this module's ids disjoint
//! from every other module's (see `bindings_timers`'s module docs on
//! the id-space convention).
//!
//! Listener storage and GC: callbacks live in dense arrays in a hidden
//! object property on the request, keyed per event type
//! (`"\u{0}bowser:idb-listeners:error"` and `"...:success"`), rooted via
//! the request's own reachability. At fire time the listener list is
//! snapshotted before any invocation: a listener added mid-dispatch
//! never runs this round (report-and-continue discipline, same shape as
//! the media module's change dispatch).
//!
//! `this` at fire time is the request object itself (DOM event-handler
//! semantics), and the single event argument is a plain `{type, target,
//! currentTarget, trusted, error}` object — the same shape the media
//! module's change events use, so no prototype machinery is needed.
//!
//! Installation: [`install_idb`] wires the `indexedDB` factory (with its
//! hidden ctx tag) into the global; [`remove_idb_context`] tears it down
//! alongside [`remove_context`](crate::bindings::remove_context) when
//! the tab closes. The module is installed by `install_web_apis_inner`,
//! where the event loop and invoker are always in scope (production and
//! test installs pass `with_timers: true`).
//!
//! WPT: indexedDB tests that merely *open* and assign `onerror` now see
//! the error fire instead of hanging on an event that never arrives.
//!
//! Module ownership note: this file is a bindings island — it must not
//! edit `bindings.rs`; all shared helpers come from it
//! (`def_native`, `arg_to_string`, `with_temp_root`, `CTX_KEY`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native,
    with_temp_root,
};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden global property holding the request-holder object installed by
/// [`install_idb`]: itself an ordinary object whose hidden dense array
/// property [`OPEN_KEY`] roots every live request.
const IDB_HOLDER_KEY: &str = "\u{0}bowser:idb";

/// Hidden property on the holder naming the ctx it belongs to.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:idb-holder-ctx";

/// Hidden dense-array property on the holder object indexing live
/// requests in creation order.
const OPEN_KEY: &str = "\u{0}bowser:idb-open";

/// Hidden property on each request naming its [`ContextId`].
const REQ_CTX_KEY: &str = "\u{0}bowser:idb-req-ctx";

/// Hidden property on each request holding its dispatch callback id.
const REQ_CB_KEY: &str = "\u{0}bowser:idb-req-cb";

/// Hidden property on a request holding its per-type listener arrays
/// (itself a hidden object with `"...:error"` / `"...:success"` dense
/// arrays below it).
const REQ_LISTENERS_KEY: &str = "\u{0}bowser:idb-req-listeners";

/// Base offset separating this module's callback ids from every other
/// module's (see module docs). Sits above `FIRST_IDLE_CALLBACK_ID`
/// (`0x4000_0000`, `bindings_idle`) with room below the u32 ceiling.
pub const FIRST_IDB_CALLBACK_ID: u32 = 0x6000_0000;

/// Maximum live (unfired) requests per context: past this, `open()`
/// still returns a request, it just is not rooted and its timer is not
/// set, so it can never fire. Unbounded growth, not correctness, is what
/// a cap guards — same discipline as
/// [`MAX_PENDING_IDLE_CALLBACKS`](crate::bindings_idle::MAX_PENDING_IDLE_CALLBACKS).
pub const MAX_PENDING_IDB_REQUESTS: usize = 1024;

/// Maximum array nesting depth for `indexedDB.cmp` keys: `a.push(a)`
/// builds a self-referential array, so unbounded recursion would chase
/// its tail forever.
const MAX_CMP_ARRAY_DEPTH: u32 = 64;

/// Effective max IDB date value: `8.64e15` ms from the epoch, exactly the
/// spec's upper bound (`Number.MAX_SAFE_INTEGER` of ms) — dates outside
/// it are not valid keys.
const MAX_IDB_DATE_MS: f64 = 8.64e15;

/// Byte prefix in a listener-type key: `"\u{0}bowser:idb-listeners:"`
/// plus the type, giving a per-type hidden dense array under the
/// request's [`REQ_LISTENERS_KEY`] object.
const LISTENERS_KEY_PREFIX: &str = "\u{0}bowser:idb-listeners:";

/// The listener-type strings this module dispatches. `success` has no
/// dispatch path in the stub (every request errors), but the attribute
/// and addEventListener machinery is still installed so page code can
/// probe the surface without crash-on-access.
const LISTENER_TYPES: [&str; 2] = ["error", "success"];

/// Per-page idb state owned by this module, keyed by [`ContextId`].
struct IdbHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Callback id -> timer id of the pending request's error event.
    /// The request itself is *not* stored here (an unrooted `Gc` handle
    /// would be a collector hazard); it is recovered at fire time from
    /// the holder's dense array by matching [`REQ_CB_KEY`].
    pending: HashMap<u32, TimerId>,
    next_callback: u32,
}

impl IdbHost {
    /// Next dense id in this module's space; wraps back to
    /// [`FIRST_IDB_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_IDB_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, IdbHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Installation / teardown
// ---------------------------------------------------------------------------

/// Install the `indexedDB` global on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// identifies the installation, `event_loop` is the page's event loop
/// (request error events ride its timer heap), and `invoker` invokes
/// the JS listener functions when they fire.
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// but does not cancel the previous host's pending timers (that is
/// [`remove_idb_context`]'s job): install once per freshly-minted
/// [`ContextId`].
pub fn install_idb(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // Holder rooting every live request (see module docs). An ordinary
    // object with a hidden dense array; the holder itself is reachable
    // from the global, so everything under it survives collections.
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
            IDB_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            IdbHost {
                event_loop,
                invoker,
                global,
                pending: HashMap::new(),
                next_callback: FIRST_IDB_CALLBACK_ID,
            },
        );
    });

    // The factory carries its own hidden ctx tag (same trick as the
    // media module's receiver tagging), so the global property is a
    // plain data property and no getter dance is needed.
    let factory = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(factory), |heap| {
        heap.define_property_str(factory, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        def_native(heap, factory, "open", n_idb_factory_open)?;
        def_native(
            heap,
            factory,
            "deleteDatabase",
            n_idb_factory_delete_database,
        )?;
        def_native(heap, factory, "cmp", n_idb_factory_cmp)?;
        Ok::<(), AllocError>(())
    })?;
    heap.define_property_str(global, "indexedDB", Property::data(Value::Object(factory)))?;
    Ok(())
}

/// Tear down a context's idb state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every pending request timer and forgets the host.
/// Safe for a context that never installed idb, and idempotent.
pub fn remove_idb_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for timer_id in host.pending.values() {
            host.event_loop.clear_timeout(*timer_id);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module's
/// pending set. Returns `false` for foreign ids, so the embedder's
/// runner can chain it after
/// [`try_run_idle_task`](crate::bindings_idle::try_run_idle_task).
///
/// The request's error event fires here: listener handles are snapshotted
/// before invocation (a listener may add listeners mid-dispatch, which
/// lands next round), and a throwing listener is report-and-continue —
/// one bad callback must not stop the others (same discipline as the
/// timer and media dispatch paths).
pub fn try_run_idb_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the pending entry under one host borrow, then release it
    // before any heap work or JS invocation (a listener can re-enter
    // this module's host table via `open()`).
    let found = HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx.0)
            .and_then(|h| h.pending.remove(&callback))
    });
    let Some(_timer_id) = found else {
        return false;
    };
    // Recover the request object from the holder by callback id. The
    // entry is already consumed, so every path from here reports
    // `true` (ours, handled) — even the drop path when the holder is
    // missing (context torn down mid-flight).
    let Some(request) = find_request_by_cb(heap, ctx, callback) else {
        return true;
    };
    // Unroot the request: it leaves the holder when its dispatch starts
    // (page code can keep its own reference; the holder's job is only
    // to bridge the gap between `open()` and the fire).
    let _ = unroot_request(heap, ctx, request);
    fire_error_event(heap, ctx, request);
    true
}

// ---------------------------------------------------------------------------
// Factory natives
// ---------------------------------------------------------------------------

/// `IDBFactory.open(name, version?)`: validate, then schedule the error
/// event. The name must be a non-empty string; the optional version must
/// be a non-negative integer (WebIDL `unsigned long long`, so `NaN`,
/// negatives, and fractions throw `TypeError` before any allocation).
fn n_idb_factory_open(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if name.is_empty() {
        return Err(type_error(
            "Failed to execute 'open' on 'IDBFactory': The name parameter is empty.",
        ));
    }
    if let Some(v_arg) = args.get(1).filter(|v| !matches!(v, Value::Undefined)) {
        let n = to_number(*v_arg)?;
        if n.is_nan() || n < 0.0 || n.fract() != 0.0 {
            return Err(type_error(
                "Failed to execute 'open' on 'IDBFactory': The version provided ('NaN') is not a valid number.",
            ));
        }
    }
    let ctx = ctx_of(heap, this)?;
    schedule_error_request(heap, ctx, &name)
}

/// `IDBFactory.deleteDatabase(name)`: same stub semantics as `open` —
/// the request object carries `transaction: null` like every stub
/// request, and its error event fires on the loop.
fn n_idb_factory_delete_database(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if name.is_empty() {
        return Err(type_error(
            "Failed to execute 'deleteDatabase' on 'IDBFactory': The name parameter is empty.",
        ));
    }
    let ctx = ctx_of(heap, this)?;
    schedule_error_request(heap, ctx, &name)
}

fn to_number(v: Value) -> Result<f64, NativeError> {
    crate::builtin_object_array::to_number(v)
}

/// Build an `IDBOpenDBRequest`-shaped object: hidden ctx and callback-id
/// properties, per-type listener arrays, `readyState: "pending"`, and
/// the visible event surfaces. The error event is not fired here —
/// see [`schedule_error_request`].
fn build_request(
    heap: &mut Heap,
    ctx: ContextId,
    callback: u32,
) -> Result<Gc<Object>, NativeError> {
    let request = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(request), |heap| {
        def(heap, request, REQ_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, request, REQ_CB_KEY, Value::Int(callback as i32))?;
        // Per-type listener arrays in one hidden container object.
        let listeners = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(listeners), |heap| {
            for ty in LISTENER_TYPES {
                let arr = heap.new_dense_array()?;
                let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
                def(heap, listeners, &key, Value::Object(arr))?;
            }
            Ok::<(), NativeError>(())
        })?;
        def(heap, request, REQ_LISTENERS_KEY, Value::Object(listeners))?;
        let pending_str = heap.alloc_str("pending")?;
        def(heap, request, "readyState", Value::Str(pending_str))?;
        def(heap, request, "result", Value::Null)?;
        def(heap, request, "error", Value::Null)?;
        def(heap, request, "source", Value::Null)?;
        def(heap, request, "transaction", Value::Null)?;
        def_accessor(heap, request, "onerror", n_onerror_get, n_onerror_set)?;
        def_accessor(heap, request, "onsuccess", n_onsuccess_get, n_onsuccess_set)?;
        def_native(heap, request, "addEventListener", n_add_listener)?;
        def_native(heap, request, "removeEventListener", n_remove_listener)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(request)
}

/// Validate and schedule a request's error event: root the request in
/// the holder's open-array, mint a callback id, and arm a delay-0 timer
/// on the page's loop.
fn schedule_error_request(
    heap: &mut Heap,
    ctx: ContextId,
    name: &str,
) -> Result<Value, NativeError> {
    let _ = name;
    // Cap check before any allocation: an over-cap request is returned
    // (page code keeps a reference; it just never fires).
    let count = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.pending.len())
            .unwrap_or(0)
    });
    let holder = holder_of(heap, ctx)?;
    let over_cap = count >= MAX_PENDING_IDB_REQUESTS;
    // Mint the callback id and arm the timer in one host borrow; the
    // request handle moves into the holder, never into Rust-side state.
    let (callback, rooted) = {
        let mut rooted = false;
        let callback = host(ctx.0, |h| {
            let id = h.next_callback();
            if !over_cap {
                let timer_id = h.event_loop.set_timeout(id, 0);
                h.pending.insert(id, timer_id);
                rooted = true;
            }
            id
        })?;
        (callback, rooted)
    };
    let request = build_request(heap, ctx, callback)?;
    if rooted {
        let Value::Object(open) = heap
            .get_property(holder, Wtf8::from_str(OPEN_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Null)
        else {
            return Err(type_error("idb context is gone"));
        };
        heap.dense_push(open, Value::Object(request))
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    Ok(Value::Object(request))
}

/// The [`ContextId`] behind the receiver's hidden id property.
fn ctx_of(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("IndexedDB factory called with invalid receiver"));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(ContextId(id as u32)),
            _ => Err(type_error("IndexedDB factory called with invalid receiver")),
        },
        None => Err(type_error("IndexedDB factory called with invalid receiver")),
    }
}

/// The request-holder object on the page's global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(IDB_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(type_error("idb context is gone")),
        },
        None => Err(type_error("idb context is gone")),
    }
}

/// Run `f` against the calling context's [`IdbHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut IdbHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("idb context is gone"))
    })
}

// ---------------------------------------------------------------------------
// Listener helpers
// ---------------------------------------------------------------------------

/// The hidden per-type listener-array container on the request.
fn listeners_container_of(heap: &Heap, request: Gc<Object>) -> Option<Gc<Object>> {
    match heap.get_property(request, Wtf8::from_str(REQ_LISTENERS_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Some(o),
            _ => None,
        },
        None => None,
    }
}

/// The dense array for one event type under the request's listener
/// container; an ordinary (missing) container reports no listeners.
fn listeners_for_type(heap: &Heap, request: Gc<Object>, ty: &str) -> Option<Gc<Object>> {
    let container = listeners_container_of(heap, request)?;
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    match heap.get_property(container, Wtf8::from_str(&key)) {
        Some(p) => match p.value {
            Value::Object(o) => Some(o),
            _ => None,
        },
        None => None,
    }
}

/// Snapshot the request's `"error"`-type listener handles: called once
/// before the dispatch loop, so mid-dispatch mutations land next round.
fn listener_snapshot(heap: &Heap, request: Gc<Object>) -> Vec<Value> {
    let Some(arr) = listeners_for_type(heap, request, "error") else {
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

fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(
                object_kind(o),
                ObjectKind::Function(_) | ObjectKind::NativeFunction(_)
            )
    )
}

/// `onerror`/`onsuccess` getter: the type's sole listener or `null` (the
/// hidden plural array is never exposed).
fn attr_listener_get(heap: &Heap, request: Gc<Object>, ty: &str) -> Value {
    match listeners_for_type(heap, request, ty) {
        Some(arr) => heap.dense_get(arr, 0).unwrap_or(Value::Null),
        None => Value::Null,
    }
}

/// `onerror`/`onsuccess` setter: a callable replaces the type's whole
/// set; anything else clears it.
fn set_sole_listener(
    heap: &mut Heap,
    request: Gc<Object>,
    ty: &str,
    value: Value,
) -> Result<Value, NativeError> {
    let Some(container) = listeners_container_of(heap, request) else {
        return Ok(Value::Undefined);
    };
    let fresh = heap.new_dense_array()?;
    if is_callable(value) {
        heap.dense_push(fresh, value)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    def(heap, container, &key, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

/// `addEventListener(type, cb)` on a request: type is advisory (the stub
/// only ever fires `"error"`, but the registration is still recorded so
/// page code probing the surface sees DOM-shaped behavior), a
/// non-callable is a silent no-op, and duplicates collapse to one
/// registration.
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("addEventListener called on invalid receiver"));
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_callable(cb) {
        return Ok(Value::Undefined);
    }
    let Some(arr) = listeners_for_type(heap, obj, &ty) else {
        return Ok(Value::Undefined);
    };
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

/// `removeEventListener(type, cb)`: drop the one matching registration.
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("removeEventListener called on invalid receiver"));
    };
    let ty = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    let Some(arr) = listeners_for_type(heap, obj, &ty) else {
        return Ok(Value::Undefined);
    };
    let len = heap.dense_len(arr);
    let mut removed_one = false;
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    for i in 0..len {
        let Some(v) = heap.dense_get(arr, i) else {
            continue;
        };
        if !removed_one && v == cb {
            removed_one = true;
            continue;
        }
        kept.push(v);
    }
    if !removed_one {
        return Ok(Value::Undefined);
    }
    let fresh = heap.new_dense_array()?;
    for v in kept {
        heap.dense_push(fresh, v)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    let container = listeners_container_of(heap, obj)
        .ok_or_else(|| type_error("request listener container missing"))?;
    let key = format!("{LISTENERS_KEY_PREFIX}{ty}");
    def(heap, container, &key, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

fn n_onerror_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Null);
    };
    Ok(attr_listener_get(heap, obj, "error"))
}

fn n_onerror_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("onerror: invalid receiver"));
    };
    set_sole_listener(
        heap,
        obj,
        "error",
        args.first().copied().unwrap_or(Value::Null),
    )
}

fn n_onsuccess_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Null);
    };
    Ok(attr_listener_get(heap, obj, "success"))
}

fn n_onsuccess_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("onsuccess: invalid receiver"));
    };
    set_sole_listener(
        heap,
        obj,
        "success",
        args.first().copied().unwrap_or(Value::Null),
    )
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Find the request object whose hidden callback id matches `callback`,
/// by scanning the holder's open array (the request handle itself lives
/// only in the heap, never in Rust-side state — see [`IdbHost`]'s
/// `pending` docs).
fn find_request_by_cb(heap: &Heap, ctx: ContextId, callback: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx).ok()?;
    let Value::Object(open) = heap.get_property(holder, Wtf8::from_str(OPEN_KEY))?.value else {
        return None;
    };
    let len = heap.dense_len(open);
    for i in 0..len {
        let Some(Value::Object(request)) = heap.dense_get(open, i) else {
            continue;
        };
        if let Some(p) = heap.get_property(request, Wtf8::from_str(REQ_CB_KEY))
            && let Value::Int(cb) = p.value
            && cb as u32 == callback
        {
            return Some(request);
        }
    }
    None
}

/// Remove the fired request from the holder's open array (page code may
/// keep its own reference; the holder's job ends at the fire).
fn unroot_request(heap: &mut Heap, ctx: ContextId, request: Gc<Object>) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let open = match heap.get_property(holder, Wtf8::from_str(OPEN_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(type_error("idb context is gone")),
        },
        None => return Err(type_error("idb context is gone")),
    };
    let len = heap.dense_len(open);
    for i in 0..len {
        match heap.dense_get(open, i) {
            Some(Value::Object(candidate)) if candidate == request => {
                // Dense arrays have no in-place delete; rebuild without
                // the fired request (same idiom as removeEventListener).
                let fresh = heap.new_dense_array()?;
                for j in 0..len {
                    if let Some(v) = heap.dense_get(open, j) {
                        if let Value::Object(o) = v
                            && o == request
                        {
                            continue;
                        }
                        heap.dense_push(fresh, v)
                            .map_err(|_| NativeError::OutOfMemory)?;
                    }
                }
                def(heap, holder, OPEN_KEY, Value::Object(fresh))?;
                return Ok(());
            }
            _ => continue,
        }
    }
    Ok(())
}

/// Build the error-event object: `{type: "error", target, currentTarget,
/// trusted: true, error: {name: "NotSupportedError", code: 0}}` — the
/// same plain-object shape the media module's change events use.
fn make_error_event(heap: &mut Heap, request: Gc<Object>) -> Result<Gc<Object>, NativeError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str("error")?;
        def(heap, event, "type", Value::Str(type_str))?;
        let name_str = heap.alloc_str("NotSupportedError")?;
        let dom_error = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(dom_error), |heap| {
            def(heap, dom_error, "name", Value::Str(name_str))?;
            def(heap, dom_error, "code", Value::Int(0))?;
            Ok::<(), NativeError>(())
        })?;
        def(heap, event, "error", Value::Object(dom_error))?;
        def(heap, event, "target", Value::Object(request))?;
        def(heap, event, "currentTarget", Value::Object(request))?;
        def(heap, event, "trusted", Value::Bool(true))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(event)
}

/// Fire the request's error event: flip `readyState` to `"done"`, set
/// the `error` property, snapshot the listeners, invoke each with
/// `this` = the request and the event as the sole argument.
fn fire_error_event(heap: &mut Heap, ctx: ContextId, request: Gc<Object>) {
    // readyState transitions to "done" when the dispatch starts (the
    // request's lifetime is the one task it was born with).
    let done_str = match heap.alloc_str("done") {
        Ok(s) => Value::Str(s),
        Err(_) => return,
    };
    let _ = heap.define_property_str(request, "readyState", Property::data(done_str));
    // Mark the request as errored for page-visible `request.error`.
    if let Ok(name_str) = heap.alloc_str("NotSupportedError") {
        let dom_error = match heap.alloc_object(Object::new(ObjectKind::Ordinary)) {
            Ok(o) => o,
            Err(_) => return,
        };
        let _ = with_temp_root(heap, Value::Object(dom_error), |heap| {
            def(heap, dom_error, "name", Value::Str(name_str))?;
            def(heap, dom_error, "code", Value::Int(0))?;
            Ok::<(), NativeError>(())
        });
        let _ =
            heap.define_property_str(request, "error", Property::data(Value::Object(dom_error)));
    }
    // Snapshot before invoking: mid-dispatch additions land next round.
    let listeners = listener_snapshot(heap, request);
    if listeners.is_empty() {
        return;
    }
    let event = match make_error_event(heap, request) {
        Ok(e) => e,
        Err(_) => return,
    };
    // Resolve the invoker from the host (a `Rc` clone out of the table,
    // so the host borrow ends before any JS runs).
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    for func in listeners {
        // Report-and-continue: a throwing listener must not stop the
        // others (same discipline as the timer dispatch path).
        let _ = invoker
            .borrow()
            .call(heap, func, Value::Object(request), &[Value::Object(event)]);
    }
}

// ---------------------------------------------------------------------------
// Key validation and ordering (indexedDB.cmp)
// ---------------------------------------------------------------------------

/// `IDBFactory.cmp(first, second)` — compare two valid IDB keys.
fn n_idb_factory_cmp(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let first = args.first().copied().unwrap_or(Value::Undefined);
    let second = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_valid_key(heap, first, 0) || !is_valid_key(heap, second, 0) {
        return Err(type_error(
            "Failed to execute 'cmp' on 'IDBFactory': The first/second parameter is not a valid key.",
        ));
    }
    Ok(Value::Int(cmp_keys(heap, first, second)))
}

/// Valid IndexedDB key types:
/// - `number`: finite, not NaN
/// - `date`: time value finite and within ±8.64e15 ms of the epoch
/// - `string`: any string
/// - `array`: recursively valid keys, no holes
///
/// Invalid: `boolean`, non-array objects, `null`, `undefined`,
/// `symbol`, `bigint`.
fn is_valid_key(heap: &Heap, v: Value, depth: u32) -> bool {
    if depth > MAX_CMP_ARRAY_DEPTH {
        return false;
    }
    match v {
        Value::Undefined | Value::Null | Value::Bool(_) => false,
        Value::Int(_) => true,
        Value::Float(f) => f.is_finite(),
        Value::Str(_) => true,
        Value::Object(o) => match object_kind(o) {
            ObjectKind::Array => is_array_key(heap, o, depth),
            ObjectKind::Date { value_bits } => {
                let t = f64::from_bits(value_bits);
                t.is_finite() && t.abs() <= MAX_IDB_DATE_MS
            }
            _ => false,
        },
        _ => false,
    }
}

fn is_array_key(heap: &Heap, obj: Gc<Object>, depth: u32) -> bool {
    let len = array_len_of(heap, obj);
    for i in 0..len {
        // Hole => invalid key. `dense_get` reports `None` for
        // hole-or-out-of-bounds, both invalid here.
        match heap.dense_get(obj, i as u64) {
            Some(elem) => {
                if !is_valid_key(heap, elem, depth + 1) {
                    return false;
                }
            }
            None => return false,
        }
    }
    true
}

fn array_len_of(heap: &Heap, obj: Gc<Object>) -> u32 {
    match heap.get_property(obj, Wtf8::from_str("length")) {
        Some(p) => match p.value {
            Value::Int(i) if i >= 0 => i as u32,
            _ => 0,
        },
        None => 0,
    }
}

/// Compare two valid keys: -1 if `a < b`, 0 if equal, 1 if greater.
/// Type ranks: number < date < string < array.
fn cmp_keys(heap: &Heap, a: Value, b: Value) -> i32 {
    let ak = key_rank(&a);
    let bk = key_rank(&b);
    if ak != bk {
        return if ak < bk { -1 } else { 1 };
    }
    match (a, b) {
        (Value::Int(ia), Value::Int(ib)) => match ia.cmp(&ib) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        },
        (Value::Str(sa), Value::Str(sb)) => {
            sa.as_wtf8().as_bytes().cmp(sb.as_wtf8().as_bytes()) as i32
        }
        (Value::Object(ao), Value::Object(bo)) => {
            if let (Some(a_arr), Some(b_arr)) = (arr_of(heap, ao), arr_of(heap, bo)) {
                cmp_arrays(heap, a_arr, b_arr)
            } else if let (Some(a_t), Some(b_t)) = (date_ms_of(heap, ao), date_ms_of(heap, bo)) {
                cmp_f64(a_t, b_t)
            } else {
                0
            }
        }
        _ => cmp_f64(as_f64(a), as_f64(b)),
    }
}

fn key_rank(v: &Value) -> u8 {
    match v {
        Value::Int(_) | Value::Float(_) => 0,
        Value::Object(o) => match object_kind(*o) {
            ObjectKind::Date { .. } => 1,
            ObjectKind::Array => 3,
            _ => 2,
        },
        Value::Str(_) => 2,
        _ => 4,
    }
}

fn cmp_f64(a: f64, b: f64) -> i32 {
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

fn as_f64(v: Value) -> f64 {
    match v {
        Value::Int(i) => f64::from(i),
        Value::Float(f) => f,
        _ => f64::NAN,
    }
}

/// The dense-array view of an `ObjectKind::Array` value, if it is one.
fn arr_of(_heap: &Heap, o: Gc<Object>) -> Option<Gc<Object>> {
    if matches!(object_kind(o), ObjectKind::Array) {
        Some(o)
    } else {
        None
    }
}

/// The time value of an `ObjectKind::Date` object, if it is one.
fn date_ms_of(_heap: &Heap, o: Gc<Object>) -> Option<f64> {
    match object_kind(o) {
        ObjectKind::Date { value_bits } => Some(f64::from_bits(value_bits)),
        _ => None,
    }
}

fn cmp_arrays(heap: &Heap, a: Gc<Object>, b: Gc<Object>) -> i32 {
    let a_elems = array_elems(heap, a);
    let b_elems = array_elems(heap, b);
    let min_len = a_elems.len().min(b_elems.len());
    for i in 0..min_len {
        let c = cmp_keys(heap, a_elems[i], b_elems[i]);
        if c != 0 {
            return c;
        }
    }
    a_elems.len().cmp(&b_elems.len()) as i32
}

fn array_elems(heap: &Heap, obj: Gc<Object>) -> Vec<Value> {
    let len = array_len_of(heap, obj);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        if let Some(v) = heap.dense_get(obj, i as u64) {
            out.push(v);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;
    use crate::gc::PropKey;
    use crate::value::NativeFn;

    /// Recording invoker: captures `(func, this, args)` for assertions.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            Ok(Value::Undefined)
        }
    }

    /// Task runner that hands idb tasks to [`try_run_idb_task`] (mirrors
    /// how `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            if !try_run_idb_task(self.heap, self.ctx, &task) {
                // Foreign id: drop (test fixture; timers module not
                // installed).
            }
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_idb_context(self.ctx);
        }
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(941);
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        install_idb(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        remove_idb_context(ContextId(941));
        install_idb(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    /// The `indexedDB` factory off the fixture's global.
    fn idb(fx: &mut Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("indexedDB"))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn open(fx: &mut Fx, name: &str) -> Value {
        let s = fx.heap.alloc_str(name).unwrap();
        let factory = idb(fx);
        n_idb_factory_open(&mut fx.heap, factory, &[Value::Str(s)]).unwrap()
    }

    fn cmp_call(fx: &mut Fx, a: Value, b: Value) -> i32 {
        let factory = idb(fx);
        match n_idb_factory_cmp(&mut fx.heap, factory, &[a, b]).unwrap() {
            Value::Int(i) => i,
            _ => panic!("cmp did not return an int"),
        }
    }

    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    fn noop(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn int_prop(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
        match heap.get_property(obj, Wtf8::from_str(key)) {
            Some(p) => match p.value {
                Value::Int(i) => Some(i),
                _ => None,
            },
            None => None,
        }
    }

    fn str_prop(heap: &Heap, obj: Gc<Object>, key: &str) -> String {
        match heap.get_property(obj, Wtf8::from_str(key)) {
            Some(p) => match p.value {
                Value::Str(s) => s.as_wtf8().to_string(),
                _ => String::new(),
            },
            None => String::new(),
        }
    }

    #[test]
    fn install_exposes_indexeddb_global() {
        let mut fx = setup();
        assert!(
            matches!(idb(&mut fx), Value::Object(_)),
            "indexedDB must be installed on the global"
        );
    }

    #[test]
    fn open_returns_request_shaped_object() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        assert_eq!(str_prop(&fx.heap, req, "readyState"), "pending");
        assert!(matches!(
            fx.heap
                .get_property(req, Wtf8::from_str("result"))
                .map(|p| p.value),
            Some(Value::Null)
        ));
        assert!(matches!(
            fx.heap
                .get_property(req, Wtf8::from_str("transaction"))
                .map(|p| p.value),
            Some(Value::Null)
        ));
    }

    #[test]
    fn open_fires_error_after_onerror_assignment() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        // Assign AFTER open() returns — the whole point of the deferred
        // dispatch (a sync fire would burn this assignment).
        let cb = callable(&mut fx, noop);
        let _ = n_onerror_set(&mut fx.heap, Value::Object(req), &[cb]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert_eq!(
            fx.invoker.borrow().calls.borrow().len(),
            1,
            "onerror must fire once"
        );
        let (_, this, args) = fx.invoker.borrow().calls.borrow()[0].clone();
        assert!(
            matches!(this, Value::Object(o) if o == req),
            "listener's this must be the request"
        );
        assert_eq!(args.len(), 1, "listener receives the event");
        let Value::Object(event) = &args[0] else {
            panic!("event argument must be an object");
        };
        assert_eq!(str_prop(&fx.heap, *event, "type"), "error");
        assert!(matches!(
            int_prop(&fx.heap, *event, "trusted"),
            Some(1) | None
        ));
        // readyState flipped:
        assert_eq!(str_prop(&fx.heap, req, "readyState"), "done");
    }

    #[test]
    fn fireree_multiple_listeners_registration_order() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let first = callable(&mut fx, noop);
        let second = callable(&mut fx, noop);
        let ty = fx.heap.alloc_str("error").unwrap();
        let _ = n_add_listener(&mut fx.heap, Value::Object(req), &[Value::Str(ty), first]);
        let ty = fx.heap.alloc_str("error").unwrap();
        let _ = n_add_listener(&mut fx.heap, Value::Object(req), &[Value::Str(ty), second]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 2);
        let funcs: Vec<Value> = fx
            .invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(f, _, _)| *f)
            .collect();
        let (f0, f1) = (funcs[0], funcs[1]);
        assert!(
            value_eq(&f0, &first),
            "listeners fire in registration order"
        );
        assert!(
            value_eq(&f1, &second),
            "listeners fire in registration order"
        );
    }

    fn value_eq(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => x == y,
            _ => false,
        }
    }

    #[test]
    fn duplicate_add_event_listener_collapses() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let cb = callable(&mut fx, noop);
        let ty = Value::Str(fx.heap.alloc_str("error").unwrap());
        let _ = n_add_listener(&mut fx.heap, Value::Object(req), &[ty, cb]);
        let _ = n_add_listener(&mut fx.heap, Value::Object(req), &[ty, cb]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert_eq!(
            fx.invoker.borrow().calls.borrow().len(),
            1,
            "duplicate registration collapses"
        );
    }

    #[test]
    fn remove_event_listener_drops_registration() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let cb = callable(&mut fx, noop);
        let ty = Value::Str(fx.heap.alloc_str("error").unwrap());
        let _ = n_add_listener(&mut fx.heap, Value::Object(req), &[ty, cb]);
        let _ = n_remove_listener(&mut fx.heap, Value::Object(req), &[ty, cb]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert_eq!(
            fx.invoker.borrow().calls.borrow().len(),
            0,
            "no listener remains"
        );
    }

    #[test]
    fn onerror_clears_on_non_callable_assignment() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let cb = callable(&mut fx, noop);
        let _ = n_onerror_set(&mut fx.heap, Value::Object(req), &[cb]);
        let before = n_onerror_get(&mut fx.heap, Value::Object(req), &[]).unwrap();
        assert!(value_eq(&before, &cb), "getter returns the callable");
        let _ = n_onerror_set(&mut fx.heap, Value::Object(req), &[Value::Null]);
        let after = n_onerror_get(&mut fx.heap, Value::Object(req), &[]).unwrap();
        assert!(matches!(after, Value::Null), "null clears the listener");
    }

    #[test]
    fn error_event_carries_spec_shape() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let cb = callable(&mut fx, noop);
        let _ = n_onerror_set(&mut fx.heap, Value::Object(req), &[cb]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        let (_, _, args) = fx.invoker.borrow().calls.borrow()[0].clone();
        let Value::Object(event) = &args[0] else {
            panic!("event must be an object");
        };
        assert_eq!(str_prop(&fx.heap, *event, "type"), "error");
        // `event.target` is the request object itself (read the property
        // off the event, then pointer-compare to the request):
        let target = match fx
            .heap
            .get_property(*event, Wtf8::from_str("target"))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            _ => panic!("event.target must be an object"),
        };
        assert!(
            std::ptr::addr_eq(target.as_ptr(), req.as_ptr()),
            "event.target is the request object"
        );
        // error property carries NotSupportedError shape:
        let err_obj = match fx
            .heap
            .get_property(*event, Wtf8::from_str("error"))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            _ => panic!("event.error must be an object"),
        };
        assert_eq!(str_prop(&fx.heap, err_obj, "name"), "NotSupportedError");
        assert_eq!(int_prop(&fx.heap, err_obj, "code"), Some(0));
    }

    #[test]
    fn ready_state_done_after_fire_and_request_unrooted() {
        let mut fx = setup();
        let Value::Object(req) = open(&mut fx, "db") else {
            panic!("open did not return an object");
        };
        let cb = callable(&mut fx, noop);
        let _ = n_onerror_set(&mut fx.heap, Value::Object(req), &[cb]);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert_eq!(str_prop(&fx.heap, req, "readyState"), "done");
        // The holder no longer roots the fired request:
        let holder = holder_of(&fx.heap, fx.ctx).unwrap();
        let open_arr = match fx
            .heap
            .get_property(holder, Wtf8::from_str(OPEN_KEY))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            _ => panic!("holder open array missing"),
        };
        assert_eq!(
            fx.heap.dense_len(open_arr),
            0,
            "fired request leaves the holder"
        );
    }

    #[test]
    fn remove_context_cancels_pending_timers() {
        let mut fx = setup();
        let _ = open(&mut fx, "db");
        remove_idb_context(fx.ctx);
        assert!(
            !fx.event_loop.has_pending_work(),
            "removing the context cancels the pending timer"
        );
    }

    #[test]
    fn foreign_callback_ids_are_not_consumed() {
        let mut fx = setup();
        let task = Task::FireTimer {
            timer_id: 5,
            callback: 123,
        };
        assert!(
            !try_run_idb_task(&mut fx.heap, fx.ctx, &task),
            "low callback ids belong to the timers module"
        );
    }

    #[test]
    fn open_validates_name() {
        let mut fx = setup();
        let empty = fx.heap.alloc_str("").unwrap();
        let factory = idb(&mut fx);
        let err = n_idb_factory_open(&mut fx.heap, factory, &[Value::Str(empty)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "open('') throws");
    }

    #[test]
    fn open_validates_version() {
        let mut fx = setup();
        let name = fx.heap.alloc_str("db").unwrap();
        let factory = idb(&mut fx);
        let err = n_idb_factory_open(
            &mut fx.heap,
            factory,
            &[Value::Str(name), Value::Float(f64::NAN)],
        )
        .unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "open('db', NaN) throws"
        );
    }

    #[test]
    fn cmp_orders_numbers_strings_and_arrays() {
        let mut fx = setup();
        assert_eq!(cmp_call(&mut fx, Value::Int(1), Value::Int(2)), -1);
        assert_eq!(cmp_call(&mut fx, Value::Int(2), Value::Int(1)), 1);
        assert_eq!(cmp_call(&mut fx, Value::Int(1), Value::Int(1)), 0);
        let a = fx.heap.alloc_str("a").unwrap();
        let b = fx.heap.alloc_str("b").unwrap();
        assert_eq!(cmp_call(&mut fx, Value::Str(a), Value::Str(b)), -1);
        assert_eq!(cmp_call(&mut fx, Value::Str(b), Value::Str(a)), 1);
        // number < string even when "1" sorts before "2" as strings:
        assert_eq!(cmp_call(&mut fx, Value::Int(2), Value::Str(a)), -1);
    }

    #[test]
    fn cmp_rejects_invalid_keys() {
        let mut fx = setup();
        let factory = idb(&mut fx);
        let err = n_idb_factory_cmp(&mut fx.heap, factory, &[Value::Bool(true), Value::Int(1)])
            .unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "bool is not a key"
        );
        // Missing argument is undefined -> invalid:
        let factory = idb(&mut fx);
        let err = n_idb_factory_cmp(&mut fx.heap, factory, &[Value::Int(1)]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "undefined is not a key"
        );
    }

    #[test]
    fn cmp_orders_arrays_lexicographically() {
        let mut fx = setup();
        let arr = |fx: &mut Fx, items: &[i32]| {
            let obj = fx.heap.new_dense_array().unwrap();
            for i in items {
                fx.heap.dense_push(obj, Value::Int(*i)).unwrap();
            }
            // Dense arrays carry ObjectKind::Array:
            fx.heap.set_object_kind(obj, ObjectKind::Array);
            Value::Object(obj)
        };
        let a = arr(&mut fx, &[1, 2]);
        let b = arr(&mut fx, &[1, 3]);
        assert_eq!(cmp_call(&mut fx, a, b), -1);
        assert_eq!(cmp_call(&mut fx, b, a), 1);
        let short = arr(&mut fx, &[1]);
        assert_eq!(cmp_call(&mut fx, short, a), -1, "shorter arrays sort first");
    }

    #[test]
    fn cmp_rejects_holey_arrays() {
        let mut fx = setup();
        // Push two elements then delete index 1: the dense store
        // reports the hole as `None` ("holes read as absent"), which
        // is what `is_array_key` rejects.
        let obj = fx.heap.new_dense_array().unwrap();
        fx.heap.set_object_kind(obj, ObjectKind::Array);
        fx.heap.dense_push(obj, Value::Int(1)).unwrap();
        fx.heap.dense_push(obj, Value::Int(2)).unwrap();
        assert!(
            fx.heap
                .delete_property_key(obj, PropKey::Str(Wtf8::from_str("1"))),
            "delete punches the dense slot"
        );
        let factory = idb(&mut fx);
        let err = n_idb_factory_cmp(&mut fx.heap, factory, &[Value::Object(obj), Value::Int(1)])
            .unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "hole at index 1 makes the array an invalid key"
        );
    }

    #[test]
    fn cmp_rejects_deeply_nested_arrays() {
        let mut fx = setup();
        // 70 levels of nesting exceeds MAX_CMP_ARRAY_DEPTH (64).
        let outer = fx.heap.new_dense_array().unwrap();
        fx.heap.set_object_kind(outer, ObjectKind::Array);
        let mut current = outer;
        for _ in 0..70 {
            let inner = fx.heap.new_dense_array().unwrap();
            fx.heap.set_object_kind(inner, ObjectKind::Array);
            fx.heap
                .define_property_str(inner, "0", Property::data(Value::Object(current)))
                .unwrap();
            current = inner;
        }
        let factory = idb(&mut fx);
        let err = n_idb_factory_cmp(
            &mut fx.heap,
            factory,
            &[Value::Object(current), Value::Int(1)],
        )
        .unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "deep nesting is rejected, not recursed into"
        );
    }

    #[test]
    fn cmp_accepts_ordering_between_types() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("a").unwrap();
        // number < string < array:
        assert_eq!(cmp_call(&mut fx, Value::Int(1), Value::Str(s)), -1);
        let arr = fx.heap.new_dense_array().unwrap();
        fx.heap.set_object_kind(arr, ObjectKind::Array);
        assert_eq!(cmp_call(&mut fx, Value::Str(s), Value::Object(arr)), -1);
    }

    #[test]
    fn over_cap_requests_do_not_fire() {
        let mut fx = setup();
        // Fill the pending table past the cap; the over-cap request is
        // returned but not rooted and not armed.
        let factory = idb(&mut fx);
        for i in 0..MAX_PENDING_IDB_REQUESTS {
            let name = format!("db{i}");
            let s = fx.heap.alloc_str(&name).unwrap();
            n_idb_factory_open(&mut fx.heap, factory, &[Value::Str(s)]).unwrap();
        }
        let over = open(&mut fx, "extra");
        assert!(
            matches!(over, Value::Object(_)),
            "over-cap still returns a request"
        );
        // Only the under-cap requests were rooted: the holder array
        // holds exactly MAX_PENDING_IDB_REQUESTS entries (the over-cap
        // request returned to page code was never added). Checked BEFORE
        // running the loop, since each fire unroots its request.
        let holder = holder_of(&fx.heap, fx.ctx).unwrap();
        let open_arr = fx
            .heap
            .get_property(holder, Wtf8::from_str(OPEN_KEY))
            .map(|p| p.value)
            .and_then(|v| match v {
                Value::Object(o) => Some(o),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            fx.heap.dense_len(open_arr),
            MAX_PENDING_IDB_REQUESTS as u64,
            "only the over-cap request lacks a holder record"
        );
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        // The capped ones never got timers, so nothing fires:
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 0);
    }
}
