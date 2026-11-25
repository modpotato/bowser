//! `AbortController` / `AbortSignal` (WHATWG DOM §9 "Aborting ongoing
//! activities").
//!
//! # Island pattern
//!
//! Same shape as [`bindings_idle`](crate::bindings_idle): the constructors
//! and their prototypes live on the page's global object (so the collector
//! keeps them alive through the ordinary object graph), and the
//! per-context bookkeeping lives in a thread-local host table keyed by
//! [`ContextId`]. Unlike idle callbacks, an abort is normally
//! synchronous: `controller.abort()` fires the signal's listeners
//! immediately, with page JS already on the stack. Only
//! `AbortSignal.timeout(ms)` rides the event loop, as a one-shot timer on
//! the same timer heap `setTimeout` uses, under this module's own
//! callback-id base.
//!
//! # Storage and GC
//!
//! A signal's JS-visible state — `aborted`, `reason`, the listener
//! functions — lives in hidden properties on the signal object itself
//! (the `MediaQueryList` arrangement in
//! [`bindings_media`](crate::bindings_media)): the listener list is a
//! hidden dense array that `addEventListener` appends to and
//! `removeEventListener` rebuilds without the entry. `aborted` and
//! `reason` are pre-defined at construction (`false` / `undefined`), so
//! the abort-time writes overwrite existing properties instead of adding
//! them — a shape transition between flipping the flag and storing the
//! reason would otherwise be a second allocation with the reason
//! reachable only from a Rust local.
//!
//! Rust-side tables name `Gc` handles for exactly one window: a pending
//! `AbortSignal.timeout` signal is pushed onto the global's hidden holder
//! array **before** its handle is recorded in the host's pending table,
//! and the holder entry is dropped once the timeout has fired. A page
//! that mints timeouts in a loop therefore does not grow the rooted set
//! without bound — the divergence `bindings_media` accepts for its lists
//! would not fit here, where fetch-wrapper libraries mint signals by the
//! thousand. Controller-created signals are never rooted by this module:
//! they are reachable from the controller (and from `this` while
//! `abort()` runs), and no long-lived Rust-side table names them.
//!
//! # Callback-id space
//!
//! Ids start at [`FIRST_ABORT_CALLBACK_ID`] (`0x5000_0000`), between
//! `bindings_idle`'s `0x4000_0000` and `bindings_idb`'s `0x6000_0000`;
//! see that module's docs for why every module needs its own base.
//!
//! # Listener errors
//!
//! `abort()` runs with page JS on the stack, so a throwing listener is
//! report-and-continue, the same discipline as every dispatch path in
//! this crate: the remaining listeners still run, and the error is
//! reported to the page console through the event loop's
//! [`console_log`](crate::event_loop::EventLoop::console_log) (the same
//! sink `console.error` writes to) instead of being swallowed silently.
//!
//! # Divergences
//!
//! * `onabort` shares the `"abort"` listener list (the `MediaQueryList`
//!   `onchange` arrangement) rather than a separate spec handler slot:
//!   assignment replaces the whole list, and a non-callable assignment
//!   clears it (WebIDL `TreatNonCallableAsNull`, the `bindings_media`
//!   idiom).
//! * `addEventListener` stores only `"abort"` listeners: the type
//!   argument is accepted and any other type is dropped — a signal has
//!   no other event, and this module keeps no generic listener storage.
//! * The `"abort"` event is a minimal `{type, target, currentTarget,
//!   reason, isTrusted, trusted, preventDefault}` object — both the
//!   `trusted` spelling this module family uses and the engine event
//!   machinery's `isTrusted`. There is no `Event` prototype chain
//!   behind it (the same posture as the other synthesized events).
//! * The default `abort()` reason is the plain object
//!   `{name: "AbortError", message: "signal is aborted without reason"}`
//!   (no `DOMException` in this engine; the `bindings_idb` error-object
//!   idiom). A timeout aborts with
//!   `{name: "TimeoutError", message: "signal timed out"}`, per the
//!   spec's timeout semantics.
//! * The `timeout` delay is a number only: strings and objects are
//!   `TypeError` (the `bindings_timers` `to_delay_ms` precedent; WebIDL
//!   would `ToNumber` them). A negative finite delay clamps to 0. `NaN`
//!   and ±Infinity throw — clamping an infinite wait to "abort
//!   immediately" would surprise more pages than it helps.
//! * `new AbortSignal()` is rejected: the constructor native throws the
//!   spec's "Illegal constructor" `TypeError` (the VM still sees the
//!   object as a constructor so the call reaches the native instead of
//!   a generic "not a constructor" error).
//! * `AbortSignal.timeout` resolves its context from its receiver (the
//!   `AbortSignal` constructor object, stamped at install — the
//!   `DOMParser` constructor arrangement). A detached
//!   `const t = AbortSignal.timeout; t(1)` still works when `this` is
//!   the realm global (which carries the same hidden id) and throws for
//!   any other receiver: a native has no ambient realm to consult.
//! * Pending timeouts are not capped: the set grows only while the loop
//!   is not draining (a page that never pumps never fires, the same
//!   contract as `setTimeout`), and each fired timeout releases its
//!   holder entry.
//!
//! # Wiring
//!
//! This module installs nothing by itself. The orchestrator adds:
//! `install_abort(heap, global, ctx, event_loop, invoker)` in
//! `install_web_apis_inner` (the `install_idle` slot, same arguments);
//! `remove_abort_context(ctx)` in `remove_context`; and
//! `try_run_abort_task` in `BindingRunner::try_run_task`, offered after
//! `try_run_idb_task` and before the `gc_roots.timer_callbacks` lookup.

// wiring: the three call sites above; the `#[allow(dead_code)]` on
// `install_abort` / `remove_abort_context` / `try_run_abort_task` comes
// off with them.

use std::cell::RefCell;
use std::rc::Rc;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, InvokeError, JsInvoker, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::event_loop::{ConsoleLevel, EventLoop, Task, TimerId, TimerIdMap};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// First callback id handed out by `AbortSignal.timeout`'s scheduling.
///
/// Sits between `bindings_idle`'s `0x4000_0000` and `bindings_idb`'s
/// `0x6000_0000`; see the module docs' "Callback-id space" section.
pub const FIRST_ABORT_CALLBACK_ID: u32 = 0x5000_0000;

/// Hidden global property holding the dense array that roots pending
/// `AbortSignal.timeout` signals (see the module docs' storage section).
const ABORT_HOLDER_KEY: &str = "\u{0}bowser:abort-signals";

/// Hidden property on a controller naming its signal object.
/// Hidden property on a controller naming its signal object. The
/// signal is exposed to page script through an accessor, which data
/// reads (`get_property`) cannot see; the fetch-init tests (and any
/// future internal caller) recover the real signal through this slot.
pub(crate) const CTRL_SIGNAL_KEY: &str = "\u{0}bowser:abort-signal";

/// Hidden property on a signal holding the `aborted` flag (`bool`).
/// `pub(crate)`: the fetch binding reads the flag when resolving
/// `init.signal` (an already-aborted signal rejects the promise
/// synchronously, before any pool submission).
pub(crate) const SIG_ABORTED_KEY: &str = "\u{0}bowser:abort-aborted";

/// Hidden property on a signal holding the abort `reason` (any `Value`).
/// `pub(crate)`: the fetch binding passes the stored reason to the
/// rejecting promise (both the synchronous and the watch paths).
pub(crate) const SIG_REASON_KEY: &str = "\u{0}bowser:abort-reason";

/// Hidden property on a signal holding its `"abort"` listener functions
/// as a dense array. Shared by `addEventListener`, `removeEventListener`,
/// and the `onabort` accessor (one registration list, the
/// `MediaQueryList` arrangement).
/// `pub(crate)`: the fetch binding reads it to interact with the page's
/// listener list without pushing its own machinery into it.
pub(crate) const SIG_LISTENERS_KEY: &str = "\u{0}bowser:abort-listeners";

/// Hidden property on a signal holding the **engine-private** fetch
/// watches (natives that settle in-flight fetch promises when the
/// signal aborts). Kept in its own array — NOT [`SIG_LISTENERS_KEY`] —
/// so `onabort` and `removeEventListener`, which rebuild the page's
/// listener array wholesale, cannot disarm a fetched signal's abort
/// (the abort algorithm is per-fetch engine machinery, not a DOM
/// listener: `onabort = f` replaces the page's list, and a fetch watch
/// must survive that). `pub(crate)`: the fetch binding arms this list
/// and the abort module fires it — before the page's own listeners, so
/// fetches settle before user code observes the abort.
pub(crate) const FETCH_WATCH_KEY: &str = "\u{0}bowser:fetch-watch";

/// Hidden property on the `AbortController` constructor naming the
/// signal prototype its instances mint (a plain call has no
/// `new.target`, so the constructor falls back to the host's copy).
const SIG_PROTO_KEY: &str = "\u{0}bowser:abort-sig-proto";

/// One pending `AbortSignal.timeout` abort.
struct PendingTimeout {
    /// The one-shot timer carrying this abort on the event loop, kept so
    /// [`remove_abort_context`] can clear it.
    timer_id: TimerId,
    /// The signal being aborted. Safe to name here because the signal is
    /// pushed onto the global's holder array *before* this entry exists
    /// and stays there until the abort has fired (see the module docs).
    signal: Gc<Object>,
}

/// Per-page abort state, keyed by [`ContextId`].
struct AbortHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// Cached global handle, for resolving the holder at fire time.
    /// Sound because the engine roots the page global for the page's
    /// lifetime (the `bindings_idle` arrangement).
    global: Gc<Object>,
    /// The realm's `AbortSignal.prototype`, for the plain-call
    /// controller path (the VM construct path reads it off
    /// `new.target` instead).
    sig_proto: Gc<Object>,
    /// The realm's `AbortController.prototype`. The VM hands native
    /// constructors `this = undefined` (no pre-created instance), so
    /// the constructor's build-fresh arm links this — or
    /// `new.target.prototype` when script subclasses the controller.
    ctrl_proto: Gc<Object>,
    next_callback: u32,
    /// Pending timeout callback id -> its timer and signal.
    /// SipHash-free: ids are dense `u32`s, see [`TimerIdMap`].
    pending: TimerIdMap<PendingTimeout>,
}

impl AbortHost {
    /// Next dense id in this module's space; wraps back to the base at
    /// the `u32` ceiling, never down into another module's range.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_ABORT_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    // SipHash-free host table: context ids are dense `u32`s, see [`TimerIdMap`].
    static HOSTS: RefCell<TimerIdMap<AbortHost>> = RefCell::new(TimerIdMap::default());
}

// ---------------------------------------------------------------------------
// Installation / teardown / task runner
// ---------------------------------------------------------------------------

/// Install `AbortController` and `AbortSignal` on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx` is
/// the [`ContextId`] the installation registers under, `event_loop` is the
/// page's [`EventLoop`] (`AbortSignal.timeout` rides its timer heap), and
/// `invoker` invokes the signal's listener functions when an abort fires.
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// but does NOT cancel the previous install's pending timers (that is
/// [`remove_abort_context`]'s job): install once per freshly-minted
/// [`ContextId`].
// Production install of these globals is wired by the orchestrator (see
// the wiring note at the top of this file); reachable from the tests via
// this same entry point until then.
#[allow(dead_code)]
pub fn install_abort(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // Holder array rooting pending timeout signals, reachable from the
    // global so the collector keeps them alive (see the module docs).
    let holder = heap.new_dense_array()?;
    heap.define_property_str(
        global,
        ABORT_HOLDER_KEY,
        Property::data(Value::Object(holder)),
    )?;

    // -- AbortSignal -----------------------------------------------------
    // The signal prototype: getters and natives shared by every signal
    // this context mints. Chained to `Object.prototype` like a real
    // interface prototype, and remembered by the host so even a
    // plain-call `AbortController()` gets a properly linked signal.
    let sig_proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(sig_proto), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(sig_proto, Value::Object(op));
        }
        def_native(heap, sig_proto, "throwIfAborted", n_throw_if_aborted)?;
        def_native(heap, sig_proto, "addEventListener", n_add_listener)?;
        def_native(heap, sig_proto, "removeEventListener", n_remove_listener)?;
        // `aborted`/`reason` are read-only per WebIDL (the hidden slots
        // are engine-written); the no-op setter keeps sloppy assignments
        // silent instead of throwing.
        def_accessor(heap, sig_proto, "aborted", n_aborted_get, n_readonly_set)?;
        def_accessor(heap, sig_proto, "reason", n_reason_get, n_readonly_set)?;
        def_accessor(heap, sig_proto, "onabort", n_onabort_get, n_onabort_set)?;
        Ok::<(), ApiError>(())
    })?;

    // `AbortSignal` is a constructor object (its static `timeout` hangs
    // off it), but constructing one from script is illegal: the ctor
    // native throws. It still has to be *marked* as a constructor so a
    // `new AbortSignal()` reaches the native instead of being rejected
    // by the VM's constructor check.
    let sig_ctor =
        heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_abort_signal_ctor)))?;
    with_temp_root(heap, Value::Object(sig_ctor), |heap| {
        heap.mark_native_constructor(n_abort_signal_ctor);
        heap.define_property_str(
            sig_ctor,
            "prototype",
            Property::data(Value::Object(sig_proto)),
        )?;
        def_native(heap, sig_ctor, "timeout", n_timeout)?;
        // `AbortSignal.abort.length === 0` and its function name is
        // `abort`; `def_native` leaves both empty, so install a named
        // native function instead (the same shape fix as getRootNode).
        let abort_fn = crate::builtin_string_number::new_native_function(
            heap,
            "abort",
            n_abort_signal_abort,
            0,
        )
        .map_err(|_| crate::bindings::ApiError::OutOfMemory)?;
        with_temp_root(heap, Value::Object(abort_fn), |heap| {
            heap.define_property_str(sig_ctor, "abort", Property::data(Value::Object(abort_fn)))?;
            Ok::<(), ApiError>(())
        })?;
        def_native(heap, sig_ctor, "any", n_any)?;
        // `AbortSignal.any.length === 1` (Web IDL arity). The native
        // function object is reached through the property just installed.
        if let Some(Value::Object(any_fn)) = heap
            .get_property(sig_ctor, Wtf8::from_str("any"))
            .map(|p| p.value)
        {
            heap.define_property_str(any_fn, "length", Property::data(Value::Int(1)))?;
        }
        // The realm id `AbortSignal.timeout`'s receiver resolves (the
        // `DOMParser` ctor arrangement: a static has no other way to
        // name its realm).
        def(heap, sig_ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
        Ok::<(), ApiError>(())
    })?;

    // -- AbortController -------------------------------------------------
    let ctrl_proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let ctrl_ctor =
        heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_abort_controller)))?;
    // Both objects reference each other (`constructor` back-link vs the
    // ctor's `prototype`), so root both across the build.
    with_temp_root(heap, Value::Object(ctrl_ctor), |heap| {
        with_temp_root(heap, Value::Object(ctrl_proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(ctrl_proto, Value::Object(op));
            }
            def_accessor(
                heap,
                ctrl_proto,
                "signal",
                n_ctrl_signal_get,
                n_readonly_set,
            )?;
            def_native(heap, ctrl_proto, "abort", n_ctrl_abort)?;
            def(heap, ctrl_proto, "constructor", Value::Object(ctrl_ctor))?;
            Ok::<(), ApiError>(())
        })?;
        heap.mark_native_constructor(n_abort_controller);
        heap.define_property_str(
            ctrl_ctor,
            "prototype",
            Property::data(Value::Object(ctrl_proto)),
        )?;
        // The signal prototype its instances get: `new.target` is
        // invisible to a plain call, so the host keeps the realm's copy
        // and the constructor falls back to it.
        def(heap, ctrl_ctor, SIG_PROTO_KEY, Value::Object(sig_proto))?;
        def(heap, ctrl_ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
        Ok::<(), ApiError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            AbortHost {
                event_loop,
                invoker,
                global,
                sig_proto,
                ctrl_proto,
                next_callback: FIRST_ABORT_CALLBACK_ID,
                pending: TimerIdMap::default(),
            },
        );
    });

    def(heap, global, "AbortSignal", Value::Object(sig_ctor))?;
    def(heap, global, "AbortController", Value::Object(ctrl_ctor))?;
    Ok(())
}

/// Tear down a context's abort state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes.
///
/// Pending timeouts are cleared from the shared [`EventLoop`] and the
/// host state is forgotten. The holder array and everything on it die
/// with the page's global. Safe to call for an unknown id, and
/// idempotent.
// Reached from `bindings::remove_context` once wired (production page
// teardown included); safe for contexts that never installed abort.
#[allow(dead_code)]
pub fn remove_abort_context(ctx: ContextId) {
    let host = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = host {
        for entry in host.pending.values() {
            host.event_loop.clear_timeout(entry.timer_id);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module's
/// pending timeout set. Returns `false` for foreign ids, so the embedder's
/// runner can chain it after
/// [`try_run_idle_task`](crate::bindings_idle::try_run_idle_task) and
/// [`try_run_idb_task`](crate::bindings_idb::try_run_idb_task).
///
/// The timeout aborts its signal with the `TimeoutError` default reason.
/// The pending entry is consumed first, so every path from there reports
/// `true` (ours, handled) even when the signal has been sabotaged —
/// reporting `false` after consuming would hand this id to another
/// module's table.
// Reached from `BindingRunner::try_run_task` once wired, alongside
// `bindings_idle::try_run_idle_task`.
#[allow(dead_code)]
pub fn try_run_abort_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Copy what the fire needs out of the host, consuming the pending
    // entry, and drop the host borrow before invoking: a listener may
    // (and often does) call `AbortSignal.timeout` again, which re-enters
    // the host table.
    let found = host(ctx.0, |h| {
        (
            h.global,
            h.invoker.clone(),
            h.event_loop.clone(),
            h.pending.remove(&callback),
        )
    })
    .ok();
    let Some((global, invoker, event_loop, Some(entry))) = found else {
        return false;
    };
    // Abort while the signal is still holder-rooted (it is unrooted
    // below); the fire allocates, and an unrooted `Gc` handle must never
    // survive one. Errors are dropped, not propagated: the task is ours
    // either way.
    let _ = do_abort(
        heap,
        &event_loop,
        &invoker,
        entry.signal,
        None,
        AbortedBy::Timeout,
    );
    // The signal has fired: release its holder slot so a page minting
    // timeouts in a loop does not grow the rooted set (see the module
    // docs' storage section).
    remove_holder_entry(heap, global, entry.signal);
    true
}

// ---------------------------------------------------------------------------
// Hidden-slot helpers
// ---------------------------------------------------------------------------

/// Define a data property (shorthand shared by install and the natives).
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// Run `f` against the calling context's [`AbortHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut AbortHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("abort context is gone"))
    })
}

/// The hidden holder array on the global that roots pending timeout
/// signals, or `None` when the page deleted the hidden slot (the signal
/// then fires with no plumbed listener — the same "destroyed its own
/// callback surface" posture as `bindings_idle`).
fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str(ABORT_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// Drop `signal` from the global's holder array: rebuild without the
/// entry (never leaving a hole), then redefine the hidden global slot.
/// Best-effort by design — a failed rebuild only keeps one extra object
/// rooted, never loses one.
fn remove_holder_entry(heap: &mut Heap, global: Gc<Object>, signal: Gc<Object>) {
    let Some(holder) = holder_of(heap, global) else {
        return;
    };
    let len = heap.dense_len(holder);
    let mut removed = false;
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    for i in 0..len {
        let Some(v) = heap.dense_get(holder, i) else {
            continue;
        };
        if !removed && v == Value::Object(signal) {
            removed = true;
            continue;
        }
        kept.push(v);
    }
    if !removed {
        return;
    }
    let Ok(fresh) = heap.new_dense_array() else {
        return;
    };
    for v in kept {
        if heap.dense_push(fresh, v).is_err() {
            return;
        }
    }
    let _ = def(heap, global, ABORT_HOLDER_KEY, Value::Object(fresh));
}

/// The hidden listener array on a signal, if the receiver still carries
/// one.
fn listeners_of(heap: &Heap, signal: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(signal, Wtf8::from_str(SIG_LISTENERS_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// Copy a signal's listener functions out of its hidden dense array.
/// Copied before invoking, so a listener that adds or removes listeners
/// mid-abort cannot shift the iteration (the DOM's snapshot rule, same
/// as `bindings_media`'s dispatch).
fn listener_snapshot(heap: &Heap, signal: Gc<Object>) -> Vec<Value> {
    let Some(arr) = listeners_of(heap, signal) else {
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

/// The hidden fetch-watch array on a signal, if it carries one: the
/// engine-private natives `fetch()` arms when a request rides this
/// signal (see `bindings.rs`'s `arm_fetch_abort_watch`). Kept separate
/// from the page-visible listener list so the `onabort` setter and
/// `removeEventListener` — which rebuild that list wholesale — cannot
/// disarm an in-flight fetch, and so watches run before page listeners.
fn fetch_watches_of(heap: &Heap, signal: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(signal, Wtf8::from_str(FETCH_WATCH_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// Read a hidden `bool` property, or `None` when absent or not a boolean.
fn read_bool(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<bool> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Bool(b)) => Some(b),
        _ => None,
    }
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

/// The [`ContextId`] behind a receiver's hidden `ctx` property: the
/// controller and constructor objects carry it from construction (the
/// `bindings_dom_parse` `ctx_of` arrangement — plain objects, no
/// `WebApis` registry, so the id is read straight off the receiver).
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what}: invalid receiver")));
    };
    match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => Ok(id as u32),
        _ => Err(err_type(format!("{what}: invalid receiver"))),
    }
}

/// The constructor path's context: `new.target`'s stamped id when the VM
/// is constructing (the fresh instance has no id yet), else the
/// receiver's (a plain call hands the global, which carries one).
fn ctor_ctx(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(id) = p.value
        && id >= 0
    {
        return Ok(id as u32);
    }
    ctx_of(heap, this, what)
}

// ---------------------------------------------------------------------------
// Aborting
// ---------------------------------------------------------------------------

/// Why an abort is happening; only the default reason shape depends on
/// it (an explicit reason argument always wins).
#[derive(Clone, Copy)]
enum AbortedBy {
    /// `controller.abort(reason?)` — default reason is the
    /// `AbortError`-shaped object.
    Controller,
    /// `AbortSignal.timeout` fired — default reason is the
    /// `TimeoutError`-shaped object, per the spec's timeout semantics.
    Timeout,
}

/// Fire a signal's `"abort"` listeners (`onabort` is stored in the same
/// list). The event object is the single argument; `this` is the signal.
///
/// Report-and-continue on a throwing listener (the dispatch discipline
/// the whole crate follows): the remaining listeners still run, and the
/// error is reported to the page console through the event loop so a
/// broken listener surfaces without killing the abort.
fn fire_listeners(
    heap: &mut Heap,
    event_loop: &EventLoop,
    invoker: &Rc<RefCell<dyn JsInvoker>>,
    signal: Gc<Object>,
    on_fetch_watch: &dyn Fn(&mut Heap, Value),
) {
    // Engine-private fetch watches run FIRST, with `this` = the signal
    // and no event object (they are not DOM listeners). They live in
    // their own hidden array so `onabort`-setter / `removeEventListener`
    // wholesale-replacement of the page list cannot disarm a fetched
    // signal's abort, and so already-settled fetch promises settle
    // before user listeners observe anything.
    if let Some(watches) = fetch_watches_of(heap, signal) {
        // Snapshot the watch count before dispatching: a watch may
        // settle (and thus prune) entries, and re-entrant aborts during
        // dispatch must not mutate the list being iterated.
        let n = heap.dense_len(watches);
        for i in 0..n {
            if let Some(watch) = heap.dense_get(watches, i) {
                on_fetch_watch(heap, watch);
            }
        }
    }
    let listeners = listener_snapshot(heap, signal);
    for func in listeners {
        // A fresh event per listener: the build can fail (allocation
        // failure drops this one dispatch, not the whole abort), and
        // the handle stays unrooted only across non-allocating reads
        // between here and the invoke (the `make_change_event`
        // arrangement in `bindings_media`).
        let Ok(event) = make_abort_event(heap, signal) else {
            return;
        };
        let event = Value::Object(event);
        if let Err(InvokeError(msg)) = invoker.borrow().call(
            heap,
            func,
            Value::Object(signal),
            std::slice::from_ref(&event),
        ) {
            event_loop.console_log(ConsoleLevel::Error, &[&msg]);
        }
    }
}

/// Abort `signal`: set the flag, store the reason, fire the listeners.
///
/// Returns `true` when the abort actually happened and `false` when the
/// signal was already aborted (idempotent: later calls are no-ops, so
/// listeners run exactly once per signal).
///
/// Ordering per the spec: `aborted` is flipped first (a listener that
/// re-enters `abort()` on the same signal sees the flag and no-ops),
/// then the reason is stored, then the listeners run — a listener that
/// reads `reason` inside its own callback sees the new value.
fn do_abort(
    heap: &mut Heap,
    event_loop: &EventLoop,
    invoker: &Rc<RefCell<dyn JsInvoker>>,
    signal: Gc<Object>,
    reason_arg: Option<Value>,
    why: AbortedBy,
) -> Result<bool, NativeError> {
    // Idempotency check first: a second abort must not re-run listeners
    // nor rebuild the reason. The flag is absent only on a foreign or
    // sabotaged receiver, which is treated as "not yet aborted" so a
    // forged object still gets exactly one abort (the same posture as
    // the other bindings' invalid-receiver handling).
    if read_bool(heap, signal, SIG_ABORTED_KEY) == Some(true) {
        return Ok(false);
    }
    // The flag write is a plain overwrite of the construction-time
    // `false`, so it performs no shape transition and cannot collect.
    heap.define_property_str(signal, SIG_ABORTED_KEY, Property::data(Value::Bool(true)))
        .map_err(|_| NativeError::OutOfMemory)?;

    // The reason: an explicit non-`undefined` argument as-is
    // (page-reachable, rooted by the caller's frame), else the default
    // object for this abort kind — built *and* stored under one temp
    // root, because the store itself is a shape transition and can
    // collect (the `n_match_media` hazard).
    match reason_arg {
        Some(v) if !v.is_undefined() => {
            heap.define_property_str(signal, SIG_REASON_KEY, Property::data(v))
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        _ => {
            let (name, message) = match why {
                AbortedBy::Controller => ("AbortError", "signal is aborted without reason"),
                AbortedBy::Timeout => ("TimeoutError", "signal timed out"),
            };
            // This engine has no `DOMException`; the
            // `{name, message}` plain object is the established stand-in
            // (the `bindings_idb` error-object idiom).
            let obj = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .map_err(|_| NativeError::OutOfMemory)?;
            with_temp_root(heap, Value::Object(obj), |heap| {
                let name_str = heap
                    .alloc_str(name)
                    .map(Value::Str)
                    .map_err(|_| NativeError::OutOfMemory)?;
                def(heap, obj, "name", name_str)?;
                let msg_str = heap
                    .alloc_str(message)
                    .map(Value::Str)
                    .map_err(|_| NativeError::OutOfMemory)?;
                def(heap, obj, "message", msg_str)?;
                heap.define_property_str(
                    signal,
                    SIG_REASON_KEY,
                    Property::data(Value::Object(obj)),
                )
                .map_err(|_| NativeError::OutOfMemory)?;
                Ok::<(), NativeError>(())
            })?;
        }
    }

    // Dispatch each fetch watch with `this` = the signal and no event
    // object: the watch native reads the signal's `FETCH_JOBS_KEY` job
    // list and settles/removes every pending fetch promise this signal
    // guards (the `bindings.rs` contract `n_fetch_abort_watch` documents).
    fire_listeners(heap, event_loop, invoker, signal, &|heap, watch| {
        if let Err(InvokeError(msg)) =
            invoker
                .borrow()
                .call(heap, watch, Value::Object(signal), &[])
        {
            event_loop.console_log(ConsoleLevel::Error, &[&msg]);
        }
    });
    Ok(true)
}

/// Build the `"abort"` event handed to a listener: minimal by design (see
/// the module docs' divergences). `reason` is read off the signal so a
/// listener sees exactly what the `reason` getter reports.
fn make_abort_event(heap: &mut Heap, target: Gc<Object>) -> Result<Gc<Object>, AllocError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // Unreachable until it is handed to the invoker, so root it across
    // the `alloc_str` calls and `def_native` (same hazard as
    // `make_change_event` in `bindings_media`).
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str("abort")?;
        def(heap, event, "type", Value::Str(type_str))?;
        let reason = heap
            .get_property(target, Wtf8::from_str(SIG_REASON_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined);
        def(heap, event, "target", Value::Object(target))?;
        def(heap, event, "currentTarget", Value::Object(target))?;
        def(heap, event, "reason", reason)?;
        // Both spellings: the engine event machinery's `isTrusted` and
        // the `trusted` this module family also writes.
        def(heap, event, "isTrusted", Value::Bool(true))?;
        def(heap, event, "trusted", Value::Bool(true))?;
        def_native(heap, event, "preventDefault", n_noop)?;
        Ok::<(), AllocError>(())
    })?;
    Ok(event)
}

fn n_noop(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// `new AbortController()` (and the plain-call spelling this engine's
/// other constructors also permit, see `bindings_encoding`).
///
/// The instance carries only its context id and a signal, both written
/// here: the VM hands a fresh, property-less instance as `this` when
/// constructing.
fn n_abort_controller(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this, "AbortController")?;

    // Resolve the signal prototype: `new.target.prototype` when the VM
    // constructs, else the host's copy (a plain call's receiver keeps
    // whatever chain it came with, so the realm's prototype must be
    // reachable some other way — the host's is).
    let sig_proto = match crate::vm::active_new_target() {
        Some(Value::Object(ctor)) => heap
            .get_property(ctor, Wtf8::from_str(SIG_PROTO_KEY))
            .and_then(|p| match p.value {
                Value::Object(o) => Some(o),
                _ => None,
            }),
        _ => host(ctx, |h| Some(h.sig_proto)).ok().flatten(),
    };

    // The controller prototype resolves the same way as `sig_proto`.
    // The VM's native construct arm hands natives `this = undefined`
    // (no pre-created instance — `do_call`, vm.rs), so the build-fresh
    // arm below is the path a real page's `new AbortController()`
    // takes. Before this the fresh controller was proto-less: every
    // `ctrl.abort()` / `ctrl.signal` was a `TypeError: not a function`
    // on real pages (the module's own tests drive the native with a
    // pre-stamped receiver, so they never caught it). A subclassed
    // `new.target` (`class MyCtrl extends AbortController`) takes
    // priority over the realm's copy, mirroring `sig_proto`.
    let ctrl_proto = match crate::vm::active_new_target() {
        Some(Value::Object(ctor)) => heap
            .get_property(ctor, Wtf8::from_str("prototype"))
            .and_then(|p| match p.value {
                Value::Object(o) => Some(o),
                _ => None,
            }),
        _ => host(ctx, |h| Some(h.ctrl_proto)).ok().flatten(),
    };

    // Build the signal first, then the controller around it: the
    // controller names the signal, so the signal must exist before the
    // link is written, and it is unreachable from any root until then.
    let signal = make_signal(heap, sig_proto)?;
    with_temp_root(heap, Value::Object(signal), |heap| {
        let ctrl = match this {
            // The VM construct path hands a fresh, ctx-less instance:
            // stamp it in place (the id first: `abort()` reads it off
            // its receiver, and the instance is the only place it
            // lives).
            Value::Object(o) if !has_ctx_prop(heap, o) => {
                def(heap, o, CTX_KEY, Value::Int(ctx as i32))?;
                o
            }
            // Any other receiver (a plain call passing the ctx-carrying
            // global, a foreign object): build a fresh controller
            // instead of stamping the realm (the `DOMParser` ctor
            // decision — an id-carrying receiver is not this
            // controller's storage).
            _ => {
                let built = heap
                    .alloc_object(Object::new(ObjectKind::Ordinary))
                    .map_err(|_| NativeError::OutOfMemory)?;
                // The realm's (or subclass's) prototype, resolved above:
                // without it the fresh controller has no `abort` /
                // `signal` — they live on `AbortController.prototype`,
                // and the VM hands native ctors no pre-created instance.
                if let Some(p) = ctrl_proto {
                    heap.set_prototype(built, Value::Object(p));
                }
                def(heap, built, CTX_KEY, Value::Int(ctx as i32))?;
                built
            }
        };
        def(heap, ctrl, CTRL_SIGNAL_KEY, Value::Object(signal))?;
        Ok(Value::Object(ctrl))
    })
}

/// True when `obj` already carries the hidden context-id property (the
/// global does; a fresh VM instance does not).
fn has_ctx_prop(heap: &Heap, obj: Gc<Object>) -> bool {
    heap.get_property(obj, Wtf8::from_str(CTX_KEY)).is_some()
}

/// Build a fresh `AbortSignal` instance: hidden `aborted`/`reason` slots
/// pre-defined (`false`/`undefined`), empty listener array, proto-linked
/// to `proto` when one is known.
fn make_signal(heap: &mut Heap, proto: Option<Gc<Object>>) -> Result<Gc<Object>, NativeError> {
    let signal = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    // Unreachable until the caller links or returns it: root it across
    // the property writes (each can trigger a collection).
    with_temp_root(heap, Value::Object(signal), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(signal, Value::Object(p));
        }
        def(heap, signal, SIG_ABORTED_KEY, Value::Bool(false))?;
        def(heap, signal, SIG_REASON_KEY, Value::Undefined)?;
        let listeners = heap
            .new_dense_array()
            .map_err(|_| NativeError::OutOfMemory)?;
        def(heap, signal, SIG_LISTENERS_KEY, Value::Object(listeners))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(signal)
}

/// `new AbortSignal()` / `AbortSignal()`: illegal per the spec ("AbortSignal
/// interface object doesn't have a named property... use
/// AbortController"). Throwing here also catches the detached-call spelling
/// the ctor would otherwise silently accept.
fn n_abort_signal_ctor(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Err(err_type(
        "AbortSignal: Illegal constructor: use new AbortController().signal",
    ))
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

/// The `signal` getter: the controller's signal object.
fn n_ctrl_signal_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(
            "AbortController method called on incompatible receiver",
        ));
    };
    match heap
        .get_property(obj, Wtf8::from_str(CTRL_SIGNAL_KEY))
        .map(|p| p.value)
    {
        Some(v @ Value::Object(_)) => Ok(v),
        _ => Err(err_type(
            "AbortController method called on incompatible receiver",
        )),
    }
}

/// A read-only WebIDL attribute: the getter runs, the setter is a no-op
/// (sloppy assignments are silent, strict ones report their own error).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `AbortSignal.prototype.aborted` getter: the hidden flag. A foreign
/// receiver reports `false` (this engine has no unforgeable `AbortSignal`
/// brand the page cannot forge, so "not aborted" is the safe answer for
/// a plain object — an error here would break `signal instanceof` probes
/// written before the page understood the type).
fn n_aborted_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Bool(false));
    };
    Ok(Value::Bool(
        read_bool(heap, obj, SIG_ABORTED_KEY).unwrap_or(false),
    ))
}

/// `AbortSignal.prototype.reason` getter: `undefined` before the abort,
/// the stored reason value after (a primitive reason stays a primitive).
fn n_reason_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Undefined);
    };
    Ok(heap
        .get_property(obj, Wtf8::from_str(SIG_REASON_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined))
}

/// `onabort` getter: the registered `"abort"` listener, or `null` when
/// none is set (WebIDL event-handler attribute semantics; the
/// `bindings_media` `onchange` arrangement).
fn n_onabort_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Null);
    };
    Ok(listener_snapshot(heap, obj)
        .first()
        .copied()
        .unwrap_or(Value::Null))
}

/// `onabort` setter: replace the whole listener list with `value` when it
/// is callable, or clear it when it is not (`TreatNonCallableAsNull`).
fn n_onabort_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("onabort: invalid receiver"));
    };
    let value = args.first().copied().unwrap_or(Value::Null);
    let fresh = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    if is_callable(value) {
        heap.dense_push(fresh, value)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    def(heap, obj, SIG_LISTENERS_KEY, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// `abort()` and listener registration
// ---------------------------------------------------------------------------

/// `controller.abort(reason?)`: abort the controller's signal with JS
/// already on the stack (see [`do_abort`]).
fn n_ctrl_abort(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(
            "AbortController method called on incompatible receiver",
        ));
    };
    let Some(Value::Object(signal)) = heap
        .get_property(obj, Wtf8::from_str(CTRL_SIGNAL_KEY))
        .map(|p| p.value)
    else {
        return Err(err_type(
            "AbortController method called on incompatible receiver",
        ));
    };
    // The host pair is looked up per abort: an abort can be the very
    // first use of the context (install → page script → abort), and the
    // invoker/event-loop handles are not stored anywhere else reachable
    // from the controller.
    let ctx = ctx_of(heap, this, "AbortController.abort")?;
    let (event_loop, invoker) = host(ctx, |h| (h.event_loop.clone(), h.invoker.clone()))?;
    do_abort(
        heap,
        &event_loop,
        &invoker,
        signal,
        args.first().copied(),
        AbortedBy::Controller,
    )?;
    Ok(Value::Undefined)
}

/// `addEventListener(type, callback)` restricted to `"abort"`: any other
/// type is accepted and silently dropped (a signal has no other event;
/// see the module docs). A non-callable `callback` is a no-op, matching
/// WebIDL's dictionary coercion, and a duplicate registration is one
/// registration (DOM `addEventListener` semantics).
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("addEventListener called on invalid receiver"));
    };
    let Some(cb) = args.get(1).copied() else {
        return Err(err_type(
            "addEventListener: 1 argument required, but only 0 present",
        ));
    };
    if !is_callable(cb) {
        return Ok(Value::Undefined);
    }
    let Some(arr) = listeners_of(heap, obj) else {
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

/// `removeEventListener(type, callback)`: drop the matching registration.
/// The dense array is rebuilt without the entry rather than compacted in
/// place, so a listener handle is never left in a hole (a hole would read
/// as `undefined` and be skipped by dispatch, silently dropping a
/// registration — the `bindings_media` `removeEventListener` idiom).
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("removeEventListener called on invalid receiver"));
    };
    let Some(cb) = args.get(1).copied() else {
        return Err(err_type(
            "removeEventListener: 1 argument required, but only 0 present",
        ));
    };
    let Some(arr) = listeners_of(heap, obj) else {
        return Ok(Value::Undefined);
    };
    let len = heap.dense_len(arr);
    let mut removed = false;
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    for i in 0..len {
        let Some(v) = heap.dense_get(arr, i) else {
            continue;
        };
        if !removed && v == cb {
            removed = true;
            continue;
        }
        kept.push(v);
    }
    if !removed {
        return Ok(Value::Undefined);
    }
    let fresh = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    for v in kept {
        heap.dense_push(fresh, v)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    def(heap, obj, SIG_LISTENERS_KEY, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// `throwIfAborted` and `AbortSignal.timeout`
// ---------------------------------------------------------------------------

/// `signal.throwIfAborted()`: throw the stored reason when the signal is
/// aborted, else return `undefined`. The spec's `reason` is thrown as a
/// JS value, not wrapped — a stored `Error` instance re-throws as that
/// same instance (spec: "if signal's aborted flag is set, throw
/// signal's abort reason"-style semantics, i.e. the value itself).
fn n_throw_if_aborted(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Undefined);
    };
    if read_bool(heap, obj, SIG_ABORTED_KEY) != Some(true) {
        return Ok(Value::Undefined);
    }
    match heap.get_property(obj, Wtf8::from_str(SIG_REASON_KEY)) {
        Some(p) if !p.value.is_undefined() => Err(NativeError::JsThrown(p.value)),
        _ => Ok(Value::Undefined),
    }
}

/// The `timeout` delay as `u64` milliseconds. WebIDL `double`, but with
/// the number-only v1 rule (see the module docs): strings and objects
/// are `TypeError`, a negative finite value clamps to 0, and `NaN` /
/// ±Infinity throw — a `Promise`-style infinite wait clamped to "abort
/// immediately" would surprise more pages than it helps.
fn to_timeout_delay_ms(v: Value) -> Result<u64, NativeError> {
    let invalid = || err_type("AbortSignal.timeout: delay must be a number");
    match v {
        Value::Undefined | Value::Null => Ok(0),
        Value::Int(i) if i >= 0 => Ok(i as u64),
        Value::Int(_) => Ok(0),
        Value::Float(f) => {
            if f.is_nan() || f.is_infinite() {
                return Err(NativeError::TypeError(
                    "AbortSignal.timeout: delay must be a finite number".into(),
                ));
            }
            Ok(f.max(0.0) as u64)
        }
        Value::Bool(b) => Ok(u64::from(b)),
        _ => Err(invalid()),
    }
}

/// `AbortSignal.timeout(ms)` (static, `this` is the `AbortSignal`
/// constructor object): schedule an abort `ms` from now.
///
/// `AbortSignal.abort(reason?)` (static): mint a signal that is already
/// aborted, with the supplied reason or an `AbortError`-shaped default.
///
/// The fresh signal has no page listeners, so the only observers are the
/// engine's fetch watches (`do_abort` fires them before page listeners);
/// there is no observable event dispatch from a static abort.
fn n_abort_signal_abort(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "AbortSignal.abort")?;
    let (event_loop, invoker, sig_proto) = host(ctx, |h| {
        (h.event_loop.clone(), h.invoker.clone(), h.sig_proto)
    })?;
    let signal = make_signal(heap, Some(sig_proto))?;
    with_temp_root(heap, Value::Object(signal), |heap| {
        let reason = match args.first().copied() {
            Some(v) if !v.is_undefined() => Some(v),
            _ => {
                // Chrome's default is a DOMException with name/message/code.
                // This engine has no DOMException instance surface here; the
                // module's established stand-in is an ordinary object with
                // the same observable fields (see module docs).
                let obj = heap
                    .alloc_object(Object::new(ObjectKind::Ordinary))
                    .map_err(|_| NativeError::OutOfMemory)?;
                with_temp_root(heap, Value::Object(obj), |heap| {
                    let name = heap.alloc_str("AbortError")?;
                    def(heap, obj, "name", Value::Str(name))?;
                    let message = heap.alloc_str("signal is aborted without reason")?;
                    def(heap, obj, "message", Value::Str(message))?;
                    def(heap, obj, "code", Value::Int(20))?;
                    Ok::<(), NativeError>(())
                })?;
                Some(Value::Object(obj))
            }
        };
        do_abort(
            heap,
            &event_loop,
            &invoker,
            signal,
            reason,
            AbortedBy::Controller,
        )?;
        Ok(Value::Object(signal))
    })
}

/// The signal rides the page's timer heap under this module's own
/// callback-id base, and is rooted by the global's holder array until
/// the timeout has fired (see the module docs' storage section).
fn n_timeout(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "AbortSignal.timeout")?;
    let delay_ms = to_timeout_delay_ms(args.first().copied().unwrap_or(Value::Undefined))?;
    // Everything the registration needs is copied out of the host under
    // one borrow, which is released before any allocation: a listener
    // firing inside a previous timeout can (and does) mint another.
    // (`invoker` is read at fire time, not here; `event_loop` is reached
    // through the host when the timer is armed below.)
    let (global, sig_proto) = host(ctx, |h| (h.global, h.sig_proto))?;
    let Some(holder) = holder_of(heap, global) else {
        // Page sabotage (deleted hidden global slot): no way to root the
        // signal, so no way to hand one back. Fail closed.
        return Err(err_type("AbortSignal.timeout: abort context is gone"));
    };

    let signal = make_signal(heap, Some(sig_proto))?;
    // Root the signal on the holder BEFORE the host entry exists: the
    // entry's `Gc` handle is only sound while the holder roots it.
    heap.dense_push(holder, Value::Object(signal))
        .map_err(|_| NativeError::OutOfMemory)?;

    // Register under one host borrow, so a re-entrant registration from
    // inside a listener never sees a half-written entry; arm the timer
    // after the record exists so a fire can resolve both.
    host(ctx, |h| {
        let id = h.next_callback();
        let timer_id = h.event_loop.set_timeout(id, delay_ms);
        h.pending.insert(id, PendingTimeout { timer_id, signal });
    })?;
    Ok(Value::Object(signal))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// AbortSignal.any()
// ---------------------------------------------------------------------------

/// Hidden property on an **input** signal of `AbortSignal.any()`. It holds
/// a dense array of every composite signal that input guards. When the
/// input aborts, the single shared fan-out watch reads this list off
/// `this` (the aborting input) and aborts every composite, with no
/// Rust-side host table. A source can guard several composites (one
/// signal may appear in several `any()` calls), so this is a list.
const ANY_COMPOSITES_KEY: &str = "\u{0}bowser:any-composites";
/// Hidden property on a composite signal naming the context that made
/// it. `do_abort` needs the host's event-loop/invoker; the composite owns
/// its id (not the input, which fetch may have already stamped).
const ANY_CTX_KEY: &str = "\u{0}bowser:any-ctx";

/// True when `v` is one of this module's signals (has the hidden
/// `aborted` flag). Used to brand-check `AbortSignal.any()` inputs.
fn is_signal(heap: &Heap, v: Value) -> bool {
    matches!(v, Value::Object(o) if read_bool(heap, o, SIG_ABORTED_KEY).is_some())
}

/// Read a hidden `u32` (`Value::Int`) property, or `None` when absent or
/// out of range. High callback ids are stored as negative `i32`, so the
/// `>= 0` guard is deliberate — these holds are context ids, not callbacks.
fn read_id_prop(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Int(i)) if i >= 0 => Some(i as u32),
        _ => None,
    }
}

/// The single fan-out watch installed on every `AbortSignal.any()` input.
/// `this` is the signal that just aborted; the watch reads that signal's
/// composite list and aborts each one with the input's reason. Reusing one
/// `fn` pointer for all `any()` calls is safe because all per-call state
/// lives on the signals: a native cannot carry state in its `NativeFn`
/// payload (a plain `fn` pointer), but it can read `this` and the hidden
/// props on the signals it reaches. It is idempotent: `do_abort` no-ops
/// once a composite is already aborted, so several inputs aborting in
/// sequence settle it exactly once (the first reason wins, per spec).
fn n_any_watch(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(source) = this else {
        return Ok(Value::Undefined);
    };
    let composites = heap
        .get_property(source, Wtf8::from_str(ANY_COMPOSITES_KEY))
        .and_then(|p| match p.value {
            Value::Object(arr) => Some(arr),
            _ => None,
        });
    let Some(composites) = composites else {
        return Ok(Value::Undefined);
    };
    // Root the composite list across the whole fan-out. `do_abort` fires
    // page listeners that can allocate and collect, and the list's only
    // steady root is the source's hidden `ANY_COMPOSITES_KEY` property —
    // which is page-discoverable and page-deletable (a sabotaging listener
    // could drop it mid-fan-out). A temporary root makes the Rust `Gc`
    // handle safe regardless of what the listeners do to that property.
    with_temp_root(heap, Value::Object(composites), |heap| {
        // The source's reason was stored by `do_abort` before it fired this
        // watch; it stays rooted by the source signal for the whole call.
        let source_reason = heap
            .get_property(source, Wtf8::from_str(SIG_REASON_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined);
        // Re-read each composite by index from the rooted array rather than
        // holding a Rust `Vec<Gc<_>>`: an earlier composite's `do_abort` can
        // collect (it allocates its reason object and fires listeners). The
        // length is re-read too, so a re-entrant append cannot be missed;
        // composite entries are only ever appended, never removed, so
        // indices are stable.
        let mut i = 0u64;
        while i < heap.dense_len(composites) {
            let target = heap.dense_get(composites, i).and_then(|v| match v {
                Value::Object(o) => Some(o),
                _ => None,
            });
            i += 1;
            let Some(target) = target else { continue };
            let Some(ctx) = read_id_prop(heap, target, ANY_CTX_KEY) else {
                continue;
            };
            let Ok((event_loop, invoker)) =
                host(ctx, |h| (h.event_loop.clone(), h.invoker.clone()))
            else {
                continue;
            };
            // `source_reason` is rooted by the source signal; `do_abort`
            // reads it before allocating. A real error propagates to the
            // abort algorithm, which logs it and continues with other
            // watches.
            do_abort(
                heap,
                &event_loop,
                &invoker,
                target,
                Some(source_reason),
                AbortedBy::Controller,
            )?;
        }
        Ok(Value::Undefined)
    })
}

/// `AbortSignal.any(iterable)` (static): a signal that aborts when the
/// first input aborts. If any input is already aborted, the composite is
/// aborted synchronously with that input's reason; otherwise it stays
/// live until an input fires.
///
/// # Divergence: composite retention
///
/// Each input keeps every composite it guards in a hidden list for the
/// lifetime of the input (or its context). The engine's GC has no
/// ephemerons or working finalizers, so an input cannot drop its entries
/// when a composite becomes unreachable; the conservative alternative
/// (unrooted Rust-side handles) would dangle. Pages that create an
/// unbounded number of composites from one long-lived input therefore
/// retain them all — the same lifecycle compromise as this engine's
/// `WeakRef` island. Normal use (one composite per input set) is bounded.
///
/// The inputs are collected with [`crate::vm::for_each_element`], which
/// needs an active VM; calling `any()` outside a VM returns a `TypeError`
/// (the module's direct-native unit tests drive the array path through a
/// small VM eval instead).
fn n_any(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this, "AbortSignal.any")?;
    let sig_proto = host(ctx, |h| h.sig_proto)?;

    let sources = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    // Root `sources` across the whole iteration: `dense_push` allocates
    // and can collect, and a Rust-local `Gc` is not itself a root.
    with_temp_root(heap, Value::Object(sources), |heap| {
        let arg = args.first().copied().unwrap_or(Value::Undefined);
        let mut push = |heap: &mut Heap, _i: usize, elem: Value| -> Result<(), NativeError> {
            if !is_signal(heap, elem) {
                return Err(NativeError::TypeError(
                    "AbortSignal.any: iterable contains a non-AbortSignal".into(),
                ));
            }
            heap.dense_push(sources, elem)?;
            Ok(())
        };
        crate::vm::for_each_element(heap, arg, &mut push)?;

        let composite = make_signal(heap, Some(sig_proto))?;
        with_temp_root(heap, Value::Object(composite), |heap| {
            def(heap, composite, ANY_CTX_KEY, Value::Int(ctx as i32))?;
            // One native function object shared by the whole call: a
            // native's `fn` payload cannot carry per-call state, so the
            // composite list lives on each input signal instead.
            let watch = heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    n_any_watch as crate::value::NativeFn,
                )))
                .map_err(|_| NativeError::OutOfMemory)?;
            with_temp_root(heap, Value::Object(watch), |heap| {
                let len = heap.dense_len(sources);
                let mut i = 0u64;
                let mut first_aborted: Option<Gc<Object>> = None;
                while i < len {
                    let elem = heap.dense_get(sources, i);
                    i += 1;
                    let Some(Value::Object(input)) = elem else {
                        continue;
                    };
                    // Append the composite to the input's composite list.
                    let list = match heap
                        .get_property(input, Wtf8::from_str(ANY_COMPOSITES_KEY))
                        .map(|p| p.value)
                    {
                        Some(Value::Object(arr)) => arr,
                        _ => heap
                            .new_dense_array()
                            .map_err(|_| NativeError::OutOfMemory)?,
                    };
                    // Root the list across push+def: a fresh array is
                    // reachable only from this Rust local until the store,
                    // and both calls can collect (the `n_match_media`
                    // hazard). Rooting an already-rooted list is harmless.
                    with_temp_root(heap, Value::Object(list), |heap| {
                        heap.dense_push(list, Value::Object(composite))?;
                        def(heap, input, ANY_COMPOSITES_KEY, Value::Object(list))
                            .map_err(|_| NativeError::OutOfMemory)
                    })?;
                    // Add the shared watch to the input's engine-private
                    // watch list (fired by `do_abort` before page listeners).
                    let watch_list = match heap
                        .get_property(input, Wtf8::from_str(FETCH_WATCH_KEY))
                        .map(|p| p.value)
                    {
                        Some(Value::Object(arr)) => arr,
                        _ => heap
                            .new_dense_array()
                            .map_err(|_| NativeError::OutOfMemory)?,
                    };
                    // Root the watch list across the dedupe scan, push,
                    // and store: a fresh array is otherwise reachable only
                    // from this Rust local, and push+def can collect.
                    with_temp_root(heap, Value::Object(watch_list), |heap| {
                        // Dedupe by native fn-pointer identity: all `any()`
                        // watches share `n_any_watch`, and one per input is
                        // enough because the composite list is stored on the
                        // input (so a single watch aborts every composite).
                        let mut already = false;
                        let watch_len = heap.dense_len(watch_list);
                        for j in 0..watch_len {
                            if let Some(Value::Object(existing)) = heap.dense_get(watch_list, j)
                                && matches!(
                                    object_kind(existing),
                                    ObjectKind::NativeFunction(g)
                                        if std::ptr::fn_addr_eq(
                                            g,
                                            n_any_watch as crate::value::NativeFn,
                                        )
                                )
                            {
                                already = true;
                                break;
                            }
                        }
                        if !already {
                            heap.dense_push(watch_list, Value::Object(watch))?;
                            def(heap, input, FETCH_WATCH_KEY, Value::Object(watch_list))
                                .map_err(|_| NativeError::OutOfMemory)?;
                        }
                        Ok::<(), NativeError>(())
                    })?;
                    if first_aborted.is_none()
                        && read_bool(heap, input, SIG_ABORTED_KEY) == Some(true)
                    {
                        first_aborted = Some(input);
                    }
                }
                if let Some(input) = first_aborted {
                    let reason = heap
                        .get_property(input, Wtf8::from_str(SIG_REASON_KEY))
                        .map(|p| p.value)
                        .unwrap_or(Value::Undefined);
                    let (event_loop, invoker) =
                        host(ctx, |h| (h.event_loop.clone(), h.invoker.clone()))?;
                    do_abort(
                        heap,
                        &event_loop,
                        &invoker,
                        composite,
                        Some(reason),
                        AbortedBy::Controller,
                    )?;
                }
                // No extra holder root: every input signal's hidden
                // composite list already roots this object, and the
                // returned value is rooted by the caller's stack. A
                // holder push would retain one signal per `any()` call
                // for the whole lifetime of the context.
                Ok(Value::Object(composite))
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::{Clock, FakeClock, TaskRunner};
    use crate::value::NativeFn;
    use std::cell::Cell;

    fn probe_a(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn probe_b(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// Runs inside `call`, so a test can act from within a listener.
    type OnCall = Option<Box<dyn FnMut(&mut Heap, Value)>>;

    /// Records `(function, this, args)` per invocation. When `throw` is
    /// set, every call also reports an error — the abort paths are
    /// report-and-continue, so a throwing listener must not unwind the
    /// native.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        on_call: RefCell<OnCall>,
        throw: Cell<bool>,
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            let mut out = Ok(Value::Undefined);
            if let Some(f) = self.on_call.borrow_mut().as_mut() {
                f(heap, this);
            }
            if self.throw.get() {
                out = Err(InvokeError("probe listener threw".into()));
            }
            out
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        event_loop: Rc<EventLoop>,
        clock: Rc<FakeClock>,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(7);
        // Mirror `install_web_apis`: the hidden context id on the global.
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock.clone() as Rc<dyn Clock>));
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        install_abort(&mut heap, global, ctx, event_loop.clone(), invoker_obj).unwrap();
        Fx {
            heap,
            global,
            ctx,
            event_loop,
            clock,
            invoker,
        }
    }

    fn global_val(fx: &Fx) -> Value {
        Value::Object(fx.global)
    }

    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    /// The embedder's runner: offer `FireTimer` to this module's table.
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            try_run_abort_task(self.heap, self.ctx, &task);
        }
    }

    fn run_loop(fx: &mut Fx) {
        let el = fx.event_loop.clone();
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        el.run_until_idle(&mut runner);
    }

    fn fired_funcs(fx: &Fx) -> Vec<Value> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(f, _, _)| *f)
            .collect()
    }

    fn fired_this(fx: &Fx) -> Vec<Value> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(_, t, _)| *t)
            .collect()
    }

    fn fired_args(fx: &Fx) -> Vec<Vec<Value>> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(_, _, a)| a.clone())
            .collect()
    }

    fn obj_of(v: Value) -> Gc<Object> {
        match v {
            Value::Object(o) => o,
            other => panic!("expected an object, got {other:?}"),
        }
    }

    /// The `AbortSignal` constructor object off the fixture's global.
    fn sig_ctor(fx: &Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("AbortSignal"))
            .expect("global has AbortSignal")
            .value
    }

    /// `new AbortController()` through the native. The tests drive the
    /// native directly (no VM), so there is no `active_new_target` and
    /// the realm resolves from the receiver: the global, which carries
    /// the hidden context id — the plain-call spelling this engine's
    /// constructors accept.
    fn controller(fx: &mut Fx) -> Value {
        let this = global_val(fx);
        let v = n_abort_controller(&mut fx.heap, this, &[]).unwrap();
        assert!(matches!(v, Value::Object(_)), "no controller built");
        // The receiver was the ctx-carrying global, so a fresh
        // controller was built rather than stamping it.
        assert_ne!(v, this, "controller must not be the global");
        v
    }

    /// The controller's `signal` through the real accessor.
    fn signal_of(fx: &mut Fx, ctrl: Value) -> Value {
        n_ctrl_signal_get(&mut fx.heap, ctrl, &[]).unwrap()
    }

    /// `controller.abort(reason?)` through the real native.
    fn abort(fx: &mut Fx, ctrl: Value, args: &[Value]) {
        n_ctrl_abort(&mut fx.heap, ctrl, args).unwrap();
    }

    /// `signal.addEventListener("abort", cb)` through the real native.
    fn add_listener(fx: &mut Fx, signal: Value, cb: Value) {
        let t = fx.heap.alloc_str("abort").unwrap();
        n_add_listener(&mut fx.heap, signal, &[Value::Str(t), cb]).unwrap();
    }

    /// `signal.removeEventListener("abort", cb)` through the real native.
    fn remove_listener(fx: &mut Fx, signal: Value, cb: Value) {
        let t = fx.heap.alloc_str("abort").unwrap();
        n_remove_listener(&mut fx.heap, signal, &[Value::Str(t), cb]).unwrap();
    }

    /// `signal.aborted` through the real accessor.
    fn aborted_of(fx: &mut Fx, signal: Value) -> bool {
        match n_aborted_get(&mut fx.heap, signal, &[]).unwrap() {
            Value::Bool(b) => b,
            other => panic!("aborted is {other:?}"),
        }
    }

    /// `signal.reason` through the real accessor.
    fn reason_of(fx: &mut Fx, signal: Value) -> Value {
        n_reason_get(&mut fx.heap, signal, &[]).unwrap()
    }

    /// `signal.throwIfAborted()` through the real native.
    fn throw_if_aborted(fx: &mut Fx, signal: Value) -> Result<Value, NativeError> {
        n_throw_if_aborted(&mut fx.heap, signal, &[])
    }

    /// `AbortSignal.timeout(ms)` through the real static, `this` being
    /// the constructor object (as a VM call would hand it).
    fn timeout(fx: &mut Fx, ms: Value) -> Value {
        let ctor = sig_ctor(fx);
        n_timeout(&mut fx.heap, ctor, &[ms]).unwrap()
    }

    fn listener_count(fx: &Fx, signal: Value) -> usize {
        let obj = obj_of(signal);
        let arr = listeners_of(&fx.heap, obj).expect("signal has a listener array");
        fx.heap.dense_len(arr) as usize
    }

    /// The `name` property of a reason object.
    fn reason_name(fx: &Fx, reason: Value) -> String {
        match fx
            .heap
            .get_property(obj_of(reason), Wtf8::from_str("name"))
            .expect("reason has a name")
            .value
        {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("reason name is {other:?}"),
        }
    }

    #[test]
    fn install_defines_abort_globals() {
        let fx = setup();
        for name in ["AbortController", "AbortSignal"] {
            let v = fx
                .heap
                .get_property(fx.global, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("global is missing {name}"))
                .value;
            assert!(
                matches!(v, Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))),
                "{name} is not a native function"
            );
        }
        // `AbortSignal` carries its `timeout` static and `prototype`.
        let sig = obj_of(sig_ctor(&fx));
        assert!(
            fx.heap
                .get_property(sig, Wtf8::from_str("timeout"))
                .is_some(),
            "AbortSignal.timeout is missing"
        );
        assert!(
            fx.heap
                .get_property(sig, Wtf8::from_str("prototype"))
                .is_some()
        );
        // The controller prototype carries the `signal` accessor and
        // the `abort` native (`signal` is an accessor, so the presence
        // check reads the accessor table, not the data table).
        let ctrl = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("AbortController"))
            .unwrap()
            .value;
        let proto = match fx
            .heap
            .get_property(obj_of(ctrl), Wtf8::from_str("prototype"))
            .unwrap()
            .value
        {
            Value::Object(p) => p,
            other => panic!("controller prototype is {other:?}"),
        };
        assert!(
            fx.heap
                .get_accessor(proto, Wtf8::from_str("signal"))
                .is_some(),
            "controller prototype has no signal accessor"
        );
        assert!(
            fx.heap
                .get_property(proto, Wtf8::from_str("abort"))
                .is_some()
        );
        // The signal prototype carries `throwIfAborted` and the listener
        // surface, and its `aborted` accessor is readable as `false` on
        // this realm's own objects.
        let sig_proto = match fx
            .heap
            .get_property(obj_of(sig_ctor(&fx)), Wtf8::from_str("prototype"))
            .unwrap()
            .value
        {
            Value::Object(p) => p,
            other => panic!("signal prototype is {other:?}"),
        };
        for native in ["throwIfAborted", "addEventListener", "removeEventListener"] {
            assert!(
                fx.heap
                    .get_property(sig_proto, Wtf8::from_str(native))
                    .is_some(),
                "signal prototype is missing {native}"
            );
        }
        assert!(
            fx.heap
                .get_accessor(sig_proto, Wtf8::from_str("aborted"))
                .is_some()
        );
        assert!(
            fx.heap
                .get_accessor(sig_proto, Wtf8::from_str("reason"))
                .is_some()
        );
        assert!(
            fx.heap
                .get_accessor(sig_proto, Wtf8::from_str("onabort"))
                .is_some()
        );
    }

    #[test]
    fn controller_builds_a_fresh_signal_per_instance() {
        let mut fx = setup();
        let c1 = controller(&mut fx);
        let c2 = controller(&mut fx);
        let s1 = signal_of(&mut fx, c1);
        let s2 = signal_of(&mut fx, c2);
        assert_ne!(s1, s2, "two controllers share a signal");
        // Same realm, same signal prototype (the construct path links
        // through the host's copy).
        assert_eq!(
            fx.heap.get(obj_of(s1)).prototype,
            fx.heap.get(obj_of(s2)).prototype
        );
    }

    #[test]
    fn default_reason_is_abort_error_shaped() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        assert!(!aborted_of(&mut fx, signal));
        assert_eq!(reason_of(&mut fx, signal), Value::Undefined);

        abort(&mut fx, ctrl, &[]);
        assert!(aborted_of(&mut fx, signal));
        let reason = reason_of(&mut fx, signal);
        assert_eq!(reason_name(&fx, reason), "AbortError");
        let msg = fx
            .heap
            .get_property(obj_of(reason), Wtf8::from_str("message"))
            .expect("default reason has a message")
            .value;
        assert!(
            matches!(msg, Value::Str(s) if s.as_wtf8() == "signal is aborted without reason"),
            "message is {msg:?}"
        );
    }

    #[test]
    fn explicit_reason_stored_as_is() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let marker = fx.heap.alloc_str("boom").unwrap();
        abort(&mut fx, ctrl, &[Value::Str(marker)]);
        assert!(aborted_of(&mut fx, signal));
        assert_eq!(reason_of(&mut fx, signal), Value::Str(marker));
        // An object reason is stored by identity.
        let c2 = controller(&mut fx);
        let payload = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        abort(&mut fx, c2, &[Value::Object(payload)]);
        let s2 = signal_of(&mut fx, c2);
        assert_eq!(reason_of(&mut fx, s2), Value::Object(payload));
        // An `undefined` explicit reason still defaults.
        let c3 = controller(&mut fx);
        abort(&mut fx, c3, &[Value::Undefined]);
        let s3 = signal_of(&mut fx, c3);
        let r3 = reason_of(&mut fx, s3);
        assert_eq!(reason_name(&fx, r3), "AbortError");
    }

    #[test]
    fn abort_is_idempotent_and_fires_once() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, signal, a);

        abort(&mut fx, ctrl, &[]);
        assert_eq!(fired_funcs(&fx), vec![a]);
        // A second abort neither re-fires the listener nor overwrites
        // the reason.
        let marker = fx.heap.alloc_str("second").unwrap();
        abort(&mut fx, ctrl, &[Value::Str(marker)]);
        assert_eq!(fired_funcs(&fx), vec![a]);
        let r = reason_of(&mut fx, signal);
        assert_eq!(reason_name(&fx, r), "AbortError");
        assert!(aborted_of(&mut fx, signal));
    }

    #[test]
    fn onabort_and_add_listener_fire_in_registration_order() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let first = callable(&mut fx, probe_a);
        let second = callable(&mut fx, probe_b);
        // `onabort` first, then an addEventListener listener: one
        // backing list, invocation follows registration order.
        n_onabort_set(&mut fx.heap, signal, &[first]).unwrap();
        add_listener(&mut fx, signal, second);
        abort(&mut fx, ctrl, &[]);
        assert_eq!(fired_funcs(&fx), vec![first, second]);
        // `this` is the signal; the event is the single argument.
        assert_eq!(fired_this(&fx), vec![signal, signal]);
        for a in fired_args(&fx) {
            assert_eq!(a.len(), 1, "the abort event is the one argument");
        }
    }

    #[test]
    fn event_carries_type_target_and_reason() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, signal, a);
        let marker = fx.heap.alloc_str("boom").unwrap();
        abort(&mut fx, ctrl, &[Value::Str(marker)]);

        let evt = obj_of(fired_args(&fx)[0][0]);
        let field = |name: &str| {
            fx.heap
                .get_property(evt, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("event has {name}"))
                .value
        };
        assert!(matches!(field("type"), Value::Str(s) if s.as_wtf8() == "abort"));
        assert_eq!(field("target"), signal);
        assert_eq!(field("currentTarget"), signal);
        assert_eq!(field("reason"), Value::Str(marker));
        assert!(matches!(field("isTrusted"), Value::Bool(true)));
        assert!(matches!(field("trusted"), Value::Bool(true)));
    }

    #[test]
    fn remove_event_listener_prevents_fire() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, signal, a);
        remove_listener(&mut fx, signal, a);
        assert_eq!(listener_count(&fx, signal), 0);
        abort(&mut fx, ctrl, &[]);
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn non_callable_onabort_and_listener_are_ignored() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        // A non-callable `onabort` assignment clears, never stores.
        n_onabort_set(&mut fx.heap, signal, &[Value::Int(7)]).unwrap();
        assert_eq!(
            n_onabort_get(&mut fx.heap, signal, &[]).unwrap(),
            Value::Null
        );
        assert_eq!(listener_count(&fx, signal), 0);
        // A non-callable addEventListener callback is a no-op.
        add_listener(&mut fx, signal, Value::Null);
        add_listener(&mut fx, signal, Value::Undefined);
        add_listener(&mut fx, signal, Value::Int(1));
        assert_eq!(listener_count(&fx, signal), 0);
        abort(&mut fx, ctrl, &[]);
        assert!(fired_funcs(&fx).is_empty());
        // The signal is already aborted, so a *later* `onabort` (or
        // listener) on it never fires — the WHATWG abort algorithm
        // runs an aborted signal's listeners at abort time only, and
        // the module's idempotent `do_abort` enforces exactly that
        // (same semantics as `abort_is_idempotent_and_fires_once`).
        let a = callable(&mut fx, probe_a);
        n_onabort_set(&mut fx.heap, signal, &[a]).unwrap();
        assert_eq!(n_onabort_get(&mut fx.heap, signal, &[]).unwrap(), a);
        abort(&mut fx, ctrl, &[]);
        assert!(fired_funcs(&fx).is_empty());
        // A callable `onabort` set *before* the abort is readable back
        // through the getter and fires exactly once per signal.
        let b = callable(&mut fx, probe_b);
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        n_onabort_set(&mut fx.heap, signal, &[b]).unwrap();
        assert_eq!(n_onabort_get(&mut fx.heap, signal, &[]).unwrap(), b);
        abort(&mut fx, ctrl, &[]);
        assert_eq!(fired_funcs(&fx), vec![b]);
    }

    #[test]
    fn duplicate_registration_is_one_listener() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, signal, a);
        add_listener(&mut fx, signal, a);
        assert_eq!(listener_count(&fx, signal), 1);
        abort(&mut fx, ctrl, &[]);
        assert_eq!(fired_funcs(&fx), vec![a]);
    }

    #[test]
    fn throw_if_aborted_throws_the_stored_reason() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        // Before abort: a plain return.
        assert_eq!(throw_if_aborted(&mut fx, signal).unwrap(), Value::Undefined);
        let marker = fx.heap.alloc_str("boom").unwrap();
        abort(&mut fx, ctrl, &[Value::Str(marker)]);
        // After: the stored reason, thrown as the JS value itself.
        match throw_if_aborted(&mut fx, signal).unwrap_err() {
            NativeError::JsThrown(Value::Str(s)) => assert_eq!(s.as_wtf8(), "boom"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn throwing_listener_is_report_and_continue() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        add_listener(&mut fx, signal, a);
        add_listener(&mut fx, signal, b);
        // Every invocation reports an error from here on: both
        // listeners still run, and the native still returns
        // successfully — the abort path is report-and-continue, the
        // crate's dispatch discipline.
        fx.invoker.borrow_mut().throw.set(true);
        abort(&mut fx, ctrl, &[]);
        assert_eq!(fired_funcs(&fx), vec![a, b]);
        // The flag and reason were stored before any listener ran.
        assert!(aborted_of(&mut fx, signal));
        let r = reason_of(&mut fx, signal);
        assert_eq!(reason_name(&fx, r), "AbortError");
    }

    // -- AbortSignal.timeout ---------------------------------------------

    #[test]
    fn timeout_fires_under_fake_clock_and_releases_the_holder_slot() {
        let mut fx = setup();
        let signal = timeout(&mut fx, Value::Int(50));
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, signal, a);
        // Pending: nothing has fired, the loop has work, and the holder
        // roots the signal for as long as the timeout is pending.
        assert!(fired_funcs(&fx).is_empty());
        assert!(fx.event_loop.has_pending_work());
        let holder = holder_of(&fx.heap, fx.global).expect("holder");
        assert_eq!(fx.heap.dense_len(holder), 1);
        assert_eq!(fx.heap.dense_get(holder, 0), Some(signal));

        fx.clock.advance(50);
        run_loop(&mut fx);
        assert_eq!(fired_funcs(&fx), vec![a]);
        // Timeout reason shape.
        assert!(aborted_of(&mut fx, signal));
        assert_eq!(
            {
                let r = reason_of(&mut fx, signal);
                reason_name(&fx, r).len()
            },
            "TimeoutError".len()
        );
        // The holder slot is released after the fire: a page minting
        // timeouts in a loop does not grow the rooted set.
        let holder = holder_of(&fx.heap, fx.global).expect("holder");
        assert_eq!(fx.heap.dense_len(holder), 0, "holder slot not released");
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn timeout_signal_before_deadline_is_not_aborted() {
        let mut fx = setup();
        let signal = timeout(&mut fx, Value::Int(50));
        assert!(!aborted_of(&mut fx, signal));
        assert_eq!(reason_of(&mut fx, signal), Value::Undefined);
        // Before the deadline the loop finds nothing due.
        run_loop(&mut fx);
        assert!(fired_funcs(&fx).is_empty());
        assert!(!aborted_of(&mut fx, signal));
        fx.clock.advance(49);
        run_loop(&mut fx);
        assert!(fired_funcs(&fx).is_empty());
        fx.clock.advance(1);
        run_loop(&mut fx);
        // No listener was registered, so nothing was invoked — the abort
        // itself still happened (observable through `aborted`).
        assert!(fired_funcs(&fx).is_empty());
        assert!(aborted_of(&mut fx, signal));
    }

    #[test]
    fn timeout_coercion_and_errors() {
        let mut fx = setup();
        // Undefined/null/zero/negative clamp; a boolean coerces.
        timeout(&mut fx, Value::Undefined);
        timeout(&mut fx, Value::Int(0));
        timeout(&mut fx, Value::Int(-5)); // clamps to 0
        timeout(&mut fx, Value::Bool(true)); // WebIDL ToNumber(true)
        let ctor = sig_ctor(&fx);
        for bad in [
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Float(f64::NEG_INFINITY),
        ] {
            let err = n_timeout(&mut fx.heap, ctor, &[bad]).unwrap_err();
            assert!(matches!(err, NativeError::TypeError(_)), "{bad:?}");
        }
        // Strings are not coerced (the `bindings_timers` precedent).
        let s = fx.heap.alloc_str("100").unwrap();
        let err = n_timeout(&mut fx.heap, ctor, &[Value::Str(s)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // A receiver without this realm's id: fail closed.
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = n_timeout(&mut fx.heap, Value::Object(plain), &[Value::Int(1)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn remove_abort_context_clears_pending_timeout() {
        let mut fx = setup();
        let signal = timeout(&mut fx, Value::Int(50));
        let _ = signal;
        assert!(fx.event_loop.has_pending_work());
        remove_abort_context(fx.ctx);
        // The pending timer is gone from the loop, so nothing can fire.
        assert!(!fx.event_loop.has_pending_work());
        run_loop(&mut fx);
        assert!(fired_funcs(&fx).is_empty());
        // Idempotent.
        remove_abort_context(fx.ctx);
    }

    #[test]
    fn timeout_re_registration_from_inside_a_listener_reenters_the_host() {
        let mut fx = setup();
        let s1 = timeout(&mut fx, Value::Int(0));
        let a = callable(&mut fx, probe_a);
        add_listener(&mut fx, s1, a);
        // A listener that mints another timeout: the host borrow is
        // released before it runs, so this must not panic.
        let g = fx.global;
        fx.invoker.borrow_mut().on_call.replace(Some(Box::new(
            move |heap: &mut Heap, _this: Value| {
                let ctor = heap
                    .get_property(g, Wtf8::from_str("AbortSignal"))
                    .expect("AbortSignal")
                    .value;
                let _ = n_timeout(heap, ctor, &[Value::Int(10)]);
            },
        )));
        fx.clock.advance(10);
        run_loop(&mut fx);
        // The original listener fired and the re-entrant timeout armed;
        // it fires on this pump (its deadline is 10ms further out, and
        // the clock is already there).
        assert_eq!(fired_funcs(&fx), vec![a]);
        assert!(fx.event_loop.has_pending_work());
        run_loop(&mut fx);
        assert_eq!(
            fired_funcs(&fx).len(),
            1,
            "no listener on the re-armed signal"
        );
        assert!(fx.event_loop.has_pending_work());
        // Its deadline arrives after the clock passes it.
        fx.clock.advance(10);
        run_loop(&mut fx);
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn try_run_abort_task_ignores_foreign_tasks() {
        let mut fx = setup();
        // A callback id this module never issued: a miss, no call.
        assert!(!try_run_abort_task(
            &mut fx.heap,
            fx.ctx,
            &Task::FireTimer {
                timer_id: 1,
                callback: 4242,
            }
        ));
        // Non-timer tasks are never ours.
        assert!(!try_run_abort_task(
            &mut fx.heap,
            fx.ctx,
            &Task::PromiseJob { job: 1 }
        ));
        // An unknown context is a miss, not a panic.
        assert!(!try_run_abort_task(
            &mut fx.heap,
            ContextId(999),
            &Task::FireTimer {
                timer_id: 1,
                callback: FIRST_ABORT_CALLBACK_ID,
            }
        ));
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn consumed_timeout_id_is_never_reported_foreign() {
        let mut fx = setup();
        let signal = timeout(&mut fx, Value::Int(0));
        // Simulate page sabotage: the signal's listener entry is gone,
        // but the pending record still names it. The fire consumes the
        // pending entry, so the task must report as ours — reporting
        // `false` after consuming would hand this id to another
        // module's table.
        let obj = obj_of(signal);
        let arr = listeners_of(&fx.heap, obj).expect("listener array");
        let len = fx.heap.dense_len(arr);
        for i in 0..len {
            let Some(v) = fx.heap.dense_get(arr, i) else {
                continue;
            };
            // Remove every listener through the real native.
            let t = fx.heap.alloc_str("abort").unwrap();
            n_remove_listener(&mut fx.heap, signal, &[Value::Str(t), v]).unwrap();
        }
        let task = Task::FireTimer {
            timer_id: 1,
            callback: FIRST_ABORT_CALLBACK_ID,
        };
        assert!(try_run_abort_task(&mut fx.heap, fx.ctx, &task));
        // The signal was aborted by the fire, holder slot released.
        assert!(aborted_of(&mut fx, signal));
        let holder = holder_of(&fx.heap, fx.global).expect("holder");
        assert_eq!(fx.heap.dense_len(holder), 0);
        assert!(fired_funcs(&fx).is_empty(), "no listener, no call");
    }

    #[test]
    fn readonly_setter_is_a_silent_noop() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        // `aborted`/`reason`/`signal` writes are silent no-ops.
        assert_eq!(
            n_readonly_set(&mut fx.heap, signal, &[Value::Bool(true)]).unwrap(),
            Value::Undefined
        );
        assert_eq!(
            n_readonly_set(&mut fx.heap, ctrl, &[Value::Int(1)]).unwrap(),
            Value::Undefined
        );
        // The getters still report engine-written state.
        assert!(!aborted_of(&mut fx, signal));
    }

    #[test]
    fn foreign_receivers_fail_closed() {
        let mut fx = setup();
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        // `abort` / `signal` on foreign receivers.
        assert!(n_ctrl_abort(&mut fx.heap, Value::Int(1), &[]).is_err());
        assert!(n_ctrl_abort(&mut fx.heap, Value::Object(plain), &[]).is_err());
        assert!(n_ctrl_signal_get(&mut fx.heap, Value::Int(1), &[]).is_err());
        assert!(n_ctrl_signal_get(&mut fx.heap, Value::Object(plain), &[]).is_err());
        // `AbortController` with a ctx-carrying foreign receiver (the
        // global): builds a fresh controller, never stamps the realm.
        let g = global_val(&fx);
        let v = n_abort_controller(&mut fx.heap, g, &[]).unwrap();
        assert_ne!(v, g);
        assert_ne!(v, global_val(&fx));
        // `AbortSignal` construction is illegal either way.
        assert!(n_abort_signal_ctor(&mut fx.heap, Value::Undefined, &[]).is_err());
        let g = global_val(&fx);
        assert!(n_abort_signal_ctor(&mut fx.heap, g, &[]).is_err());
        // A non-object `throwIfAborted` receiver: a plain return, not
        // an error (a primitive cannot be aborted).
        assert_eq!(
            n_throw_if_aborted(&mut fx.heap, Value::Int(1), &[]).unwrap(),
            Value::Undefined
        );
        // A non-object `toString`-style receiver reporting "not
        // aborted": the safe answer for this engine's unbranded
        // prototype (see `n_aborted_get`).
        assert!(matches!(
            n_aborted_get(&mut fx.heap, Value::Int(1), &[]).unwrap(),
            Value::Bool(false)
        ));
        assert_eq!(
            n_reason_get(&mut fx.heap, Value::Int(1), &[]).unwrap(),
            Value::Undefined
        );
        assert_eq!(
            n_onabort_get(&mut fx.heap, Value::Int(1), &[]).unwrap(),
            Value::Null
        );
    }

    #[test]
    fn reason_before_abort_is_undefined_and_after_is_stored() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        assert_eq!(reason_of(&mut fx, signal), Value::Undefined);
        let marker = fx.heap.alloc_str("late").unwrap();
        abort(&mut fx, ctrl, &[Value::Str(marker)]);
        assert_eq!(reason_of(&mut fx, signal), Value::Str(marker));
    }

    #[test]
    fn listener_sabotage_fails_soft() {
        let mut fx = setup();
        let ctrl = controller(&mut fx);
        let signal = signal_of(&mut fx, ctrl);
        // A page that deletes the signal's hidden listener slot: the
        // abort still records state and fires nothing, without panic.
        fx.heap
            .delete_property(obj_of(signal), Wtf8::from_str(SIG_LISTENERS_KEY));
        abort(&mut fx, ctrl, &[]);
        assert!(aborted_of(&mut fx, signal));
        let r = reason_of(&mut fx, signal);
        assert_eq!(reason_name(&fx, r), "AbortError");
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn vm_construct_path_yields_a_proto_ful_controller() {
        // Pin for the bundled `ctrl_proto` fix: the VM's native construct
        // arm hands the native `this = Undefined` (no pre-created
        // instance) with the constructor object as `new.target`. Before
        // the fix the freshly built controller was proto-less — every
        // page-level `new AbortController().abort()` was a TypeError.
        // This drives exactly that path and asserts the methods resolve
        // through the prototype chain.
        let mut fx = setup();
        let ctor = match sig_ctor_of(&fx) {
            v @ Value::Object(_) => v,
            v => panic!("AbortController ctor is {v:?}"),
        };
        let prev = crate::vm::set_new_target(Some(ctor));
        let ctrl = n_abort_controller(&mut fx.heap, Value::Undefined, &[])
            .expect("the VM construct path must build a controller from this=Undefined");
        crate::vm::set_new_target(prev);
        let ctrl_obj = obj_of(ctrl);
        // `get_property` is own-scope only AND cannot see accessors
        // (they live as `AccessorProp`, not data `Property`):
        // resolution through the prototype chain is exactly what a
        // page-level `ctrl.abort` does, so assert `abort` (a data
        // native) through the chain walk, and the `signal` accessor by
        // running its getter with the built controller.
        let on_chain = |key: &str| {
            crate::builtin_object_array::walk_proto_chain(&fx.heap, ctrl_obj, |cur| {
                fx.heap
                    .get_property(cur, Wtf8::from_str(key))
                    .map(|p| p.value)
            })
            .unwrap_or(Value::Undefined)
        };
        assert!(
            matches!(on_chain("abort"), Value::Object(_)),
            "abort resolves through the proto chain"
        );
        // The accessor runs: reading signal through the native with
        // the proto-chain-resolved controller hands back a real signal
        // object, not throw.
        let sig = n_ctrl_signal_get(&mut fx.heap, ctrl, &[]).unwrap();
        assert!(matches!(sig, Value::Object(_)), "signal accessor runs");
    }

    /// The `AbortController` (not `AbortSignal`) constructor object off
    /// the fixture's global — distinct from [`sig_ctor`].
    fn sig_ctor_of(fx: &Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("AbortController"))
            .expect("global has AbortController")
            .value
    }

    // -----------------------------------------------------------------------
    // AbortSignal.any() — driven through a real VM because
    // `for_each_element` needs an active interpreter.
    // -----------------------------------------------------------------------
    mod any {
        use super::*;
        use crate::vm::Vm;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct Fx {
            vm: Vm,
            #[allow(dead_code)]
            doc: Rc<RefCell<bowser_dom::Document>>,
        }

        fn setup() -> Fx {
            let mut vm = Vm::new();
            let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
            let doc = Rc::new(RefCell::new(doc));
            let base = bowser_url::parse("http://example.com/", None).unwrap();
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install page web apis");
            Fx { vm, doc }
        }

        fn ev(fx: &mut Fx, src: &str) -> String {
            match fx.vm.eval(src).expect("eval") {
                Value::Str(s) => s.as_wtf8().to_string(),
                v => panic!("expected string from {src:?}, got {v:?}"),
            }
        }

        #[test]
        fn any_installed_as_static_with_arity_one() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    "[typeof AbortSignal.any, AbortSignal.any.length].join('|')"
                ),
                "function|1"
            );
        }

        #[test]
        fn any_live_source_propagates_abort_reason() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    globalThis.src = new AbortController();
                    globalThis.composite = AbortSignal.any([src.signal]);
                    const before = composite.aborted;
                    src.abort('why');
                    [before, composite.aborted, composite.reason].join('|');
                    "#
                ),
                "false|true|why"
            );
        }

        #[test]
        fn any_already_aborted_source_aborts_synchronously() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const c = new AbortController();
                    c.abort('early');
                    const s = AbortSignal.any([c.signal]);
                    [s.aborted, s.reason].join('|');
                    "#
                ),
                "true|early"
            );
        }

        #[test]
        fn any_first_abort_wins() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    globalThis.a = new AbortController();
                    globalThis.b = new AbortController();
                    globalThis.composite = AbortSignal.any([a.signal, b.signal]);
                    b.abort('first');
                    a.abort('second');
                    composite.reason;
                    "#
                ),
                "first"
            );
        }

        #[test]
        fn any_empty_iterable_never_aborts() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    "AbortSignal.any([]).aborted === false ? 'ok' : 'bad'"
                ),
                "ok"
            );
        }

        #[test]
        fn any_accepts_a_set_iterable() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const c = new AbortController();
                    const s = AbortSignal.any(new Set([c.signal]));
                    c.abort('set');
                    [s.aborted, s.reason].join('|');
                    "#
                ),
                "true|set"
            );
        }

        #[test]
        fn any_composite_is_an_abort_signal() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    "AbortSignal.any([]) instanceof AbortSignal ? 'ok' : 'bad'"
                ),
                "ok"
            );
        }

        #[test]
        fn any_rejects_non_signal_element() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const r = (() => {
                        try { AbortSignal.any([{}]); return 'no-throw'; }
                        catch (e) { return e instanceof TypeError ? 'TypeError' : 'wrong'; }
                    })();
                    r;
                    "#
                ),
                "TypeError"
            );
        }

        #[test]
        fn any_composite_can_feed_another_any() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const c = new AbortController();
                    const inner = AbortSignal.any([c.signal]);
                    const outer = AbortSignal.any([inner]);
                    c.abort('chain');
                    [inner.aborted, outer.aborted, outer.reason].join('|');
                    "#
                ),
                "true|true|chain"
            );
        }

        #[test]
        fn any_fires_composite_abort_listeners() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    globalThis.hits = [];
                    const c = new AbortController();
                    const s = AbortSignal.any([c.signal]);
                    s.addEventListener('abort', () => hits.push('fired'));
                    c.abort('listener');
                    hits.length === 1 && s.aborted ? 'ok' : 'bad';
                    "#
                ),
                "ok"
            );
        }

        #[test]
        fn any_repeated_source_creates_independent_composites() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const c = new AbortController();
                    const s1 = AbortSignal.any([c.signal]);
                    const s2 = AbortSignal.any([c.signal]);
                    c.abort('both');
                    [s1.aborted, s2.aborted, s1 === s2].join('|');
                    "#
                ),
                "true|true|false"
            );
        }

        #[test]
        fn any_composite_does_not_abort_its_source() {
            let mut fx = setup();
            assert_eq!(
                ev(
                    &mut fx,
                    r#"
                    const c = new AbortController();
                    const s = AbortSignal.any([c.signal]);
                    c.abort('one-way');
                    c.signal.aborted && s.aborted ? 'ok' : 'bad';
                    "#
                ),
                "ok"
            );
        }
    }

    // --- AbortSignal.abort() ------------------------------------------------

    #[test]
    fn abort_signal_abort_static_shape_and_default_reason() {
        let mut fx = setup();
        let ctor = sig_ctor(&fx);
        let abort_fn = fx
            .heap
            .get_property(obj_of(ctor), Wtf8::from_str("abort"))
            .unwrap()
            .value;
        let Value::Object(f) = abort_fn else {
            panic!("abort is not a function")
        };
        assert_eq!(
            fx.heap
                .get_property(f, Wtf8::from_str("name"))
                .map(|p| p.value),
            Some(Value::Str(fx.heap.alloc_str("abort").unwrap()))
        );
        assert_eq!(
            fx.heap
                .get_property(f, Wtf8::from_str("length"))
                .map(|p| p.value),
            Some(Value::Int(0))
        );

        // Drive the native with the ctor as receiver (the page spelling).
        let v = n_abort_signal_abort(&mut fx.heap, ctor, &[]).unwrap();
        let s = obj_of(v);
        assert_eq!(read_bool(&fx.heap, s, SIG_ABORTED_KEY), Some(true));
        let reason = fx
            .heap
            .get_property(s, Wtf8::from_str(SIG_REASON_KEY))
            .unwrap()
            .value;
        let Value::Object(r) = reason else {
            panic!("default reason is not an object")
        };
        for (key, want) in [
            ("name", Value::Str(fx.heap.alloc_str("AbortError").unwrap())),
            (
                "message",
                Value::Str(
                    fx.heap
                        .alloc_str("signal is aborted without reason")
                        .unwrap(),
                ),
            ),
            ("code", Value::Int(20)),
        ] {
            assert_eq!(
                fx.heap
                    .get_property(r, Wtf8::from_str(key))
                    .map(|p| p.value),
                Some(want)
            );
        }
        assert_ne!(s, obj_of(ctor), "static abort mints a fresh signal");
    }

    #[test]
    fn abort_signal_abort_preserves_explicit_reason_kinds() {
        let mut fx = setup();
        let ctor = sig_ctor(&fx);
        for reason in [
            Value::Str(fx.heap.alloc_str("why").unwrap()),
            Value::Int(7),
            Value::Bool(false),
            Value::Undefined,
        ] {
            let v = n_abort_signal_abort(&mut fx.heap, ctor, &[reason]).unwrap();
            let s = obj_of(v);
            assert_eq!(read_bool(&fx.heap, s, SIG_ABORTED_KEY), Some(true));
            if reason.is_undefined() {
                let r = fx
                    .heap
                    .get_property(s, Wtf8::from_str(SIG_REASON_KEY))
                    .unwrap()
                    .value;
                assert!(matches!(r, Value::Object(_)), "default reason object");
            } else {
                assert_eq!(
                    fx.heap
                        .get_property(s, Wtf8::from_str(SIG_REASON_KEY))
                        .map(|p| p.value),
                    Some(reason)
                );
            }
        }
    }

    #[test]
    fn abort_signal_abort_fresh_signal_has_no_page_listeners() {
        let mut fx = setup();
        let ctor = sig_ctor(&fx);
        let sig = n_abort_signal_abort(&mut fx.heap, ctor, &[]).unwrap();
        assert_eq!(fired_funcs(&fx).len(), 0, "no listeners on a fresh signal");
        // A second static abort is another independent signal, not a
        // re-abort of the first (and does not re-fire anything).
        let _second = n_abort_signal_abort(&mut fx.heap, ctor, &[]).unwrap();
        assert_eq!(fired_funcs(&fx).len(), 0);
        assert_eq!(
            read_bool(&fx.heap, obj_of(sig), SIG_ABORTED_KEY),
            Some(true)
        );
    }

    #[test]
    fn abort_signal_abort_rejects_foreign_receiver() {
        let mut fx = setup();
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = n_abort_signal_abort(&mut fx.heap, Value::Object(foreign), &[]).unwrap_err();
        assert!(format!("{err:?}").contains("invalid receiver"));
    }
}
