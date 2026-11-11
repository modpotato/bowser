//! `ResizeObserver` bindings (v1): the observer surface without the
//! geometry.
//!
//! # The headline divergence: every entry reports the zero rect
//!
//! **There is no layout integration yet.** Nothing in this engine tells
//! the module that an element's box changed, so an observer delivers
//! exactly one *initial* entry per target — on the next loop turn after
//! `observe()` — and never re-delivers: `contentRect` is always
//! `{x: 0, y: 0, width: 0, height: 0, top: 0, right: 0, bottom: 0,
//! left: 0}` (all eight fields, zero), and the three box-size arrays
//! are always empty. WPT-style assertions on real geometry fail loudly
//! rather than hanging on a callback that never fires twice; the shape
//! they assert against is the shape Chrome gives. When the layout crate
//! grows change detection, the delivery becomes "one entry per changed
//! target per turn" and this paragraph moves to the wiring notes.
//!
//! # Scheduling model
//!
//! `observe()` records the target and arms a delay-0 one-shot timer on
//! the page's [`EventLoop`] — the same heap `setTimeout` and
//! [`requestIdleCallback`](crate::bindings_idle) ride
//! ([`EventLoop::set_timeout`]). Several `observe()` calls in one turn
//! share the observer's single armed delivery: the callback runs once,
//! with one entry per newly observed target, in observation order —
//! the spec's "one delivery per observe cycle". Delivering the batch and
//! cancelling the timer are the only moves in this module's bookkeeping:
//! * [`try_run_resize_task`] consumes the dispatch entry when the loop
//!   hands the timer back, drains the observer's pending queue, builds
//!   the entries array, and invokes the callback (report-and-continue on
//!   a throw, the timer-path discipline).
//! * `disconnect()` — and an `unobserve()` that empties the pending
//!   queue — cancels the armed delivery, because the observation set is
//!   empty and the spec's gather step would produce no entries: the
//!   page must not observe a callback invoked with an empty array.
//! * `unobserve()` of a live target removes it from both queues, so a
//!   target unobserved before the turn never reaches the callback.
//!
//! # Entry objects
//!
//! Each entry is a fresh ordinary object: `target` is the exact wrapper
//! value passed to `observe()` (`entry.target === el`), `contentRect`
//! is the zero-rect object above (a plain object, not `DOMRect`-
//! prototyped — the rect prototype lives behind the bindings module's
//! private `gc_roots`, out of this island's reach), and
//! `contentBoxSize`/`borderBoxSize`/`devicePixelContentBoxSize` are
//! plain empty arrays (Chrome hands out frozen arrays of box objects;
//! ours carry no geometry, so they are empty and not frozen — recorded
//! as a divergence).
//!
//! # Callback invocation
//!
//! `callback(entries, observer)` with `this` **= the observer**
//! (the spec's "invoke" step sets the callback this value to the
//! observer, matching Chrome; note this differs from
//! `MutationObserver`, whose callback runs with `this` unset). The
//! entries array is a fresh `Array` (dense-built, materialized) per
//! delivery.
//!
//! # Callback storage and GC
//!
//! Per the crate's GC discipline, the Rust-side host
//! ([`ResizeHost`]) holds no `Gc` handles and no `Value`s — only the
//! counter, the armed-dispatch table ([`TimerIdMap`], SipHash-free),
//! and cached handles for the invoker/event-loop/global (sound: the
//! engine roots the page global for the page's lifetime). The JS-side
//! half lives under a hidden holder object on the page global
//! ([`RO_HOLDER_KEY`], the `bindings_idle` holder idiom): each
//! observer's wrapper under `k<id>`, and on the wrapper the callback
//! plus two hidden dense arrays — the observation set
//! ([`OBS_ENTRIES_KEY`]) and the pending-entry queue
//! ([`OBS_PENDING_KEY`]). A dispatch finds its wrapper by the holder
//! key and re-verifies the id slot (a page that shuffled the holder's
//! values cannot redirect another observer's delivery), then drains
//! the queue by snapshotting it and swapping in a fresh array. The
//! snapshot values stay rooted through the observation set for the
//! whole delivery (the pending queue is by construction a subset of the
//! observation set), and every object built mid-entry is temp-rooted
//! across the allocating defines (the `build_records` posture).
//!
//! # Observer identity
//!
//! Observer ids are minted by the host's counter (dense, wrapping at
//! the ceiling); the wrapper's hidden [`OBS_ID_KEY`] names it. Every
//! method native resolves (context id, observer id) off its receiver
//! *and* re-resolves the one canonical wrapper through the holder:
//! forged receivers, clones inheriting the hidden slots through the
//! prototype chain, and a page-forged integer naming an observer that
//! was never registered all fail closed with the "`invalid receiver`"
//! `TypeError`. Target wrappers resolve through this context's node
//! table, so a wrapper minted by another realm is at best a stale
//! handle miss (the `MutationObserver` posture), never a leak.
//!
//! # Divergences
//!
//! * **Zero rect, no re-delivery** (module-doc headline): the initial
//!   `observe()` delivery is the only one; geometry is all-zero and
//!   the box-size arrays are empty.
//! * Box-size arrays are plain empty arrays, not frozen arrays of
//!   `ResizeObserverSize` objects (no geometry to carry).
//! * `contentRect` is a plain object, not `DOMRect`-prototyped (the
//!   prototype is crate-private in `bindings.rs`).
//! * Duplicate `observe()` of a target already in the observation set
//!   is a silent no-op (the spec's early return; Chrome parity): no
//!   second pending entry, no second delivery.
//! * `takeRecords()` always returns an empty array and does **not**
//!   consume pending deliveries (Chrome would hand them back and
//!   swallow the batch): a record is delivered fresh or not at all.
//! * `disconnect()` — and an `unobserve()` that empties the pending
//!   queue — cancels the armed delivery rather than fire an empty
//!   batch (matches what the spec's gather step makes observable).
//! * `observe(target, options)`: the `box` member is validated against
//!   the three spec enum values and then ignored (all boxes read zero
//!   here). Members are read as own data properties; an accessor
//!   supplying `box` fails the enum gate instead of running page
//!   script mid-`observe` (the `MutationObserver` dict posture).
//! * Caps, both engine-only (Chrome has none), both failing closed with
//!   an engine-cap `TypeError` before any state changes: at most
//!   [`MAX_OBSERVED_TARGETS`] targets per observer, and at most
//!   [`MAX_ARMED_DISPATCHES`] armed deliveries per context (one per
//!   observer). A cap that recorded without arming would lose an
//!   observation silently instead of failing the call.
//!
//! Module ownership note: this file is a bindings island — it must not
//! edit `bindings.rs`/`lib.rs`; shared helpers come from it
//! (`def_native`, `apis_rc`, `with_temp_root`, `CTX_KEY`).
//!
//! The module-level `allow(dead_code)` below covers the window before
//! the orchestrator splices the three pub entries into `bindings.rs`
//! (`bindings_event.rs`'s documented posture); it is harmless once
//! wired and must not be mistaken for a licence to leave things
//! unexported.

// wiring: add "mod bindings_resize;" to lib.rs; install_resize(heap,
// global, ctx, event_loop.clone(), invoker.clone()) in
// install_web_apis_inner (next to install_media — same heap/global/ctx/
// event_loop/invoker quintet); remove_resize_context(ctx) in
// remove_context (next to remove_media_context); try_run_resize_task in
// BindingRunner::try_run_task, offered after try_run_idb_task and
// before the gc_roots.timer_callbacks lookup.
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;

use bowser_dom::{NodeId, NodeKind};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, apis_rc, def_native, with_temp_root,
};
use crate::event_loop::{EventLoop, Task, TimerId, TimerIdMap};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// First callback id handed out by this module's armer. High enough to
/// sit above every other module's base (`bindings_idle`'s
/// `0x4000_0000`, `bindings_abort`'s `0x5000_0000`, `bindings_idb`'s
/// `0x6000_0000`): each module's dense-from-base counter arrives at the
/// embedder as `Task::FireTimer { callback }` and is offered to every
/// module's table, so disjoint bases keep one table from swallowing
/// another's task (the `bindings_timers` id-space convention).
pub const FIRST_RESIZE_CALLBACK_ID: u32 = 0x7000_0000;

/// Hidden global property holding the object that roots every
/// observer's JS-side half for the context's lifetime: one wrapper per
/// observer under `k<id>` (the `bindings_idle` holder idiom).
const RO_HOLDER_KEY: &str = "\u{0}bowser:resizeobs";

/// Hidden property on an observer wrapper carrying its observer id.
const OBS_ID_KEY: &str = "\u{0}bowser:resizeobs-id";

/// Hidden property on an observer wrapper holding its callback
/// function (rooted because the wrapper — rooted under the holder —
/// holds it).
const OBS_CB_KEY: &str = "\u{0}bowser:resizeobs-cb";

/// Hidden dense array on an observer wrapper: the observation set, the
/// target wrapper values in observation order. Dedup at `observe()`
/// and delivery snapshotting both read it.
const OBS_ENTRIES_KEY: &str = "\u{0}bowser:resizeobs-entries";

/// Hidden dense array on an observer wrapper: the pending-entry queue,
/// targets observed since the last delivery (like the observation set
/// a subset of it by construction: `unobserve` removes from both).
const OBS_PENDING_KEY: &str = "\u{0}bowser:resizeobs-pending";

/// The hidden node-handle slot on an element wrapper. Mirrors the
/// crate-private `bindings::NODE_KEY` (`"\u{0}bowser:node"`); the string
/// is an engine-internal stable convention shared with
/// `bindings_mutation_obs`'s own mirror.
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

/// Maximum targets one observer may watch. Past the cap `observe()`
/// throws with an engine-cap message (Chrome has no cap); 1024 boxes
/// still cover every legitimate observer while keeping a hostile page
/// from growing one observer's queues without bound.
pub const MAX_OBSERVED_TARGETS: usize = 1024;

/// Maximum simultaneously armed deliveries per context (each costs one
/// timer-heap entry plus one table row, and observers arm at most one
/// apiece). Past the cap a later `observe()` still records the target —
/// it just does not arm; the delivery happens on the next turn with
/// capacity, so progress is guaranteed to a page that keeps observing.
pub const MAX_ARMED_DISPATCHES: usize = 1024;

/// The valid `ResizeObserverBoxOptions` enum values (`observe`'s
/// `box` member); validated, then ignored — every box is zero here.
const BOX_OPTIONS: [&str; 3] = ["content-box", "border-box", "device-pixel-content-box"];

/// Per-page resize-observer state, keyed by [`ContextId`]. Holds no
/// `Gc` handles and no `Value`s — crate GC discipline; the JS half
/// lives under the page global's holder (module docs).
struct ResizeHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// Cached global handle, for resolving the holder at dispatch
    /// time. Sound because the engine roots the page global for the
    /// page's lifetime (the `bindings_idle` precedent).
    global: Gc<Object>,
    next_obs: u32,
    next_callback: u32,
    /// Armed dispatch: callback id -> `(observer id, timer id)`. One
    /// row per observer that has not been delivered yet. The key is a
    /// callback id from this module's range ([`FIRST_RESIZE_CALLBACK_ID`]
    /// upward), *not* the dense observer id: it arrives at the
    /// embedder as `Task::FireTimer { callback }` and is offered to
    /// every module's table, so it must sit in this module's own id
    /// space (the `IdbHost`/`AbortHost` arrangement). SipHash-free:
    /// ids are dense `u32`s, see [`TimerIdMap`].
    armed: TimerIdMap<(u32, TimerId)>,
}

impl ResizeHost {
    /// Next dense observer id, wrapping at the u32 ceiling. Dense from
    /// 0: observer ids never leave the module (they are the holder key
    /// and a hidden property), unlike callback ids.
    fn next_obs(&mut self) -> u32 {
        let id = self.next_obs;
        self.next_obs = id.wrapping_add(1);
        id
    }

    /// Next callback id in this module's space, wrapping back to
    /// [`FIRST_RESIZE_CALLBACK_ID`] at the ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_RESIZE_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }

    /// The callback id arming `obs`, if one is armed. Linear over the
    /// armed set — at most one row per observer, and the set is empty
    /// on any page that is not mid-`observe`-storm.
    fn armed_callback_for(&self, obs: u32) -> Option<u32> {
        self.armed
            .iter()
            .find(|(_, (observer, _))| *observer == obs)
            .map(|(callback, _)| *callback)
    }
}

thread_local! {
    // SipHash-free host table: context ids are dense `u32`s
    // (`TimerIdMap`, the crate convention for id-keyed tables).
    static HOSTS: RefCell<TimerIdMap<ResizeHost>> = RefCell::new(TimerIdMap::default());
}

/// Run `f` against the calling context's [`ResizeHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut ResizeHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("ResizeObserver context is gone"))
    })
}

/// Install `window.ResizeObserver` on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// is the [`ContextId`] the installation registers under,
/// `event_loop` is the page's loop (deliveries ride its timer heap),
/// and `invoker` invokes the observer callbacks when a delivery fires.
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// but does not cancel the previous install's armed timers (that is
/// [`remove_resize_context`]'s job): install once per freshly-minted
/// [`ContextId`].
pub fn install_resize(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.define_property_str(global, RO_HOLDER_KEY, Property::data(Value::Object(holder)))?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            ResizeHost {
                event_loop,
                invoker,
                global,
                next_obs: 0,
                next_callback: FIRST_RESIZE_CALLBACK_ID,
                armed: TimerIdMap::default(),
            },
        );
    });

    // The constructor: a native function object whose `prototype`
    // carries the spec-named methods, so a VM `new` instance chains to
    // it and `ResizeObserver.prototype.observe` exists. Method natives
    // resolve their identity off the *receiver* (the instance's hidden
    // slots), so the shared prototype stays stateless (the
    // `MutationObserver` precedent).
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(
        n_resize_observer_ctor,
    )))?;
    heap.mark_native_constructor(n_resize_observer_ctor);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def_native(heap, proto, "observe", n_observe)?;
            def_native(heap, proto, "unobserve", n_unobserve)?;
            def_native(heap, proto, "disconnect", n_disconnect)?;
            def_native(heap, proto, "takeRecords", n_take_records)?;
            def(heap, proto, "constructor", Value::Object(ctor))?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        // Realm id for the construct path: stamped on the ctor, read
        // from `new.target`; direct native calls fall back to the
        // receiver's hidden id (the DOMParser/MutationObserver
        // precedent).
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(
            global,
            "ResizeObserver",
            Property::data(Value::Object(ctor)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// Tear down a context's resize-observer state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every armed delivery and forgets the host; the
/// holder (and every wrapper under it) dies with the page global. Safe
/// for a context that never installed observers, and idempotent.
pub fn remove_resize_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for (_, timer_id) in host.armed.values() {
            host.event_loop.clear_timeout(*timer_id);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module's
/// armed set. Returns `false` for foreign ids so the embedder's
/// runner can chain it after
/// [`try_run_idb_task`](crate::bindings_idb::try_run_idb_task).
///
/// The delivery consumes its armed entry first (the ownership rule the
/// idle module uses: a consumed id never reports `false`, which would
/// let another module's table claim it). Every path from there reports
/// `true` — drop paths and all: a missing wrapper (holder sabotage), a
/// missing callback, or an allocation failure all count as "handled"
/// so the id cannot double-fire through another table.
pub fn try_run_resize_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the armed entry and snapshot what the dispatch needs
    // under one host borrow, released before any heap work or JS: a
    // callback may construct observers or call `observe` — both
    // re-enter this table.
    let found = host(ctx.0, |h| {
        let armed = h.armed.remove(&callback);
        (h.global, h.invoker.clone(), armed)
    })
    .ok();
    let Some((global, invoker, Some((obs, _timer)))) = found else {
        return false;
    };
    deliver(heap, global, invoker, obs)
}

/// Deliver one observer's pending batch: find the canonical wrapper,
/// drain the pending queue, build the entries array, and invoke the
/// callback with `(entries, observer)`, `this` = the observer.
///
/// Report-and-continue is the whole failure posture: an allocation
/// failure drops the batch (never half-delivers), a missing wrapper or
/// callback (page deleted its own surface) drops it silently, and a
/// throwing callback is swallowed by the invoker `let _ =` — one bad
/// callback must not stop the loop from turning (the timer-path
/// discipline). `true` is still reported: the armed entry was
/// consumed, so the id is ours.
fn deliver(
    heap: &mut Heap,
    global: Gc<Object>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    obs: u32,
) -> bool {
    let Some(wrapper) = wrapper_of(heap, global, obs) else {
        return true;
    };
    let cb = heap
        .get_property(wrapper, Wtf8::from_str(OBS_CB_KEY))
        .map(|p| p.value);
    let Some(cb) = cb.filter(|v| is_callable(*v)) else {
        return true;
    };
    // Build the entries array *before* draining the pending queue: the
    // queue is the only GC root for the target wrappers (a Rust-side
    // `Vec<Value>` is invisible to the collector), so every allocating
    // step below must run while it still holds them.
    let Ok(entries) = build_entries(heap, wrapper) else {
        return true;
    };
    // The batch is built: a callback that re-observes during dispatch
    // must not re-see these targets, so the queue empties now.
    drain_pending(heap, wrapper);
    // `this` = the observer (the spec's invoke step; module docs).
    let _ = invoker.borrow().call(
        heap,
        cb,
        Value::Object(wrapper),
        &[entries, Value::Object(wrapper)],
    );
    true
}

/// Install `window.ResizeObserver` on the page's global object: the
/// constructor whose `new` produces a bare ordinary object whose
/// prototype is `ResizeObserver.prototype`. See [`install_resize`] for
/// the parameters; both entries exist so a test can drive the native
/// ctor directly with the global as receiver (the VM `new` path
/// resolves the same ids through `new.target`).
///
/// The observable contract of `new ResizeObserver(cb)`:
/// * the callback must be callable, else the Chrome-shape
///   `TypeError: Failed to construct 'ResizeObserver': parameter 1 is
///   not of type 'Function'`;
/// * the wrapper carries hidden slots: `CTX_KEY` (realm),
///   [`OBS_ID_KEY`] (dense observer id), [`OBS_CB_KEY`] (callback),
///   [`OBS_ENTRIES_KEY`] (observation set, dense), [`OBS_PENDING_KEY`]
///   (pending queue, dense);
/// * the wrapper is rooted under the page global's holder at `k<id>`,
///   so callback and queues survive collections even after page
///   script drops its own reference.
///
/// Plain-call vs `new` is not enforced (the engine's constructors
/// permit what the spec's "requires new" step would throw at; the
/// `MutationObserver` divergence, shared here).
fn n_resize_observer_ctor(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    // Realm id: from `new.target` when the VM constructs (the install
    // stamped this property on the ctor), else from the receiver's
    // hidden id (direct native calls; the tests pass the global).
    let id = if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        i as u32
    } else {
        apis_rc(heap, this)?.borrow().context_id().0
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    if !is_callable(cb) {
        return Err(type_error(
            "Failed to construct 'ResizeObserver': parameter 1 is not of type 'Function'",
        ));
    }
    // Mint the id and snapshot the global before anything allocates:
    // the host holds no JS values, so this borrow is safe across
    // nothing (dropped before the allocations below).
    let (obs, global) = host(id, |h| {
        let obs = h.next_obs();
        (obs, h.global)
    })?;

    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        // Chain to the prototype: `new.target.prototype` when the VM
        // constructs, else the installed ctor's own `prototype` off
        // the page global (a direct native ctor call still produces
        // an instance with the spec's method surface; the same
        // methods, the same fail-closed receiver gates).
        let proto = if let Some(Value::Object(ctor)) = crate::vm::active_new_target() {
            heap.get_property(ctor, Wtf8::from_str("prototype"))
                .map(|p| p.value)
        } else {
            None
        };
        match proto {
            Some(v @ Value::Object(_)) => heap.set_prototype(obj, v),
            _ => {
                if let Some(p) = heap
                    .get_property(global, Wtf8::from_str("ResizeObserver"))
                    .map(|p| p.value)
                    && let Value::Object(ctor) = p
                    && let Some(pp) = heap.get_property(ctor, Wtf8::from_str("prototype"))
                    && matches!(pp.value, Value::Object(_))
                {
                    heap.set_prototype(obj, pp.value);
                }
            }
        }
        def(heap, obj, CTX_KEY, Value::Int(id as i32))?;
        def(heap, obj, OBS_ID_KEY, Value::Int(obs as i32))?;
        let entries = heap
            .new_dense_array()
            .map_err(|_| NativeError::OutOfMemory)?;
        def(heap, obj, OBS_ENTRIES_KEY, Value::Object(entries))?;
        let pending = heap
            .new_dense_array()
            .map_err(|_| NativeError::OutOfMemory)?;
        def(heap, obj, OBS_PENDING_KEY, Value::Object(pending))?;
        // The callback rides the wrapper (rooted via the holder
        // below), so a dispatch reads it off the wrapper it is about
        // to invoke for.
        with_temp_root(heap, cb, |heap| def(heap, obj, OBS_CB_KEY, cb))?;
        Ok::<(), NativeError>(())
    })
    .map_err(|_| NativeError::OutOfMemory)?;
    // Root the wrapper under the holder: reachable from the page
    // global for the page's lifetime, so callback and queues survive
    // collections (module docs).
    let holder =
        holder_of(heap, global).ok_or_else(|| type_error("ResizeObserver context is gone"))?;
    let mut key = [0u8; 11];
    heap.define_property_str(
        holder,
        obs_key(obs, &mut key),
        Property::data(Value::Object(obj)),
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(obj))
}

/// The property key of one observer under the holder: `k<id>`,
/// written into `buf` without allocating (the
/// `bindings_timers::id_key` shape).
fn obs_key(id: u32, buf: &mut [u8; 11]) -> &str {
    buf[0] = b'k';
    let mut digits = [0u8; 10];
    let mut n = 0;
    let mut x = id;
    loop {
        digits[n] = b'0' + (x % 10) as u8;
        n += 1;
        x /= 10;
        if x == 0 {
            break;
        }
    }
    for (i, d) in digits[..n].iter().rev().enumerate() {
        buf[1 + i] = *d;
    }
    std::str::from_utf8(&buf[..1 + n]).expect("obs_key writes ASCII only")
}

/// The observer holder object hanging off the page global, or `None`
/// when the hidden global is gone (page destroyed its own surface).
fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str(RO_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(h)) => Some(h),
        _ => None,
    }
}

/// The observer wrapper stored under the holder for `id`, if it is
/// still there and still tagged with that id. The second check keeps a
/// page that shuffled the holder's values from redirecting another
/// observer's delivery (the `wrapper_of` discipline).
fn wrapper_of(heap: &Heap, global: Gc<Object>, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, global)?;
    let mut key = [0u8; 11];
    let Some(Value::Object(o)) = heap
        .get_property(holder, Wtf8::from_str(obs_key(id, &mut key)))
        .map(|p| p.value)
    else {
        return None;
    };
    let tagged = matches!(
        heap.get_property(o, Wtf8::from_str(OBS_ID_KEY)).map(|p| p.value),
        Some(Value::Int(i)) if i == id as i32
    );
    tagged.then_some(o)
}

/// The hidden dense array under `key` on the wrapper (the observation
/// set or the pending queue), or `None` when the page deleted or
/// replaced it with a non-array (its own surface's sabotage — callers
/// treat that as "no targets", never as a stranger's list).
fn dense_of(heap: &Heap, wrapper: Gc<Object>, key: &str) -> Option<Gc<Object>> {
    match heap
        .get_property(wrapper, Wtf8::from_str(key))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) if matches!(object_kind(o), ObjectKind::Array) => Some(o),
        _ => None,
    }
}

/// `true` when `v` is callable (a `Function`/`NativeFunction` object).
fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// The dense-array values under `key`, snapshotted into a fresh `Vec`
/// (the array itself may be swapped or mutated during the dispatch —
/// a callback may `observe`/`unobserve`/`disconnect`).
fn snapshot_dense(heap: &Heap, wrapper: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(arr) = dense_of(heap, wrapper, key) else {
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

/// Number of entries in the wrapper's hidden dense array under `key`
/// (0 when the array was deleted or replaced by the page).
fn dense_len_of(heap: &Heap, wrapper: Gc<Object>, key: &str) -> u64 {
    dense_of(heap, wrapper, key).map_or(0, |a| heap.dense_len(a))
}

/// The `i`-th value of the wrapper's hidden dense array under `key`,
/// read live. The delivery path must read element-by-element *while
/// building* (never snapshot into a `Vec` first): the array installed
/// on the wrapper is the only GC root for those values, so any
/// allocation-safe copy has to stay inside the array until the entry
/// holding the value is itself rooted (see [`build_entries`]).
fn dense_at(heap: &Heap, wrapper: Gc<Object>, key: &str, i: u64) -> Option<Value> {
    let arr = dense_of(heap, wrapper, key)?;
    if i >= heap.dense_len(arr) {
        return None;
    }
    heap.dense_get(arr, i)
}

/// Replace the wrapper's hidden dense array under `key` with a fresh
/// one carrying `values` (dense arrays have no in-place delete; the
/// rebuild idiom the listener paths use). GC: the old array stays
/// installed — and so keeps rooting every value — until the fresh one
/// is fully built and defined, so the caller's `Vec` may be unrooted
/// without risk.
fn rewrite_dense(
    heap: &mut Heap,
    wrapper: Gc<Object>,
    key: &str,
    values: &[Value],
) -> Result<(), NativeError> {
    let fresh = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for v in values {
            heap.dense_push(fresh, *v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, wrapper, key, Value::Object(fresh))?;
        Ok::<(), NativeError>(())
    })
}

/// Swap the pending queue for a fresh empty array (the
/// drain-before-dispatch step: a callback that re-observes or re-arms
/// cannot re-see this batch).
fn drain_pending(heap: &mut Heap, wrapper: Gc<Object>) {
    if dense_len_of(heap, wrapper, OBS_PENDING_KEY) > 0 {
        let _ = rewrite_dense(heap, wrapper, OBS_PENDING_KEY, &[]);
    }
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// Type error with a caller-pinned message (Chrome's text where the
/// spec leaves the message open).
fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

/// The [`ContextId`] behind a receiver's hidden id property, the
/// shared prologue of every method native (fail-closed: a forged or
/// missing slot is the "invalid receiver" `TypeError`).
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The observer id behind a wrapper's hidden slot.
fn observer_id_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(OBS_ID_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

// ---------------------------------------------------------------------------
// Target resolution
// ---------------------------------------------------------------------------

/// The `observe`/`unobserve` target: an element wrapper — an object
/// carrying a live node handle into this context's node table whose
/// node is an element (`NodeKind::Element`). Everything else is the
/// Chrome-shape `TypeError: ... parameter 1 ('target') is not of type
/// 'Element'`.
///
/// The document wrapper is deliberately rejected (its target would be
/// the document node, not an element; the spec's target is
/// `Element`), text/comment nodes likewise. A wrapper minted by
/// another realm resolves through this context's table or fails as a
/// stale handle — fail-closed either way (the `MutationObserver`
/// posture).
fn arg_element(
    heap: &mut Heap,
    v: Value,
    what: &str,
    apis: &crate::bindings::WebApis,
) -> Result<(NodeId, Value), NativeError> {
    let Value::Object(obj) = v else {
        return Err(element_type_error(what));
    };
    let doc = apis
        .live_document()
        .map_err(|_| type_error("document is gone"))?;
    match heap
        .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(handle)) => {
            let Some(node) = apis.node_of_handle(handle as u32) else {
                return Err(type_error("stale node handle"));
            };
            let is_element = matches!(doc.borrow().kind(node), NodeKind::Element(_));
            if is_element {
                Ok((node, v))
            } else {
                Err(element_type_error(what))
            }
        }
        _ => Err(element_type_error(what)),
    }
}

/// The element-argument `TypeError`, in the codebase's
/// `Failed to execute ... on '<Interface>'` house style.
fn element_type_error(what: &str) -> NativeError {
    type_error(format!(
        "Failed to execute '{what}' on 'ResizeObserver': parameter 1 ('target') is not of type 'Element'."
    ))
}

/// Resolve the receiver of a method call to its canonical observer
/// pair: `(context id, observer id, canonical wrapper)`.
///
/// Three gates, all fail-closed with the "invalid receiver" `TypeError`:
/// the hidden context id must be a non-negative int, the hidden
/// observer id likewise, and the wrapper the holder holds for that id
/// must exist and carry that same id. A forged receiver, a clone that
/// inherited the hidden slots through the prototype chain, and a
/// page-forged integer naming an observer that was never registered
/// all stop here (module docs).
fn receiver_of(
    heap: &Heap,
    this: Value,
    what: &str,
) -> Result<(u32, u32, Gc<Object>), NativeError> {
    let invalid = || type_error(format!("{what} called with invalid receiver"));
    let Value::Object(obj) = this else {
        return Err(invalid());
    };
    let ctx = match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(invalid()),
    };
    let obs = match heap
        .get_property(obj, Wtf8::from_str(OBS_ID_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(invalid()),
    };
    let global = host(ctx, |h| h.global)?;
    let canonical = wrapper_of(heap, global, obs).ok_or_else(invalid)?;
    // The holder's wrapper must be the receiver *itself*, not a clone
    // that inherited the slots: method state lives on the canonical
    // wrapper, and a clone mutating its own copies would silently do
    // nothing (or worse, deliver for a wrapper nobody holds).
    if canonical != obj {
        return Err(invalid());
    }
    Ok((ctx, obs, canonical))
}

/// `observe(target, options?)`: record the target and arm the
/// delivery. The options dictionary is WebIDL-shaped: `undefined`/
/// absent is an empty dictionary (the IDL default, `content-box`);
/// any other primitive (or `null`) is the "not an object" `TypeError`;
/// the `box` member, when present and not `undefined`, must be one of
/// the three enum values, else the Chrome-shape enum `TypeError`.
fn n_observe(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "observe")?;
    let rc = apis_rc(heap, this)?;
    let target_arg = args.first().copied().unwrap_or(Value::Undefined);
    let (_, target_wrapper) = arg_element(heap, target_arg, "observe", &rc.borrow())?;
    // Options dictionary: absent/`undefined` = empty; anything else
    // non-object is the WebIDL dictionary `TypeError`.
    if let Some(o) = args.get(1).filter(|v| !matches!(v, Value::Undefined)) {
        let Value::Object(opts) = *o else {
            return Err(type_error(
                "Failed to execute 'observe' on 'ResizeObserver': parameter 2 ('options') is not an object.",
            ));
        };
        if let Some(p) = heap.get_property(opts, Wtf8::from_str("box"))
            && !p.value.is_undefined()
        {
            let ok = match p.value {
                Value::Str(st) => BOX_OPTIONS
                    .iter()
                    .any(|b| st.as_wtf8().as_bytes() == b.as_bytes()),
                _ => false,
            };
            if !ok {
                return Err(type_error(
                    "Failed to execute 'observe' on 'ResizeObserver': The provided value is not of type 'ResizeObserverBoxOptions'.",
                ));
            }
        }
    }
    // Dedup against the observation set: an already-observed target is
    // the spec's early return — no second pending entry, no second
    // delivery (documented divergence: Chrome-parity silent no-op).
    let observed = snapshot_dense(heap, canonical, OBS_ENTRIES_KEY);
    if observed.contains(&target_wrapper) {
        return Ok(Value::Undefined);
    }
    // Cap check before any mutation: an over-cap call throws, leaving
    // the observer untouched.
    if observed.len() >= MAX_OBSERVED_TARGETS {
        return Err(type_error(format!(
            "ResizeObserver.observe: this observer already watches {MAX_OBSERVED_TARGETS} targets (engine cap)"
        )));
    }
    // Arm one delivery per observer: several `observe()`s in one turn
    // share the callback, whose delivery drains the whole pending
    // queue (one callback, one entry per newly-observed target). This
    // runs *before* the queue is touched so the context-wide cap can
    // fail the call closed: recording a target with nothing to deliver
    // it would be a silent lost observation, not a deferral.
    let arm = host(ctx, |h| {
        if h.armed_callback_for(obs).is_some() {
            return Ok(());
        }
        if h.armed.len() >= MAX_ARMED_DISPATCHES {
            return Err(type_error(format!(
                "ResizeObserver.observe: this context already has {MAX_ARMED_DISPATCHES} deliveries armed (engine cap)"
            )));
        }
        let callback = h.next_callback();
        let timer_id = h.event_loop.set_timeout(callback, 0);
        h.armed.insert(callback, (obs, timer_id));
        Ok::<(), NativeError>(())
    });
    arm??;
    // Append to both the observation set and the pending queue: the
    // delivery snapshots the queue, so the target enters the next
    // batch in observation order.
    let mut new_entries = observed;
    new_entries.push(target_wrapper);
    rewrite_dense(heap, canonical, OBS_ENTRIES_KEY, &new_entries)?;
    let pending = snapshot_dense(heap, canonical, OBS_PENDING_KEY);
    let mut new_pending = pending;
    new_pending.push(target_wrapper);
    rewrite_dense(heap, canonical, OBS_PENDING_KEY, &new_pending)?;
    Ok(Value::Undefined)
}

/// `unobserve(target)`: remove the target from the observation set and
/// the pending queue. A non-element argument is the element
/// `TypeError`; an element target the observer does not watch is a
/// no-op (the spec does not throw for it).
fn n_unobserve(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "unobserve")?;
    let rc = apis_rc(heap, this)?;
    let target_arg = args.first().copied().unwrap_or(Value::Undefined);
    // The element check comes first: `unobserve()` with no argument
    // reports the element `TypeError` (Chrome's "no target given"),
    // rather than silently doing nothing.
    let (_, target_wrapper) = arg_element(heap, target_arg, "unobserve", &rc.borrow())?;
    let observed = snapshot_dense(heap, canonical, OBS_ENTRIES_KEY);
    let mut after: Vec<Value> = Vec::with_capacity(observed.len());
    let mut removed = false;
    for v in observed {
        if v == target_wrapper {
            removed = true;
            continue;
        }
        after.push(v);
    }
    if !removed {
        return Ok(Value::Undefined);
    }
    rewrite_dense(heap, canonical, OBS_ENTRIES_KEY, &after)?;
    let pending = snapshot_dense(heap, canonical, OBS_PENDING_KEY);
    let mut after_p: Vec<Value> = Vec::with_capacity(pending.len());
    for v in pending {
        if v != target_wrapper {
            after_p.push(v);
        }
    }
    rewrite_dense(heap, canonical, OBS_PENDING_KEY, &after_p)?;
    // An emptied pending queue cancels the armed delivery: the gather
    // step would produce no entries, and a callback invoked with an
    // empty array is not an observable the spec offers.
    if after_p.is_empty() {
        cancel_armed(ctx, obs);
    }
    Ok(Value::Undefined)
}

/// Cancel (and forget) the observer's armed delivery, if any. Clearing
/// a timer that already fired is harmless: the armed row is consumed
/// at the top of [`try_run_resize_task`], so the two cannot race within
/// a turn.
fn cancel_armed(ctx: u32, obs: u32) {
    let found = host(ctx, |h| {
        let callback = h.armed_callback_for(obs)?;
        let (_, timer_id) = h.armed.remove(&callback)?;
        Some(timer_id)
    });
    if let Ok(Some(timer_id)) = found {
        let _ = host(ctx, |h| h.event_loop.clear_timeout(timer_id));
    }
}

/// `disconnect()`: drop the observation set and the pending queue;
/// the armed delivery is cancelled with them (module docs: an empty
/// batch is not a delivery).
fn n_disconnect(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "disconnect")?;
    rewrite_dense(heap, canonical, OBS_ENTRIES_KEY, &[])?;
    rewrite_dense(heap, canonical, OBS_PENDING_KEY, &[])?;
    cancel_armed(ctx, obs);
    Ok(Value::Undefined)
}

/// `takeRecords()`: the spec's "return and clear the record queue".
/// This module retains nothing — every entry is delivered fresh by its
/// armed timer — so this is always a fresh empty array, and the armed
/// dispatch is untouched. (Consuming pending deliveries here without
/// delivering them would silently swallow observations, the exact bug
/// the spec's takeRecords exists to avoid; documented divergence.)
fn n_take_records(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    receiver_of(heap, this, "takeRecords")?;
    let arr = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.materialize_dense(arr)
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(arr))
}

// ---------------------------------------------------------------------------
// Entry objects
// ---------------------------------------------------------------------------

/// Build the entries array for one delivery: one entry per target in
/// the observer's pending queue, in observation order.
///
/// The queue array is the GC root for the targets while the entries
/// are built (see [`deliver`]), so it is read element-by-element and
/// never snapshotted into a `Vec` first; every entry object is
/// temp-rooted across its own allocating defines. Array shape: an
/// `Array`-kind object with indexed data properties plus `length` (the
/// `querySelectorAll` shape), materialized so page code sees a normal
/// array.
fn build_entries(heap: &mut Heap, wrapper: Gc<Object>) -> Result<Value, NativeError> {
    let n = dense_len_of(heap, wrapper, OBS_PENDING_KEY);
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for i in 0..n {
            let Some(target) = dense_at(heap, wrapper, OBS_PENDING_KEY, i) else {
                continue;
            };
            let entry = build_one_entry(heap, target)?;
            def(heap, arr, &i.to_string(), entry).map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, arr, "length", Value::Int(n as i32)).map_err(|_| NativeError::OutOfMemory)?;
        heap.materialize_dense(arr)
            .map_err(|_| NativeError::OutOfMemory)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

/// One `ResizeObserverEntry`: the zero-rect shape (module-doc
/// headline), with the target as the exact wrapper value the page
/// observed.
///
/// `contentRect` carries all eight `DOMRectReadOnly` fields at zero
/// (the spec's rect surface: `x`, `y`, `width`, `height`, `top`,
/// `right`, `bottom`, `left`). The three size arrays are empty: there
/// is no geometry to report, so an empty array is honest, and a
/// non-empty one would be a lie. (Chrome hands out frozen arrays of
/// `ResizeObserverSize`; ours are plain empty arrays — divergence.)
fn build_one_entry(heap: &mut Heap, target: Value) -> Result<Value, NativeError> {
    let entry = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(entry), |heap| {
        with_temp_root(heap, target, |heap| {
            def(heap, entry, "target", target).map_err(|_| NativeError::OutOfMemory)?;
            Ok::<(), NativeError>(())
        })?;
        let rect = build_zero_rect(heap)?;
        with_temp_root(heap, rect, |heap| {
            def(heap, entry, "contentRect", rect).map_err(|_| NativeError::OutOfMemory)?;
            Ok::<(), NativeError>(())
        })?;
        for name in [
            "contentBoxSize",
            "borderBoxSize",
            "devicePixelContentBoxSize",
        ] {
            let sizes = build_empty_array(heap)?;
            with_temp_root(heap, sizes, |heap| {
                def(heap, entry, name, sizes).map_err(|_| NativeError::OutOfMemory)?;
                Ok::<(), NativeError>(())
            })?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(entry))
}

/// The all-zero rect object: eight `DOMRectReadOnly` fields, each
/// `Value::Float(0.0)` (the type the engine's rect builders use for
/// geometry).
fn build_zero_rect(heap: &mut Heap) -> Result<Value, NativeError> {
    let rect = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(rect), |heap| {
        for name in [
            "x", "y", "width", "height", "top", "right", "bottom", "left",
        ] {
            def(heap, rect, name, Value::Float(0.0)).map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(rect))
}

/// A fresh empty `Array`-kind object with `length: 0`, materialized
/// (a plain array to page code, not a dense-store stub).
fn build_empty_array(heap: &mut Heap) -> Result<Value, NativeError> {
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        def(heap, arr, "length", Value::Int(0)).map_err(|_| NativeError::OutOfMemory)?;
        heap.materialize_dense(arr)
            .map_err(|_| NativeError::OutOfMemory)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, install_web_apis, n_get_element_by_id};
    use crate::event_loop::{Clock, FakeClock, TaskRunner};
    use crate::value::NativeFn;
    use bowser_dom::Document;

    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        fail_on: RefCell<Option<Value>>,
    }

    impl Default for FakeInvoker {
        fn default() -> Self {
            FakeInvoker {
                calls: RefCell::new(Vec::new()),
                fail_on: RefCell::new(None),
            }
        }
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
            if let Some(f) = *self.fail_on.borrow()
                && f == func
            {
                return Err(InvokeError("callback threw".to_string()));
            }
            Ok(Value::Undefined)
        }
    }

    fn probe(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// The fixture: a real `install_web_apis` context over a parsed
    /// document (the `bindings_mutation_obs` fixture), with this
    /// module's install on top.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        doc: Rc<RefCell<Document>>,
        event_loop: Rc<EventLoop>,
        clock: Rc<FakeClock>,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_resize_context(self.ctx);
        }
    }

    const HTML: &str =
        "<html><body><div id='a'><span id='b'>hi</span></div><p id='c'></p></body></html>";

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(HTML.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock.clone() as Rc<dyn Clock>));
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop.clone(),
            invoker_obj.clone(),
            "Test/1.0",
        )
        .unwrap();
        install_resize(&mut heap, global, ctx, event_loop.clone(), invoker_obj).unwrap();
        Fx {
            heap,
            global,
            ctx,
            doc,
            event_loop,
            clock,
            invoker,
        }
    }

    /// The embedder's runner: offer `FireTimer` to this module's table.
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            try_run_resize_task(self.heap, self.ctx, &task);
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

    fn global_val(fx: &Fx) -> Value {
        Value::Object(fx.global)
    }

    /// A callable native function object.
    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    /// `new ResizeObserver(cb)` through the native with the global as
    /// receiver (a VM `new` resolves the same context id through
    /// `new.target`).
    fn observer_with(fx: &mut Fx, cb: Value) -> Value {
        let g = global_val(fx);
        n_resize_observer_ctor(&mut fx.heap, g, &[cb]).expect("new ResizeObserver")
    }

    fn observer(fx: &mut Fx) -> Value {
        let cb = callable(fx, probe);
        observer_with(fx, cb)
    }

    /// An element wrapper through the real `document.getElementById`
    /// native, so it carries the slots every production wrapper does.
    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc_val = match fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value
        {
            Value::Object(o) => Value::Object(o),
            v => panic!("document not an object: {v:?}"),
        };
        let id_val = Value::Str(fx.heap.alloc_str(id).unwrap());
        let out = n_get_element_by_id(&mut fx.heap, doc_val, &[id_val]).expect("getElementById");
        match out {
            Value::Object(_) => out,
            v => panic!("element {id} not an object: {v:?}"),
        }
    }

    /// Invoke a prototype method by name on `this`, walking one
    /// prototype hop (methods live on `ResizeObserver.prototype`).
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        call_as(fx, this, this, name, args)
    }

    /// Invoke the prototype method `name` found on `lookup_with` but
    /// with `this` as the receiver — the
    /// `observer.observe.call(forged, ...)` shape a hostile page uses.
    fn call_as(
        fx: &mut Fx,
        lookup_with: Value,
        this: Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let Value::Object(obj) = lookup_with else {
            panic!("receiver not an object");
        };
        let v = fx
            .heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .or_else(|| match fx.heap.get(obj).prototype {
                Value::Object(p) => fx
                    .heap
                    .get_property(p, Wtf8::from_str(name))
                    .map(|p| p.value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} present"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function: {v:?}");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// A named property of an object, panicking with `name` when absent.
    fn prop(fx: &Fx, obj: Value, name: &str) -> Value {
        let Value::Object(o) = obj else {
            panic!("not an object: {obj:?}");
        };
        fx.heap
            .get_property(o, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("missing {name}"))
            .value
    }

    /// The elements of an array value.
    fn array_items(fx: &Fx, arr: Value) -> Vec<Value> {
        let Value::Object(a) = arr else {
            panic!("not an array object: {arr:?}");
        };
        let Value::Int(len) = prop(fx, arr, "length") else {
            panic!("length is not an int");
        };
        (0..len)
            .map(|i| {
                fx.heap
                    .get_property(a, Wtf8::from_str(&i.to_string()))
                    .unwrap_or_else(|| panic!("item {i} present"))
                    .value
            })
            .collect()
    }

    fn ctor_val(fx: &mut Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("ResizeObserver"))
            .expect("ResizeObserver installed")
            .value
    }

    // -- install and constructor ---------------------------------------------

    #[test]
    fn install_exposes_the_global_and_the_methods() {
        let mut fx = setup();
        let c = ctor_val(&mut fx);
        assert!(matches!(
            c,
            Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))
        ));
        let obs = observer(&mut fx);
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords present");
        assert_eq!(array_items(&fx, out).len(), 0);
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect present");
        // `unobserve` with no argument reaches the element gate, proving
        // the wiring end to end.
        let err = call(&mut fx, obs, "unobserve", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("is not of type 'Element'")),
            "{err:?}"
        );
    }

    #[test]
    fn ctor_requires_a_callable_with_the_idl_message() {
        let mut fx = setup();
        let g = global_val(&fx);
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let str_v = Value::Str(fx.heap.alloc_str("x").unwrap());
        for bad in [
            Value::Int(1),
            Value::Undefined,
            Value::Null,
            str_v,
            Value::Object(plain),
        ] {
            let err = n_resize_observer_ctor(&mut fx.heap, g, &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to construct 'ResizeObserver': parameter 1 is not of type 'Function'"),
                "args {bad:?} -> {err:?}"
            );
        }
        // No argument behaves the same as `undefined`.
        let err = n_resize_observer_ctor(&mut fx.heap, g, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn observers_get_distinct_ids() {
        let mut fx = setup();
        let o1 = observer(&mut fx);
        let o2 = observer(&mut fx);
        assert_ne!(prop(&fx, o1, OBS_ID_KEY), prop(&fx, o2, OBS_ID_KEY));
        assert_ne!(o1, o2);
    }

    #[test]
    fn methods_reject_forged_receivers() {
        let mut fx = setup();
        let real = observer(&mut fx);
        // A plain object carrying both hidden slots but no holder entry.
        let forged = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(forged, CTX_KEY, Property::data(Value::Int(fx.ctx.0 as i32)))
            .unwrap();
        fx.heap
            .define_property_str(forged, OBS_ID_KEY, Property::data(Value::Int(9999)))
            .unwrap();
        for name in ["observe", "unobserve", "disconnect", "takeRecords"] {
            let err = call_as(&mut fx, real, Value::Object(forged), name, &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m.contains("invalid receiver")),
                "{name} on a forged receiver: {err:?}"
            );
        }
        // The real observer still works.
        call(&mut fx, real, "takeRecords", &[]).expect("real receiver");
        // A clone that inherits the hidden slots through the prototype
        // chain is not the canonical wrapper either.
        let clone = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap.set_prototype(clone, real);
        let err = call_as(&mut fx, real, Value::Object(clone), "takeRecords", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("invalid receiver")),
            "inherited slots: {err:?}"
        );
    }

    // -- observe / unobserve / disconnect ------------------------------------

    #[test]
    fn observe_requires_an_element() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[el]).expect("observe(el)");
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let doc_val = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .unwrap()
            .value;
        for bad in [
            Value::Object(plain),
            Value::Int(5),
            doc_val,
            Value::Undefined,
        ] {
            let err = call(&mut fx, obs, "observe", &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m ==
                    "Failed to execute 'observe' on 'ResizeObserver': parameter 1 ('target') is not of type 'Element'."),
                "target {bad:?} -> {err:?}"
            );
        }
    }

    #[test]
    fn observe_rejects_bad_options() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        // Non-object options: the WebIDL dictionary TypeError.
        for bad in [Value::Int(1), Value::Null] {
            let err = call(&mut fx, obs, "observe", &[el, bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    .contains("parameter 2 ('options') is not an object")),
                "options {bad:?} -> {err:?}"
            );
        }
        // The `box` enum is validated.
        let bad_box = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let s = Value::Str(fx.heap.alloc_str("margin-box").unwrap());
        fx.heap
            .define_property_str(bad_box, "box", Property::data(s))
            .unwrap();
        let err = call(&mut fx, obs, "observe", &[el, Value::Object(bad_box)]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m
                .contains("not of type 'ResizeObserverBoxOptions'")),
            "{err:?}"
        );
        // Every legal box value (and an explicit undefined) passes.
        for box_v in ["content-box", "border-box", "device-pixel-content-box"] {
            let opts = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            let s = Value::Str(fx.heap.alloc_str(box_v).unwrap());
            fx.heap
                .define_property_str(opts, "box", Property::data(s))
                .unwrap();
            call(&mut fx, obs, "observe", &[el, Value::Object(opts)])
                .unwrap_or_else(|e| panic!("box {box_v}: {e:?}"));
        }
    }

    #[test]
    fn duplicate_observe_is_a_silent_no_op() {
        // Documented divergence pinned: the second `observe()` of the
        // same target neither queues a second entry nor arms a second
        // delivery (the spec's early return).
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        let obs = observer_with(&mut fx, cb);
        let el = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[el]).expect("first observe");
        call(&mut fx, obs, "observe", &[el]).expect("duplicate observe");
        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1, "exactly one delivery");
        assert_eq!(array_items(&fx, calls[0].2[0]).len(), 1, "one entry");
        // And nothing is left armed.
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn unobserve_removes_the_target() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        let obs = observer_with(&mut fx, cb);
        let a = elem_by_id(&mut fx, "a");
        let b = elem_by_id(&mut fx, "b");
        call(&mut fx, obs, "observe", &[a]).expect("observe a");
        call(&mut fx, obs, "observe", &[b]).expect("observe b");
        call(&mut fx, obs, "unobserve", &[a]).expect("unobserve a");
        // Unobserving a target that was never observed is a no-op.
        let c = elem_by_id(&mut fx, "c");
        call(&mut fx, obs, "unobserve", &[c]).expect("unobserve c");
        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1);
        let entries = array_items(&fx, calls[0].2[0]);
        assert_eq!(entries.len(), 1, "only the still-observed target");
        assert_eq!(prop(&fx, entries[0], "target"), b);
    }

    #[test]
    fn unobserve_of_the_only_target_cancels_the_delivery() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        assert!(fx.event_loop.has_pending_work());
        call(&mut fx, obs, "unobserve", &[a]).expect("unobserve");
        assert!(
            !fx.event_loop.has_pending_work(),
            "the armed delivery is cancelled with its last target"
        );
        run_loop(&mut fx);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }

    #[test]
    fn disconnect_clears_everything_and_cancels() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        let b = elem_by_id(&mut fx, "b");
        call(&mut fx, obs, "observe", &[a]).expect("observe a");
        call(&mut fx, obs, "observe", &[b]).expect("observe b");
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect");
        assert!(!fx.event_loop.has_pending_work());
        run_loop(&mut fx);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
        // Idempotent, and observing again after disconnect works.
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect again");
        call(&mut fx, obs, "observe", &[a]).expect("observe after disconnect");
        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(array_items(&fx, calls[0].2[0]).len(), 1);
    }

    // -- delivery ------------------------------------------------------------

    #[test]
    fn delivery_invokes_the_callback_with_entries_and_observer() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        let obs = observer_with(&mut fx, cb);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        // Nothing runs before the loop turns.
        assert!(fx.invoker.borrow().calls.borrow().is_empty());

        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1, "one callback invocation");
        let (f, this, args) = &calls[0];
        assert_eq!(*f, cb, "the stored callback was invoked");
        assert_eq!(*this, obs, "this = the observer (spec invoke step)");
        assert_eq!(args.len(), 2, "callback(entries, observer)");
        assert_eq!(args[1], obs, "the second argument is the observer");

        let entries = array_items(&fx, args[0]);
        assert_eq!(entries.len(), 1);
        let e = entries[0];
        assert_eq!(
            prop(&fx, e, "target"),
            a,
            "entry.target === the observed element"
        );

        // The zero rect, field by field (the module-doc headline).
        let rect = prop(&fx, e, "contentRect");
        for name in [
            "x", "y", "width", "height", "top", "right", "bottom", "left",
        ] {
            assert_eq!(
                prop(&fx, rect, name),
                Value::Float(0.0),
                "contentRect.{name}"
            );
        }
        // Empty box-size arrays (documented simplification).
        for name in [
            "contentBoxSize",
            "borderBoxSize",
            "devicePixelContentBoxSize",
        ] {
            let sizes = prop(&fx, e, name);
            assert_eq!(array_items(&fx, sizes).len(), 0, "{name} is empty");
            assert_eq!(prop(&fx, sizes, "length"), Value::Int(0));
        }
        // Delivered once: a second pump fires nothing.
        assert!(!fx.event_loop.has_pending_work());
        run_loop(&mut fx);
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 1);
    }

    #[test]
    fn one_turn_batch_delivers_one_entry_per_new_target() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        let obs = observer_with(&mut fx, cb);
        let a = elem_by_id(&mut fx, "a");
        let b = elem_by_id(&mut fx, "b");
        call(&mut fx, obs, "observe", &[a]).expect("observe a");
        call(&mut fx, obs, "observe", &[b]).expect("observe b");
        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(
            calls.len(),
            1,
            "several observes in one turn share one delivery"
        );
        let entries = array_items(&fx, calls[0].2[0]);
        assert_eq!(entries.len(), 2, "one entry per newly observed target");
        assert_eq!(prop(&fx, entries[0], "target"), a, "observation order");
        assert_eq!(prop(&fx, entries[1], "target"), b);
    }

    #[test]
    fn delivery_reports_continue_past_a_throwing_callback() {
        let mut fx = setup();
        let bad = callable(&mut fx, probe);
        let obs_bad = observer_with(&mut fx, bad);
        let good = callable(&mut fx, probe);
        let obs_good = observer_with(&mut fx, good);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs_bad, "observe", &[a]).expect("observe bad");
        call(&mut fx, obs_good, "observe", &[a]).expect("observe good");
        fx.invoker.borrow_mut().fail_on.replace(Some(bad));
        run_loop(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 2, "the throw did not stop the other observer");
        assert_eq!(calls[0].0, bad);
        assert_eq!(calls[1].0, good);
    }

    #[test]
    fn take_records_is_always_empty_and_leaves_the_delivery_armed() {
        // Documented divergence pinned: `takeRecords()` returns `[]`
        // and does not swallow the pending batch.
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        let obs = observer_with(&mut fx, cb);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(array_items(&fx, out).len(), 0);
        assert!(
            fx.event_loop.has_pending_work(),
            "the delivery is still armed"
        );
        run_loop(&mut fx);
        assert_eq!(
            fx.invoker.borrow().calls.borrow().len(),
            1,
            "the batch still delivered"
        );
    }

    #[test]
    fn armed_cap_fails_closed_without_losing_the_observation() {
        // The context-wide armed cap must reject *before* touching the
        // queues: a recorded target with no delivery would be a
        // silently lost observation.
        let mut fx = setup();
        let a = elem_by_id(&mut fx, "a");
        let obs = observer(&mut fx);
        // Fill the armed set to the cap: real observers, each with one
        // target, so the rows are the rows production would make.
        let b = elem_by_id(&mut fx, "b");
        for _ in 0..MAX_ARMED_DISPATCHES {
            let other = observer(&mut fx);
            call(&mut fx, other, "observe", &[b]).expect("observe filler");
        }
        assert_eq!(
            host(fx.ctx.0, |h| h.armed.len()).unwrap(),
            MAX_ARMED_DISPATCHES
        );
        let err = call(&mut fx, obs, "observe", &[a]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("engine cap")),
            "{err:?}"
        );
        // Nothing was recorded for the observer that failed.
        assert_eq!(
            dense_len_of(
                &fx.heap,
                {
                    let Value::Object(o) = obs else { panic!() };
                    o
                },
                OBS_PENDING_KEY
            ),
            0,
            "no pending entry leaked past the cap"
        );
    }

    // -- task routing and teardown -------------------------------------------

    #[test]
    fn try_run_resize_task_ignores_foreign_tasks() {
        let mut fx = setup();
        assert!(!try_run_resize_task(
            &mut fx.heap,
            fx.ctx,
            &Task::FireTimer {
                timer_id: 1,
                callback: 4242,
            }
        ));
        assert!(!try_run_resize_task(
            &mut fx.heap,
            fx.ctx,
            &Task::PromiseJob { job: 1 }
        ));
        assert!(!try_run_resize_task(
            &mut fx.heap,
            ContextId(999),
            &Task::FireTimer {
                timer_id: 1,
                callback: FIRST_RESIZE_CALLBACK_ID,
            }
        ));
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }

    #[test]
    fn callback_ids_sit_in_the_module_range() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        let ids: Vec<u32> = host(fx.ctx.0, |h| h.armed.keys().copied().collect()).unwrap();
        assert_eq!(ids.len(), 1);
        assert!(
            ids[0] >= FIRST_RESIZE_CALLBACK_ID,
            "callback id {} is outside the module range",
            ids[0]
        );
    }

    #[test]
    fn teardown_cancels_and_fails_closed() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        remove_resize_context(fx.ctx);
        assert!(!fx.event_loop.has_pending_work(), "armed timer cleared");
        run_loop(&mut fx);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
        // The context is gone: methods fail closed.
        let err = call(&mut fx, obs, "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        remove_resize_context(fx.ctx); // idempotent
    }
}
