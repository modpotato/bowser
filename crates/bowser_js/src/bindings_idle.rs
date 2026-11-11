//! Idle-callback bindings: `requestIdleCallback`/`cancelIdleCallback`.
//!
//! Mirrors [`bindings_timers`](crate::bindings_timers): the JS functions
//! themselves live as properties of a holder object on the page global
//! (so the collector keeps them alive through the ordinary object
//! graph), and the per-context bookkeeping in a thread-local host table
//! keyed by [`ContextId`]. Unlike intervals, an idle callback is a
//! one-shot: it fires once, or not at all.
//!
//! # Scheduling model
//!
//! The [`EventLoop`] has no notion of an "idle period" — it knows
//! macrotasks, microtasks, and timers. So `requestIdleCallback` schedules
//! the callback as a zero-delay one-shot timer on the same timer heap
//! `setTimeout` uses: it fires on the next turn of the loop, which is
//! the closest the loop can come to "when nothing else is due". A
//! callback registered *while* the loop is draining therefore lands
//! behind whatever is already queued, and a page that never pumps the
//! loop never runs its idle callbacks — the same contract as
//! `requestAnimationFrame` without a frame pump.
//!
//! # IdleDeadline
//!
//! Each fire builds a fresh `IdleDeadline` object with `didTimeout` and
//! `timeRemaining()`. The budget is a fixed [`IDLE_BUDGET_MS`] (50 ms,
//! the value browsers use for a "long enough to do work" idle period);
//! `timeRemaining()` reads the clock **at call time**, so a callback
//! that burns 30 ms before asking gets `20`, exactly as the spec's
//! "time the user agent is willing to let you run" semantics intend.
//! `didTimeout` is true when the caller passed a `timeout` and that
//! deadline had already elapsed by the time the callback ran.
//!
//! # Callback storage and GC
//!
//! Pending callbacks are stored on a holder object hanging off the page
//! global under a hidden key ([`IDLE_HOLDER_KEY`]); the engine roots the
//! page global for the page's lifetime, so pending callbacks survive
//! collections without any custom `Trace` impl or pinned raw roots. The
//! host state ([`IdleHost`]) holds no `Value`s at all, and teardown is a
//! plain map removal.
//!
//! # Callback-id space
//!
//! Ids start at [`FIRST_IDLE_CALLBACK_ID`] rather than 1. Every module in
//! this crate hands out dense `u32` callback ids from its own counter,
//! and they all arrive at the embedder as `Task::FireTimer { callback }`
//! — the runner offers each one to every module's table in turn. Dense
//! counters would collide on the first registration of each module and
//! let one table swallow another's task; a high base makes that
//! impossible in practice. The holder lookup still decides ownership
//! definitively, so a collision would be a missed callback, never a
//! mis-fired one.
//!
//! # Divergences
//!
//! * No real idle-period detection: every callback runs on the next
//!   loop turn regardless of how busy the page is.
//! * `timeRemaining()` is a fixed budget minus elapsed time; the
//!   "already spent this frame" component real browsers subtract is not
//!   modelled (the loop has no frame accounting).
//! * `timeout` does not change *when* the callback runs: this loop has
//!   no deferral to bound, so every callback runs on the next turn and
//!   the deadline is met by construction. The option still surfaces
//!   through `didTimeout`, which is what a callback uses to decide
//!   between "there is budget to spare" and "finish up now".
//! * At [`MAX_PENDING_IDLE_CALLBACKS`] the request is dropped and `0` is
//!   returned instead of a live handle, rather than growing the queue
//!   without bound.

// wiring: add "mod bindings_idle;" to lib.rs; install_idle(...) in
// install_web_apis_inner (next to install_timers, both take the same
// heap/global/ctx/event_loop/invoker); remove_idle_context in
// remove_context; try_run_idle_task in BindingRunner::try_run_task,
// offered alongside bindings_timers::try_run_timer_task and BEFORE the
// gc_roots.timer_callbacks lookup.

use std::cell::RefCell;
use std::rc::Rc;

use crate::bindings::{ApiError, CTX_KEY, ContextId, JsInvoker, def_native};
use crate::event_loop::{Clock, EventLoop, RealClock, Task, TimerId, TimerIdMap};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Idle budget handed to a callback as its `timeRemaining()` starting
/// point, in milliseconds.
///
/// 50 ms is the cooperative-scheduling number browsers settled on: long
/// enough that a callback can do real work, short enough that a frame
/// still lands. It is a ceiling, not a promise — the loop cannot preempt
/// a callback that overruns it.
pub const IDLE_BUDGET_MS: u64 = 50;

/// Upper bound on simultaneously pending idle callbacks per context.
///
/// Each pending callback costs one timer-heap entry plus one holder
/// property; a page that re-requests from inside its own callback (the
/// usual polling shape) would otherwise grow both without bound while
/// the loop stays starved. Requests beyond the cap are dropped and
/// report the invalid handle `0`, which no live callback ever uses.
pub const MAX_PENDING_IDLE_CALLBACKS: usize = 1024;

/// First callback id handed out by [`requestIdleCallback`]'s native.
///
/// High enough that it cannot collide with the dense-from-1 counters in
/// `bindings.rs` and [`bindings_timers`](crate::bindings_timers); see
/// the module docs' "Callback-id space" section.
pub const FIRST_IDLE_CALLBACK_ID: u32 = 0x4000_0000;

/// Hidden global property holding the callback-holder object installed by
/// [`install_idle`].
const IDLE_HOLDER_KEY: &str = "\u{0}bowser:idle";

/// Hidden property on an `IdleDeadline` object naming the [`ContextId`]
/// whose clock backs its `timeRemaining()`.
const IDLE_CTX_KEY: &str = "\u{0}bowser:idle-ctx";

/// Hidden property on an `IdleDeadline` object holding the clock reading
/// (ms) at which its idle period started.
const IDLE_START_KEY: &str = "\u{0}bowser:idle-start";

/// One pending idle callback.
#[derive(Debug, Clone, Copy)]
struct IdleEntry {
    /// The one-shot timer carrying this callback on the event loop, kept
    /// so `cancelIdleCallback` can clear it.
    timer_id: TimerId,
    /// Clock reading at registration: the `timeout` deadline is measured
    /// from here, and `didTimeout` is decided against it.
    requested_at_ms: u64,
    /// The `timeout` option, when one was given and non-zero.
    timeout_ms: Option<u64>,
}

/// Per-page idle-callback state owned by this module, keyed by
/// [`ContextId`].
///
/// See the module docs for why the JS functions themselves are NOT
/// stored here (they hang off the global's holder object instead).
struct IdleHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// The clock `timeRemaining()` reads. Production installs share the
    /// wall clock; tests pass a [`FakeClock`](crate::event_loop::FakeClock)
    /// so a callback's elapsed time is deterministic.
    clock: Rc<dyn Clock>,
    /// Cached global handle, for resolving the holder at fire time.
    /// Sound because the engine roots the page global for the page's
    /// lifetime (see module docs).
    global: Gc<Object>,
    next_callback: u32,
    /// Pending callback id -> its timer and options. SipHash-free: ids
    /// are dense `u32`s, see [`TimerIdMap`].
    pending: TimerIdMap<IdleEntry>,
}

impl IdleHost {
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        // Wrap back into the module's own id range, never down to 1 (see
        // the module docs' "Callback-id space" section).
        self.next_callback = if id == u32::MAX {
            FIRST_IDLE_CALLBACK_ID
        } else {
            id + 1
        };
        id
    }
}

thread_local! {
    // SipHash-free host table: context ids are dense `u32`s, see [`TimerIdMap`].
    static HOSTS: RefCell<TimerIdMap<IdleHost>> = RefCell::new(TimerIdMap::default());
}

/// Install the idle-callback globals on the page's global object:
/// `requestIdleCallback` and `cancelIdleCallback`.
///
/// Same shape as
/// [`install_timers`](crate::bindings_timers::install_timers):
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// is the [`ContextId`] the installation registers under, `event_loop`
/// is the page's [`EventLoop`] (idle callbacks ride its timer heap), and
/// `invoker` invokes the JS callback functions when they fire.
///
/// Timing comes from a fresh [`RealClock`], which matches the production
/// page loop ([`EventLoop::new`] is wall-clock driven). A loop built with
/// [`EventLoop::with_clock`] must install through
/// [`install_idle_with_clock`] instead, or `timeRemaining()` would
/// measure a different clock than the one the timers fire on.
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// but does NOT cancel the previous install's pending callbacks on the
/// [`EventLoop`] (that is [`remove_idle_context`]'s job): install once
/// per freshly-minted [`ContextId`].
// Production install of these globals is wired by the orchestrator (see
// the wiring note at the top of this file); reachable from the tests via
// [`install_idle_with_clock`] until then.
#[allow(dead_code)]
pub fn install_idle(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    install_idle_with_clock(
        heap,
        global,
        ctx,
        event_loop,
        invoker,
        Rc::new(RealClock::new()),
    )
}

/// [`install_idle`] with an explicit clock: the deterministic-test entry
/// point, and the seam a future embedder-owned frame clock would use.
///
/// `clock` must be the same clock the page's [`EventLoop`] was built
/// with (`EventLoop::with_clock`), so `timeRemaining()` and timer
/// deadlines agree on what "now" means.
pub fn install_idle_with_clock(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    clock: Rc<dyn Clock>,
) -> Result<(), ApiError> {
    // Holder for pending callback functions, reachable from the global so
    // the collector keeps them alive (see module docs).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    def(heap, global, IDLE_HOLDER_KEY, Value::Object(holder))?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            IdleHost {
                event_loop,
                invoker,
                clock,
                global,
                next_callback: FIRST_IDLE_CALLBACK_ID,
                pending: TimerIdMap::default(),
            },
        );
    });

    def_native(heap, global, "requestIdleCallback", n_request_idle_callback)?;
    def_native(heap, global, "cancelIdleCallback", n_cancel_idle_callback)?;
    Ok(())
}

/// Tear down a context's idle-callback state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes.
///
/// Pending callbacks are cleared from the shared [`EventLoop`] and the
/// host state is forgotten. The callback-holder object dies with the
/// page's global. Safe to call for an unknown id, and idempotent.
// Reached from `bindings::remove_context` once wired (production page
// teardown included); safe for contexts that never installed idle.
#[allow(dead_code)]
pub fn remove_idle_context(ctx: ContextId) {
    let host = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = host {
        for entry in host.pending.values() {
            host.event_loop.clear_timeout(entry.timer_id);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module's
/// pending idle set. Returns `false` for foreign ids, so the embedder's
/// runner can chain it after
/// [`try_run_timer_task`](crate::bindings_timers::try_run_timer_task)
/// and before its own `setTimeout` table.
///
/// The callback is invoked with a single argument, its `IdleDeadline`
/// (see the module docs). Callback throws are report-and-continue, the
/// same discipline the timer and event dispatch paths follow: a throwing
/// idle callback must not kill the loop.
// Reached from `BindingRunner::try_run_task` once wired, alongside
// `bindings_timers::try_run_timer_task`.
#[allow(dead_code)]
pub fn try_run_idle_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Copy the handles out and drop the entry under one host borrow, then
    // release it before allocating or invoking: a callback may re-enter
    // registration, which borrows the host table again.
    let found = host(ctx.0, |h| {
        (
            h.global,
            h.invoker.clone(),
            h.clock.clone(),
            h.pending.remove(&callback),
        )
    })
    .ok();
    let Some((global, invoker, clock, Some(entry))) = found else {
        return false;
    };
    // The pending entry is already consumed, so every path from here on
    // reports `true` (ours, handled) even when it drops the callback:
    // reporting `false` after consuming would hand this id to another
    // module's table, where a hit could fire an unrelated callback. The
    // holder is missing only if page script deleted the hidden global
    // property, i.e. the page destroyed its own callback surface.
    let Ok(holder) = holder_of(heap, global) else {
        return true;
    };
    let mut key = [0u8; 11];
    let prop_key = id_key(callback, &mut key);
    let func = heap
        .get_property(holder, Wtf8::from_str(prop_key))
        .map(|p| p.value);
    // One-shot: the entry is gone even if the callback re-registers (that
    // registration lands in the next turn's queue).
    heap.delete_property(holder, Wtf8::from_str(prop_key));
    // Same ownership rule as above: the entry is gone, so this id is ours
    // regardless of whether the function was still on the holder.
    let Some(func) = func else {
        return true;
    };
    let now = clock.now_ms();
    let did_timeout = entry
        .timeout_ms
        .is_some_and(|t| now.saturating_sub(entry.requested_at_ms) >= t);
    // The task is already ours: an allocation failure drops this callback
    // rather than reporting the id as foreign (which would let the
    // embedder hand it to another module's table).
    let Ok(deadline) = make_deadline(heap, ctx.0, now, did_timeout) else {
        return true;
    };
    let _ = invoker
        .borrow()
        .call(heap, func, Value::Undefined, &[Value::Object(deadline)]);
    true
}

// ---------------------------------------------------------------------------
// Native-function plumbing (mirrors `bindings_timers.rs`)
// ---------------------------------------------------------------------------

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// The [`ContextId`] behind the receiver's hidden id property.
fn ctx_of(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(
            "idle callback function called with invalid receiver",
        ));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(id as u32),
            _ => Err(type_error(
                "idle callback function called with invalid receiver",
            )),
        },
        None => Err(type_error(
            "idle callback function called with invalid receiver",
        )),
    }
}

/// The callback-holder object installed on the global by [`install_idle`].
fn holder_of(heap: &Heap, global: Gc<Object>) -> Result<Gc<Object>, NativeError> {
    match heap.get_property(global, Wtf8::from_str(IDLE_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(type_error("idle callback context is gone")),
        },
        None => Err(type_error("idle callback context is gone")),
    }
}

/// Run `f` against the calling context's [`IdleHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut IdleHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("idle callback context is gone"))
    })
}

/// Holder property key for a callback id: an `'k'` prefix followed by the
/// decimal id, formatted into `buf` without allocating (one fire and one
/// cancel per callback, where a `format!` would be the only allocation on
/// the path). Same shape as `bindings_timers::id_key`.
fn id_key(id: u32, buf: &mut [u8; 11]) -> &str {
    buf[0] = b'k';
    // Decimal digits, least significant first, then reversed into place.
    // `u32::MAX` is 10 digits; the buffer holds the prefix plus those.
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
    std::str::from_utf8(&buf[..1 + n]).expect("id_key writes ASCII only")
}

fn require_callable(who: &str, v: Value) -> Result<(), NativeError> {
    match v {
        Value::Object(o) => match object_kind(o) {
            ObjectKind::Function(_) | ObjectKind::NativeFunction(_) => Ok(()),
            _ => Err(type_error(format!("{who}: argument is not callable"))),
        },
        _ => Err(type_error(format!("{who}: argument is not callable"))),
    }
}

/// Handle argument (`cancelIdleCallback`): `Int`/`Float` -> `u32`;
/// anything else -> `None` (callers treat it as a no-op, mirroring
/// `clearTimeout`).
fn to_handle(v: Value) -> Option<u32> {
    match v {
        Value::Int(i) => Some(i as u32),
        Value::Float(f) => Some(f as u32),
        _ => None,
    }
}

/// The `timeout` member of `requestIdleCallback`'s options dictionary.
///
/// WebIDL dictionary coercion: `undefined`/`null` mean "no options", any
/// other non-object is a `TypeError`. A missing, zero, negative, or NaN
/// `timeout` means "no timeout" (the IDL default is 0, and 0 means the
/// callback may wait indefinitely).
fn to_timeout_ms(heap: &Heap, who: &str, v: Value) -> Result<Option<u64>, NativeError> {
    let Value::Object(opts) = v else {
        return match v {
            Value::Undefined | Value::Null => Ok(None),
            _ => Err(type_error(format!("{who}: options must be an object"))),
        };
    };
    match heap
        .get_property(opts, Wtf8::from_str("timeout"))
        .map(|p| p.value)
    {
        None | Some(Value::Undefined) => Ok(None),
        Some(Value::Int(i)) => Ok(u64::try_from(i).ok().filter(|&t| t > 0)),
        Some(Value::Float(f)) => {
            if f.is_nan() || f <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(f as u64))
            }
        }
        // WebIDL `ToNumber(true)` is 1.
        Some(Value::Bool(b)) => Ok(if b { Some(1) } else { None }),
        Some(_) => Err(type_error(format!("{who}: timeout must be a number"))),
    }
}

/// Build the `IdleDeadline` handed to a callback.
///
/// A fresh object per fire: the deadline is per-callback state, not a
/// shared singleton, and two callbacks running in the same turn must not
/// see each other's `didTimeout`. The clock reading travels as hidden
/// properties so the `timeRemaining` native can resolve the context's
/// clock from its receiver.
fn make_deadline(
    heap: &mut Heap,
    ctx: u32,
    start_ms: u64,
    did_timeout: bool,
) -> Result<Gc<Object>, AllocError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    def(heap, obj, "didTimeout", Value::Bool(did_timeout))?;
    def(heap, obj, IDLE_CTX_KEY, Value::Int(ctx as i32))?;
    def(heap, obj, IDLE_START_KEY, Value::Float(start_ms as f64))?;
    def_native(heap, obj, "timeRemaining", n_time_remaining)?;
    Ok(obj)
}

// ---------------------------------------------------------------------------
// Idle-callback natives
// ---------------------------------------------------------------------------

fn n_request_idle_callback(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    require_callable("requestIdleCallback", cb)?;
    let timeout_ms = to_timeout_ms(
        heap,
        "requestIdleCallback",
        args.get(1).copied().unwrap_or(Value::Undefined),
    )?;

    // One host-table lookup: stash the function on the holder before
    // arming the timer, so a collection between here and the fire still
    // sees it (the holder is reachable from the global).
    let id = host(ctx, |h| -> Result<u32, NativeError> {
        if h.pending.len() >= MAX_PENDING_IDLE_CALLBACKS {
            // Dropped, not queued: see `MAX_PENDING_IDLE_CALLBACKS`.
            return Ok(0);
        }
        let id = h.next_callback();
        let holder = holder_of(heap, h.global)?;
        let mut key = [0u8; 11];
        heap.define_property_str(holder, id_key(id, &mut key), Property::data(cb))
            .map_err(|_| NativeError::OutOfMemory)?;
        let requested_at_ms = h.clock.now_ms();
        let timer_id = h.event_loop.set_timeout(id, 0);
        h.pending.insert(
            id,
            IdleEntry {
                timer_id,
                requested_at_ms,
                timeout_ms,
            },
        );
        Ok(id)
    })??;
    Ok(Value::Int(id as i32))
}

fn n_cancel_idle_callback(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let Some(id) = args.first().copied().and_then(to_handle) else {
        return Ok(Value::Undefined);
    };
    let (event_loop, global, entry) = host(ctx, |h| {
        (h.event_loop.clone(), h.global, h.pending.remove(&id))
    })?;
    if let Some(entry) = entry {
        event_loop.clear_timeout(entry.timer_id);
        // Drop the function so a cancelled callback is released for GC.
        let holder = holder_of(heap, global)?;
        let mut key = [0u8; 11];
        heap.delete_property(holder, Wtf8::from_str(id_key(id, &mut key)));
    }
    Ok(Value::Undefined)
}

/// `IdleDeadline.prototype.timeRemaining()`: the idle budget minus the
/// time elapsed since this callback's idle period began, clamped to
/// `0..=IDLE_BUDGET_MS`.
///
/// Reads the clock at call time (spec semantics: a callback that has
/// already spent its budget must see `0`), which is why the start
/// reading lives on the receiver rather than in a shared slot.
fn n_time_remaining(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let invalid = || type_error("timeRemaining called with invalid receiver");
    let Value::Object(obj) = this else {
        return Err(invalid());
    };
    let ctx = match heap.get_property(obj, Wtf8::from_str(IDLE_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(i) => i as u32,
            _ => return Err(invalid()),
        },
        None => return Err(invalid()),
    };
    let start_ms = match heap.get_property(obj, Wtf8::from_str(IDLE_START_KEY)) {
        Some(p) => match p.value {
            Value::Float(f) => f,
            Value::Int(i) => i as f64,
            _ => return Err(invalid()),
        },
        None => return Err(invalid()),
    };
    let clock =
        host(ctx, |h| h.clock.clone()).map_err(|_| type_error("idle callback context is gone"))?;
    // Saturating: a clock that went backwards (or a start reading from
    // the future) yields a full budget, never a negative one.
    let elapsed = clock.now_ms().saturating_sub(start_ms as u64);
    Ok(Value::Float(IDLE_BUDGET_MS.saturating_sub(elapsed) as f64))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::{FakeClock, TaskRunner};
    use crate::value::NativeFn;

    fn probe_a(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn probe_b(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// Runs inside `call` so a test can act from within a callback.
    type OnCall = Option<Box<dyn FnMut(&mut Heap)>>;

    /// Records invocations as (function, args). `on_call` runs inside
    /// `call` so a test can act from within a callback.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Vec<Value>)>>,
        on_call: RefCell<OnCall>,
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            _this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, args.to_vec()));
            // One-shot: the hook disarms itself when it fires, so a test
            // hook that re-arms work from inside a callback (e.g. an idle
            // callback registering another) cannot feed itself forever.
            if let Some(mut f) = self.on_call.borrow_mut().take() {
                f(heap);
            }
            Ok(Value::Undefined)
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
        install_idle_with_clock(
            &mut heap,
            global,
            ctx,
            event_loop.clone(),
            invoker_obj,
            clock.clone() as Rc<dyn Clock>,
        )
        .unwrap();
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

    /// Options object carrying a `timeout` member.
    fn options(fx: &mut Fx, timeout: Value) -> Value {
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(opts, "timeout", Property::data(timeout))
            .unwrap();
        Value::Object(opts)
    }

    /// The embedder's runner: offer `FireTimer` to this module's table.
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            try_run_idle_task(self.heap, self.ctx, &task);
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

    fn fired(fx: &Fx) -> Vec<Value> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(f, _)| *f)
            .collect()
    }

    /// The deadline argument of the most recent invocation.
    fn last_deadline(fx: &Fx) -> Value {
        let calls = fx.invoker.borrow();
        let calls = calls.calls.borrow();
        let (_, args) = calls.last().expect("callback fired");
        assert_eq!(args.len(), 1, "idle callback takes exactly the deadline");
        args[0]
    }

    fn did_timeout(fx: &Fx, deadline: Value) -> bool {
        let Value::Object(obj) = deadline else {
            panic!("deadline is not an object");
        };
        match fx
            .heap
            .get_property(obj, Wtf8::from_str("didTimeout"))
            .expect("deadline has didTimeout")
            .value
        {
            Value::Bool(b) => b,
            other => panic!("didTimeout is {other:?}"),
        }
    }

    fn time_remaining(fx: &mut Fx, deadline: Value) -> f64 {
        match n_time_remaining(&mut fx.heap, deadline, &[]).unwrap() {
            Value::Float(f) => f,
            other => panic!("timeRemaining is {other:?}"),
        }
    }

    #[test]
    fn install_defines_idle_globals() {
        let fx = setup();
        for name in ["requestIdleCallback", "cancelIdleCallback"] {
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
    }

    #[test]
    fn request_schedules_and_runs_under_fake_clock() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let id = n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
        assert!(matches!(id, Value::Int(i) if i as u32 >= FIRST_IDLE_CALLBACK_ID));
        // Nothing runs before the loop turns, and the timer is pending.
        assert!(fired(&fx).is_empty());
        assert!(fx.event_loop.has_pending_work());

        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a]);
        let deadline = last_deadline(&fx);
        assert!(!did_timeout(&fx, deadline));
        // One-shot: the queue is empty afterwards.
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn cancel_prevents_run() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let ia = n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
        n_request_idle_callback(&mut fx.heap, g, &[b]).unwrap();

        assert_eq!(
            n_cancel_idle_callback(&mut fx.heap, g, &[ia]).unwrap(),
            Value::Undefined
        );
        // Unknown and invalid handles are no-ops.
        n_cancel_idle_callback(&mut fx.heap, g, &[Value::Int(999)]).unwrap();
        n_cancel_idle_callback(&mut fx.heap, g, &[Value::Undefined]).unwrap();

        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![b]);
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn non_callable_callback_is_type_error() {
        let mut fx = setup();
        let g = global_val(&fx);
        for args in [
            vec![Value::Int(1)],
            vec![Value::Undefined],
            vec![Value::Null],
            vec![],
        ] {
            let err = n_request_idle_callback(&mut fx.heap, g, &args).unwrap_err();
            assert!(matches!(err, NativeError::TypeError(_)), "args: {args:?}");
        }
        // An object that is not a function is not callable either.
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = n_request_idle_callback(&mut fx.heap, g, &[Value::Object(obj)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn timeout_option_marks_did_timeout_once_elapsed() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let opts = options(&mut fx, Value::Int(10));
        n_request_idle_callback(&mut fx.heap, g, &[a, opts]).unwrap();

        // Past the deadline before the loop turns: the callback runs
        // anyway (it is due) and reports that it was forced out.
        fx.clock.advance(20);
        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a]);
        assert!(did_timeout(&fx, last_deadline(&fx)));
    }

    #[test]
    fn timeout_option_not_elapsed_reports_no_timeout() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let opts = options(&mut fx, Value::Float(250.0));
        n_request_idle_callback(&mut fx.heap, g, &[a, opts]).unwrap();

        fx.clock.advance(5);
        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a]);
        assert!(!did_timeout(&fx, last_deadline(&fx)));
    }

    #[test]
    fn timeout_option_coercion() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        // No options at all: no timeout.
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
        n_request_idle_callback(&mut fx.heap, g, &[a, Value::Undefined]).unwrap();
        n_request_idle_callback(&mut fx.heap, g, &[a, Value::Null]).unwrap();
        // Zero/negative/NaN timeouts mean "wait forever", per the IDL
        // default of 0.
        for t in [
            Value::Int(0),
            Value::Int(-5),
            Value::Float(f64::NAN),
            Value::Float(-1.0),
        ] {
            let opts = options(&mut fx, t);
            n_request_idle_callback(&mut fx.heap, g, &[a, opts]).unwrap();
        }
        // A non-object options argument is a TypeError (WebIDL).
        let err = n_request_idle_callback(&mut fx.heap, g, &[a, Value::Int(5)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // A non-numeric timeout member is a TypeError.
        let soon = fx.heap.alloc_str("soon").unwrap();
        let opts = options(&mut fx, Value::Str(soon));
        let err = n_request_idle_callback(&mut fx.heap, g, &[a, opts]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn time_remaining_is_budget_minus_elapsed_and_clamped() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
        run_loop(&mut fx);
        let deadline = last_deadline(&fx);

        // Idle period starts when the callback runs (clock is at 0).
        assert_eq!(time_remaining(&mut fx, deadline), IDLE_BUDGET_MS as f64);
        fx.clock.advance(20);
        assert_eq!(time_remaining(&mut fx, deadline), 30.0);
        fx.clock.advance(100);
        // Never negative, even far past the budget.
        assert_eq!(time_remaining(&mut fx, deadline), 0.0);
    }

    #[test]
    fn time_remaining_rejects_foreign_receivers() {
        let mut fx = setup();
        assert!(n_time_remaining(&mut fx.heap, Value::Int(1), &[]).is_err());
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        assert!(n_time_remaining(&mut fx.heap, Value::Object(obj), &[]).is_err());
    }

    #[test]
    fn ids_strictly_increase() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let mut prev = 0u32;
        for _ in 0..4 {
            let Value::Int(id) = n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap() else {
                panic!("requestIdleCallback did not return an Int");
            };
            let id = id as u32;
            assert!(id > prev, "id {id} did not exceed {prev}");
            assert!(id >= FIRST_IDLE_CALLBACK_ID);
            prev = id;
        }
    }

    #[test]
    fn pending_queue_is_capped() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        for _ in 0..MAX_PENDING_IDLE_CALLBACKS {
            let id = n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
            assert_ne!(id, Value::Int(0));
        }
        // At the cap the request is dropped and reports the invalid
        // handle instead of growing the queue.
        assert_eq!(
            n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap(),
            Value::Int(0)
        );
        // The dropped request registered nothing.
        assert_eq!(
            host(fx.ctx.0, |h| h.pending.len()).unwrap(),
            MAX_PENDING_IDLE_CALLBACKS
        );
    }

    #[test]
    fn teardown_empties_queue() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();

        remove_idle_context(fx.ctx);
        // The pending timer is gone from the loop, so nothing can fire.
        assert!(!fx.event_loop.has_pending_work());
        run_loop(&mut fx);
        assert!(fired(&fx).is_empty());
        // The context is unknown afterwards: registration fails closed.
        assert!(n_request_idle_callback(&mut fx.heap, g, &[a]).is_err());
        remove_idle_context(fx.ctx); // idempotent
    }

    #[test]
    fn try_run_idle_task_ignores_foreign_tasks() {
        let mut fx = setup();
        // A callback id this module never issued: miss, no call.
        assert!(!try_run_idle_task(
            &mut fx.heap,
            fx.ctx,
            &Task::FireTimer {
                timer_id: 1,
                callback: 4242,
            }
        ));
        // Non-timer tasks are never ours.
        assert!(!try_run_idle_task(
            &mut fx.heap,
            fx.ctx,
            &Task::PromiseJob { job: 1 }
        ));
        // An unknown context is a miss, not a panic.
        assert!(!try_run_idle_task(
            &mut fx.heap,
            ContextId(999),
            &Task::FireTimer {
                timer_id: 1,
                callback: FIRST_IDLE_CALLBACK_ID,
            }
        ));
        assert!(fired(&fx).is_empty());
    }

    #[test]
    fn consumed_id_is_never_reported_foreign() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();

        // Simulate page sabotage: the callback's holder entry is gone
        // (deleted hidden global, or a forged fire). The pending entry is
        // still consumed, so the task must report as ours -- reporting
        // `false` would let another module's table claim this id.
        let holder = holder_of(&fx.heap, fx.global).unwrap();
        let mut key = [0u8; 11];
        fx.heap.delete_property(
            holder,
            Wtf8::from_str(id_key(FIRST_IDLE_CALLBACK_ID, &mut key)),
        );
        let task = Task::FireTimer {
            timer_id: 1,
            callback: FIRST_IDLE_CALLBACK_ID,
        };
        assert!(try_run_idle_task(&mut fx.heap, fx.ctx, &task));
        assert!(fired(&fx).is_empty());
        // One-shot bookkeeping is still intact: the id is not pending.
        assert_eq!(host(fx.ctx.0, |h| h.pending.len()).unwrap(), 0);
    }

    #[test]
    fn callback_may_re_register_from_inside_itself() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        // The host borrow must be released before the callback runs, or
        // this re-entrant registration would trip the host `RefCell`.
        let b_copy = b;
        fx.invoker
            .borrow_mut()
            .on_call
            .replace(Some(Box::new(move |heap: &mut Heap| {
                let _ = n_request_idle_callback(heap, g, &[b_copy]);
            })));
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();

        // `a` re-arms `b`; both run within the same loop pump (the new
        // timer is due immediately), in registration order.
        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a, b]);
        assert!(!fx.event_loop.has_pending_work());
    }

    #[test]
    fn callback_runs_exactly_once_per_request() {
        let mut fx = setup();
        let g = global_val(&fx);
        let a = callable(&mut fx, probe_a);
        n_request_idle_callback(&mut fx.heap, g, &[a]).unwrap();
        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a]);
        // A second pump with nothing registered fires nothing.
        fx.clock.advance(100);
        run_loop(&mut fx);
        assert_eq!(fired(&fx), vec![a]);
    }
}
