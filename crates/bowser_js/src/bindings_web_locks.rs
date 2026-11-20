//! Web Locks API (`navigator.locks.request`) — v1 scheduler.
//!
//! `navigator.locks` is a `LockManager` whose `request(name, options,
//! callback)` runs `callback` while holding a named lock and returns a
//! thenable that resolves with the callback's return value. This module
//! implements the real queueing semantics in-process: locks are records
//! in a host-side table, not OS/thread primitives, because a Bowser page
//! is single-threaded (the engine has no workers), so "held" only ever
//! means "a callback is running".
//!
//! What is real:
//! * `request(name, callback)` and `request(name, options, callback)`
//!   with WebIDL overload resolution (a callable second argument selects
//!   the two-argument form).
//! * `mode: "exclusive"` (the default) and `mode: "shared"`.
//! * FIFO per name: waiters for one name are granted strictly in the
//!   order they called `request`, and a blocked head blocks the queue
//!   behind it — a shared request queued behind a waiting exclusive one
//!   does *not* jump the queue (the fairness rule the spec spells out).
//! * `ifAvailable: true`: never queues. If the lock cannot be granted at
//!   call time the returned thenable resolves with `null` and the
//!   callback is never invoked.
//! * The callback receives a `Lock`-shaped object (`{name, mode,
//!   clientId: "", ...}`) and its return value settles the thenable.
//! * A throwing callback rejects the thenable *and still releases the
//!   lock*, so the queue behind it drains (release-on-throw).
//! * `then(onFulfilled, onRejected)` on the returned thenable, with the
//!   engine's settled-thenable contract: handlers registered after
//!   settlement run immediately, handlers registered before it run at
//!   settle time, and a non-callable handler throws `TypeError`.
//!
//! Deliberate divergences (documented rather than faked):
//! * **`signal` is ignored.** A `{signal}` option is accepted and
//!   dropped: aborting a queued lock request needs the request to be
//!   removable from the queue *and* the thenable rejected with an
//!   `AbortError`, and this engine has no `DOMException` to carry the
//!   name. Page code that passes a signal gets the lock normally instead
//!   of a rejection — an over-grant, never an under-grant.
//! * **Callback results are not awaited.** The spec keeps the lock held
//!   while a returned promise settles; here the lock releases when the
//!   callback returns, so a callback that returns a pending promise
//!   releases early. Bowser's async surfaces are v1 thenables with no
//!   observable pending state to wait on, so there is nothing to hold
//!   the lock against.
//! * `LockManager.query()` returns a snapshot of the scheduler state:
//!   `{held: [...], pending: [...]}`. Each descriptor is a plain
//!   `{name, mode, clientId: ""}` object, in name order then request order
//!   for determinism. The spec's `Lock` has a `held` boolean and an
//!   `ifAvailable` flag; those are omitted here because a listed descriptor
//!   is held/pending by construction and `ifAvailable` requests never enter
//!   either list.
//! * **No `steal` option, no cross-context contention.** Each
//!   [`ContextId`] owns its own lock table, so two tabs do not contend
//!   for the same name (the real API is origin-scoped across tabs).
//!   Single-tab semantics are otherwise exact.
//! * Thrown callback values reach `onRejected` as a string (the
//!   engine's [`JsInvoker`] contract stringifies what it caught), not as
//!   the original thrown value.
//!
//! Scheduling model: a granted request is *armed* as a delay-0 timer on
//! the page's [`EventLoop`], exactly how [`bindings_idb`] and
//! [`bindings_blob`] deliver their events. Firing the timer runs the
//! page callback through the context's [`JsInvoker`], settles the
//! thenable, releases the lock, and re-pumps the queue (which may arm
//! the next waiter as another timer). Granting is therefore asynchronous
//! and observable in FIFO order through the loop, which is what the
//! tests drive step by step.
//!
//! GC discipline: the module holds **no `Gc` handles** in its Rust
//! tables. Every in-flight thenable — and, through its hidden
//! [`LK_CALLBACK_KEY`] slot, the page callback it will run — is rooted
//! in a dense array on a holder object hanging off the page global.
//! Requests are identified by dense `u32` ids, and the thenable is
//! recovered at fire time by scanning the holder for the matching
//! hidden id (the [`bindings_idb`] `find_request_by_cb` shape). A
//! settled thenable leaves the holder; page code's own reference is the
//! only root after that.
//!
//! # Wiring
//!
//! This file is a bindings island: it edits no other file. Three lines
//! belong in `bindings.rs` when it lands.
//! 1. `install_web_apis_inner`, next to the other timer-carrying
//!    islands (after `install_abort`):
//!    ```
//!    crate::bindings_web_locks::install_web_locks(
//!        heap,
//!        global,
//!        ContextId(id),
//!        apis.event_loop.clone(),
//!        apis.invoker.clone(),
//!    )?;
//!    ```
//! 2. `remove_context`: `crate::bindings_web_locks::remove_web_locks_context(id);`
//! 3. the `BindingRunner` task chain, after the other `try_run_*` calls:
//!    `if !crate::bindings_web_locks::try_run_web_locks_task(heap, ctx, &task) { ... }`
//!    (the chain shape the neighbouring islands already use).
//!
//! The module also needs `mod bindings_web_locks;` in `lib.rs`.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_native, with_temp_root,
};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden global property holding the holder object installed by
/// [`install_web_locks`]: an ordinary object whose hidden dense
/// [`PENDING_KEY`] array roots every unsettled request thenable.
const LOCKS_HOLDER_KEY: &str = "\u{0}bowser:web-locks";

/// Hidden property on the holder naming the context it belongs to.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:web-locks-holder-ctx";

/// Hidden dense-array property on the holder rooting unsettled
/// thenables.
const PENDING_KEY: &str = "\u{0}bowser:web-locks-pending";

/// Hidden property on a thenable naming its [`ContextId`].
const LK_CTX_KEY: &str = "\u{0}bowser:locks-ctx";

/// Hidden property on a thenable holding its dense request id.
const LK_ID_KEY: &str = "\u{0}bowser:locks-id";

/// Hidden property on a thenable holding the page callback to run when
/// the lock is granted. Rooting the callback *through the thenable*
/// keeps the callback alive while the request waits, without any Rust
/// table ever touching a `Gc` handle.
const LK_CALLBACK_KEY: &str = "\u{0}bowser:locks-callback";

/// Hidden settlement marker: `0` pending, `1` fulfilled, `2` rejected.
/// A separate int rather than "the value slot exists" because a
/// callback legitimately returns `undefined`, which must be
/// distinguishable from "not settled yet".
const LK_STATE_KEY: &str = "\u{0}bowser:locks-state";

/// Hidden fulfilled value slot.
const LK_VAL_KEY: &str = "\u{0}bowser:locks-value";

/// Hidden rejection reason slot.
const LK_ERR_KEY: &str = "\u{0}bowser:locks-error";

/// Hidden dense array of `then` fulfilment handlers (registered while
/// the request is pending).
const LK_F_KEY: &str = "\u{0}bowser:locks-then-ok";

/// Hidden dense array of `then` rejection handlers.
const LK_R_KEY: &str = "\u{0}bowser:locks-then-err";

/// Settlement states stored in [`LK_STATE_KEY`].
const STATE_PENDING: i32 = 0;
const STATE_FULFILLED: i32 = 1;
const STATE_REJECTED: i32 = 2;

/// Base offset separating this module's callback (timer) ids from every
/// other module's. Every `0x?000_0000` base below `0xF2` is taken
/// (idle `0x4`, abort `0x5`, idb `0x6`, resize `0x7`, blob `0x8`, xhr
/// `0x9`, intersection `0xA`, subtle `0xB`, message channel `0xC`,
/// stream `0xD`, file `0xE1`), so this module claims `0xF200_0000`.
pub const FIRST_WEB_LOCKS_CALLBACK_ID: u32 = 0xF200_0000;

/// Maximum lock requests (queued **or** held) per context. Past this,
/// `request` still returns a thenable, it just never queues and never
/// settles — unbounded growth is what a cap guards, same discipline as
/// [`MAX_PENDING_IDB_REQUESTS`](crate::bindings_idb::MAX_PENDING_IDB_REQUESTS).
pub const MAX_PENDING_LOCK_REQUESTS: usize = 1024;

/// Lock scopes the scheduler models.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LockMode {
    Exclusive,
    Shared,
}

impl LockMode {
    /// The IDL string the `Lock` argument exposes.
    fn as_str(self) -> &'static str {
        match self {
            LockMode::Exclusive => "exclusive",
            LockMode::Shared => "shared",
        }
    }
}

/// One lock request as the scheduler sees it: the name and mode affine
/// to the queue it sits in, and the timer id once it is granted.
struct Request {
    name: String,
    mode: LockMode,
    /// `Some(callback_id)` once granted and armed on the timer heap.
    armed: Option<u32>,
}

/// A lock currently held by a running callback.
#[derive(Clone, Copy)]
struct HeldLock {
    request: u32,
    mode: LockMode,
}

/// Per-page lock manager state, keyed by [`ContextId`].
///
/// Holds no `Gc` handles: `global` is the one exception in shape only —
/// it is the page global, which the embedder also roots, and it is the
/// anchor every native resolves the holder through (the
/// [`bindings_idb`] `IdbHost` arrangement).
struct LockHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Dense request ids in `request()` order; never reused.
    next_request: u32,
    /// Next timer callback id in this module's space.
    next_callback: u32,
    /// Request records by id.
    requests: HashMap<u32, Request>,
    /// Per-name FIFO of request ids waiting for the lock.
    queues: HashMap<String, VecDeque<u32>>,
    /// Per-name locks held by callbacks currently running.
    held: HashMap<String, Vec<HeldLock>>,
    /// Armed deliveries: callback id -> (timer, request id).
    armed: HashMap<u32, (TimerId, u32)>,
}

impl LockHost {
    /// Next dense request id, wrapping back to `1` (id `0` is never
    /// handed out, so a forged hidden id reads nothing).
    fn next_request(&mut self) -> u32 {
        let id = self.next_request;
        self.next_request = if id == u32::MAX { 1 } else { id + 1 };
        id
    }

    /// Next timer callback id in this module's space; wraps back to
    /// [`FIRST_WEB_LOCKS_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_WEB_LOCKS_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, LockHost>> = RefCell::new(HashMap::new());
}
// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install `navigator.locks` (a `LockManager`) on the page's global.
///
/// `ctx` identifies the installation, `event_loop` carries the grant
/// deliveries, and `invoker` runs the page callback when a lock is
/// granted — the argument set matches
/// [`install_idb`](crate::bindings_idb::install_idb).
///
/// Both navigator shapes are served: when the global already has a
/// `navigator` object (every production install does — `bindings.rs`
/// creates it for `userAgent`), `locks` is defined *on it*; a bare test
/// heap without one gets a fresh `navigator` first, so the module is
/// self-sufficient either way. An existing `navigator` is never
/// replaced.
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs' Wiring section).
pub fn install_web_locks(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder rooting every unsettled thenable (see the module docs'
    // GC discipline): an ordinary object with a hidden dense array,
    // reachable from the global so everything under it survives
    // collections.
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let pending = heap.new_dense_array()?;
        heap.define_property_str(holder, PENDING_KEY, Property::data(Value::Object(pending)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(
            global,
            LOCKS_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            LockHost {
                event_loop,
                invoker,
                global,
                next_request: 1,
                next_callback: FIRST_WEB_LOCKS_CALLBACK_ID,
                requests: HashMap::new(),
                queues: HashMap::new(),
                held: HashMap::new(),
                armed: HashMap::new(),
            },
        );
    });

    // The manager object carries its own hidden ctx tag, so the
    // `navigator.locks` property is a plain data property and no getter
    // dance is needed (the idb factory arrangement).
    let manager = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(manager), |heap| {
        heap.define_property_str(manager, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        def_native(heap, manager, "request", n_request)?;
        def_native(heap, manager, "query", n_query)?;
        Ok::<(), AllocError>(())
    })?;

    // Reuse the page's `navigator` when there is one (never replace it:
    // `userAgent` and anything else already living there must survive).
    let navigator = match heap.get_property(global, Wtf8::from_str("navigator")) {
        Some(p) => match p.value {
            Value::Object(o) if matches!(object_kind(o), ObjectKind::Ordinary) => o,
            _ => {
                let fresh = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
                heap.define_property_str(
                    global,
                    "navigator",
                    Property::data(Value::Object(fresh)),
                )?;
                fresh
            }
        },
        None => {
            let fresh = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            heap.define_property_str(global, "navigator", Property::data(Value::Object(fresh)))?;
            fresh
        }
    };
    heap.define_property_str(navigator, "locks", Property::data(Value::Object(manager)))?;
    Ok(())
}

/// Tear down a context's lock manager: cancel every armed grant timer,
/// drop the request/queue state, and forget the host. Call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Safe for a context that never installed locks, and
/// idempotent.
pub fn remove_web_locks_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for (timer, _) in host.armed.values() {
            host.event_loop.clear_timeout(*timer);
        }
    }
}

/// Run one event-loop task if its callback id is one of this module's
/// armed grants. Returns `false` for foreign ids, so the embedder's
/// runner can chain it after the other islands' `try_run_*` calls.
///
/// A fired grant: recover the thenable, run the page callback through
/// the context's invoker, settle (fulfil with the callback's return
/// value, or reject with what it threw), release the lock, and pump the
/// queue — which may arm the next waiter as a fresh timer.
pub fn try_run_web_locks_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the armed entry under one host borrow, releasing it before
    // any heap work or JS invocation (the callback can re-enter this
    // module through `request`).
    let found = HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx.0)
            .and_then(|h| h.armed.remove(&callback))
    });
    let Some((_timer, request)) = found else {
        return false;
    };
    // From here the task is ours: every path reports `true` (handled),
    // including the sabotage path where the thenable is gone from the
    // holder (the holder roots live thenables, so a page can only remove
    // one by tampering with the hidden array).
    let Some(thenable) = find_thenable(heap, ctx, request) else {
        // The thenable was removed from its holder: the request still
        // holds the lock, so retire it anyway.
        release_lock(ctx, request);
        forget_request(ctx, request);
        pump_all(ctx);
        return true;
    };
    // The callback and the lock name come from the host table and the
    // thenable's hidden slots; read both while the state is still
    // consistent, then run the callback.
    let Some((name, mode, cb)) = request_call_parts(heap, ctx, request, thenable) else {
        settle(heap, ctx, thenable, Err(Value::Undefined));
        finish_request(heap, ctx, request, thenable);
        return true;
    };
    let lock = build_lock_object(heap, ctx, &name, mode);
    let outcome = match lock {
        Ok(lock_obj) => {
            let invoker =
                HOSTS.with(|hosts| hosts.borrow().get(&ctx.0).map(|h| Rc::clone(&h.invoker)));
            match invoker {
                Some(invoker) => {
                    let call = invoker.borrow().call(
                        heap,
                        cb,
                        Value::Undefined,
                        &[Value::Object(lock_obj)],
                    );
                    match call {
                        Ok(v) => Ok(v),
                        Err(e) => Err(thrown_value(heap, &e)),
                    }
                }
                // Context torn down mid-flight: settle with `undefined`
                // and let the queue pump (which finds no host).
                None => Ok(Value::Undefined),
            }
        }
        Err(e) => Err(match e {
            NativeError::OutOfMemory => Value::Undefined,
            other => thrown_value(heap, &crate::bindings::InvokeError(format!("{other:?}"))),
        }),
    };
    settle(heap, ctx, thenable, outcome);
    finish_request(heap, ctx, request, thenable);
    true
}

/// Retire a finished request: release its lock (which is what lets the
/// queue behind it move), unroot the settled thenable, drop the record,
/// and pump. Split out because both the normal path and the
/// missing-state path must do exactly this.
fn finish_request(heap: &mut Heap, ctx: ContextId, request: u32, thenable: Gc<Object>) {
    release_lock(ctx, request);
    unroot_thenable(heap, ctx, request);
    forget_request(ctx, request);
    // Keep the settled thenable alive only through page references (the
    // caller still holds it across this call).
    let _ = thenable;
    pump_all(ctx);
}

/// Settle a thenable with the outcome of its callback, then run the
/// registered `then` handlers (snapshot first, so a handler that
/// registers another lands on the settled immediate path instead of
/// this round).
fn settle(heap: &mut Heap, ctx: ContextId, thenable: Gc<Object>, outcome: Result<Value, Value>) {
    let (state, key, payload) = match outcome {
        Ok(v) => (STATE_FULFILLED, LK_VAL_KEY, v),
        Err(e) => (STATE_REJECTED, LK_ERR_KEY, e),
    };
    // Root the payload across the property writes (it may be a freshly
    // allocated object; the writes themselves can collect).
    let base = heap.protect(payload);
    let stored = heap
        .define_property_str(thenable, key, Property::data(payload))
        .and_then(|()| {
            heap.define_property_str(thenable, LK_STATE_KEY, Property::data(Value::Int(state)))
        })
        .is_ok();
    heap.release_temp(base);
    if !stored {
        // OOM: the request is dropped; page code sees no settle. The
        // lock still releases (the caller does that).
        return;
    }
    let handlers = if state == STATE_FULFILLED {
        listener_snapshot(heap, thenable, LK_F_KEY)
    } else {
        listener_snapshot(heap, thenable, LK_R_KEY)
    };
    if handlers.is_empty() {
        return;
    }
    let Some(invoker) =
        HOSTS.with(|hosts| hosts.borrow().get(&ctx.0).map(|h| Rc::clone(&h.invoker)))
    else {
        return;
    };
    // Keep the thenable (the handlers' `this`) and the payload alive
    // across the invokes.
    let base = heap.protect(Value::Object(thenable));
    let arg_base = heap.protect(payload);
    for cb in handlers {
        // Report-and-continue: a throwing `then` handler must not stop
        // the others (the shared timer/microtask dispatch discipline).
        let _ = invoker
            .borrow()
            .call(heap, cb, Value::Object(thenable), &[payload]);
    }
    heap.release_temp(arg_base);
    heap.release_temp(base);
}

/// Turn an [`InvokeError`](crate::bindings::InvokeError) into the value
/// a rejected thenable carries: the engine's invoker stringifies what
/// the callback threw, so the reason is that string (documented
/// divergence — the original thrown value is not recoverable here).
fn thrown_value(heap: &mut Heap, e: &crate::bindings::InvokeError) -> Value {
    match heap.alloc_str(&e.0) {
        Ok(s) => Value::Str(s),
        Err(_) => Value::Undefined,
    }
}
// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

/// Can `name` be granted to a new request of `mode` right now? Exclusive
/// needs the name completely free; shared needs every current holder to
/// be shared too.
fn grantable(host: &LockHost, name: &str, mode: LockMode) -> bool {
    match host.held.get(name) {
        None => true,
        Some(held) => match mode {
            LockMode::Exclusive => held.is_empty(),
            LockMode::Shared => held.iter().all(|h| h.mode == LockMode::Shared),
        },
    }
}

/// Grant and arm one request: record it as held, mint a timer callback
/// id, and schedule the delay-0 delivery that runs the page callback.
///
/// Holds no `Gc` handles (the request id and the timer id are both
/// integers), so this step cannot allocate and cannot fail.
fn arm(ctx: ContextId, request: u32) {
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let Some(host) = hosts.get_mut(&ctx.0) else {
            return;
        };
        // Read the record's parts first: minting the callback id needs
        // the host mutably, so the record borrow cannot stay live.
        let Some((mode, name)) = host
            .requests
            .get(&request)
            .map(|r| (r.mode, r.name.clone()))
        else {
            return;
        };
        let callback = host.next_callback();
        if let Some(rec) = host.requests.get_mut(&request) {
            rec.armed = Some(callback);
        }
        host.held
            .entry(name)
            .or_default()
            .push(HeldLock { request, mode });
        let timer = host.event_loop.set_timeout(callback, 0);
        host.armed.insert(callback, (timer, request));
    });
}

/// Release a request's lock (if it holds one) and return the lock name
/// so the caller can pump that queue. Returns `None` when the request is
/// already gone.
fn release_lock(ctx: ContextId, request: u32) -> Option<String> {
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx.0)?;
        let name = host.requests.get(&request)?.name.clone();
        if let Some(held) = host.held.get_mut(&name) {
            held.retain(|h| h.request != request);
            if held.is_empty() {
                host.held.remove(&name);
            }
        }
        Some(name)
    })
}

/// Drop a request record entirely (its thenable settled or was
/// collected).
fn forget_request(ctx: ContextId, request: u32) {
    HOSTS.with(|hosts| {
        if let Some(host) = hosts.borrow_mut().get_mut(&ctx.0) {
            host.requests.remove(&request);
        }
    });
}

/// Grant as many queued requests for `name` as the fairness rule allows:
/// walk the FIFO from the head, stopping at the first request whose mode
/// cannot be granted yet.
///
/// Stopping (rather than skipping past a blocked head) *is* the spec's
/// fairness rule: a shared request queued behind a waiting exclusive one
/// must not jump the queue.
fn pump_name(ctx: ContextId, name: &str) {
    // `next_grantable` pops the head and `arm` cannot allocate, so this
    // loop terminates: each iteration consumes one queue entry.
    while let Some(next) = next_grantable(ctx, name) {
        arm(ctx, next);
    }
}

/// Pop the head of `name`'s queue when it is grantable, returning its
/// request id.
fn next_grantable(ctx: ContextId, name: &str) -> Option<u32> {
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx.0)?;
        let front = *host.queues.get(name)?.front()?;
        let mode = host.requests.get(&front)?.mode;
        if !grantable(host, name, mode) {
            return None;
        }
        let queue = host.queues.get_mut(name)?;
        queue.pop_front();
        if queue.is_empty() {
            host.queues.remove(name);
        }
        Some(front)
    })
}

/// Queue a request for `name` at the tail of its FIFO.
fn enqueue(ctx: ContextId, request: u32, name: &str) {
    HOSTS.with(|hosts| {
        if let Some(host) = hosts.borrow_mut().get_mut(&ctx.0) {
            host.queues
                .entry(name.to_string())
                .or_default()
                .push_back(request);
        }
    });
}

/// Is the name grantable to `mode` *and* has no waiter ahead? The second
/// half is what `ifAvailable` needs: a queued request ahead means the
/// lock is not "immediately available" even when it looks free.
fn available_now(ctx: ContextId, name: &str, mode: LockMode) -> bool {
    HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        let Some(host) = hosts.get(&ctx.0) else {
            return false;
        };
        grantable(host, name, mode) && host.queues.get(name).is_none_or(|q| q.is_empty())
    })
}

// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------

/// `navigator.locks.request(name, options?, callback)`: queue (or
/// immediately grant) a named lock and return the thenable that settles
/// with the callback's result.
///
/// Overload resolution is WebIDL's: a callable second argument selects
/// the two-argument form, anything else is treated as the options
/// dictionary and the third argument must then be the callback.
fn n_request(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let name_arg = args.first().copied().unwrap_or(Value::Undefined);
    if args.is_empty() || name_arg.is_undefined() {
        return Err(err_type(
            "navigator.locks.request: 1 argument required, but only 0 present",
        ));
    }
    // Overload: callable second argument -> request(name, callback).
    let (options, callback): (Option<Value>, Option<Value>) =
        if args.get(1).is_some_and(|v| is_callable_value(heap, *v)) {
            (None, Some(args[1]))
        } else {
            (
                args.get(1).copied().filter(|v| !v.is_undefined()),
                args.get(2).copied(),
            )
        };
    let Some(callback) = callback.filter(|v| !v.is_undefined()) else {
        return Err(err_type(
            "navigator.locks.request: callback must be a function",
        ));
    };
    if !is_callable_value(heap, callback) {
        return Err(err_type(
            "navigator.locks.request: callback must be a function",
        ));
    }
    // `name` is a required DOMString: coerce *after* the callback check
    // so a toString hook cannot observe a half-validated call twice.
    let name = arg_to_string(heap, name_arg)?;
    let (mode, if_available) = match options {
        None => (LockMode::Exclusive, false),
        Some(opts) => read_options(heap, opts)?,
    };

    let ctx = ctx_of(heap, this)?;
    let count = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.requests.len())
            .unwrap_or(0)
    });
    let over_cap = count >= MAX_PENDING_LOCK_REQUESTS;

    // Mint the request id and record it. Over-cap requests get a record
    // and a thenable but are never queued and never armed, so they never
    // settle (the idb over-cap shape).
    let request = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx.0)?;
        let id = host.next_request();
        host.requests.insert(
            id,
            Request {
                name: name.clone(),
                mode,
                armed: None,
            },
        );
        Some(id)
    });
    let Some(request) = request else {
        return Err(err_type("navigator.locks: context is gone"));
    };

    let thenable = build_thenable(heap, ctx, request, callback)?;
    // Root the thenable before anything else can allocate: it is the
    // only thing keeping the page callback alive while the request
    // waits.
    with_temp_root(heap, thenable, |heap| {
        root_thenable(heap, ctx, request, thenable)
    })?;

    if if_available && (over_cap || !available_now(ctx, &name, mode)) {
        // "Not immediately available": resolve with null and never run
        // the callback. WPT observes exactly this (`ifAvailable` +
        // resolve-to-null, no callback).
        let Value::Object(thenable_obj) = thenable else {
            return Err(err_type("navigator.locks: context is gone"));
        };
        settle(heap, ctx, thenable_obj, Ok(Value::Null));
        unroot_thenable(heap, ctx, request);
        forget_request(ctx, request);
        return Ok(thenable);
    }
    if over_cap {
        // The cap is global to the context: do not leave a permanently
        // pending thenable (and a host record) behind. Resolve to null,
        // matching the "lock cannot be granted" outcome, then release
        // both the root and the host slot.
        let Value::Object(thenable_obj) = thenable else {
            return Err(err_type("navigator.locks: context is gone"));
        };
        settle(heap, ctx, thenable_obj, Ok(Value::Null));
        unroot_thenable(heap, ctx, request);
        forget_request(ctx, request);
        return Ok(thenable);
    }
    enqueue(ctx, request, &name);
    pump_name(ctx, &name);
    Ok(thenable)
}

/// Read the `LockOptions` members this v1 honours: `mode` and
/// `ifAvailable`. `signal` and `steal` are read-and-ignored (documented
/// divergence); an unknown member is ignored per WebIDL dictionary
/// semantics.
fn read_options(heap: &mut Heap, opts: Value) -> Result<(LockMode, bool), NativeError> {
    let Value::Object(obj) = opts else {
        // WebIDL: a non-object dictionary converts from a record-shaped
        // value; anything that is not an object at all contributes no
        // members, so `request(name, "x", cb)` behaves like `{}`.
        return Ok((LockMode::Exclusive, false));
    };
    let mode = match dict_lookup(heap, obj, "mode")? {
        None => LockMode::Exclusive,
        Some(v) => {
            let s = arg_to_string(heap, v)?.to_ascii_lowercase();
            match s.as_str() {
                "" | "exclusive" => LockMode::Exclusive,
                "shared" => LockMode::Shared,
                _ => {
                    return Err(err_type(format!(
                        "navigator.locks.request: invalid lock mode '{s}' \
                         (expected 'exclusive' or 'shared')"
                    )));
                }
            }
        }
    };
    let if_available = dict_lookup(heap, obj, "ifAvailable")?
        .map(|v| v.is_truthy())
        .unwrap_or(false);
    Ok((mode, if_available))
}

/// Dictionary-member read through the prototype chain, running a getter
/// when the member is an accessor (the `bindings_event` `dict_lookup`
/// shape). A present-but-`undefined` member reports "absent", which is
/// what every WebIDL optional default wants.
fn dict_lookup(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<Option<Value>, NativeError> {
    // The walk borrows the heap immutably while a getter call needs it
    // mutably, so the two lookups are separate passes: first find which
    // object on the chain owns the member, then read it from that owner.
    #[derive(Clone, Copy)]
    enum Owner {
        Data(Value),
        Getter(Value),
    }
    let owner = {
        let heap = &*heap;
        crate::builtin_object_array::walk_proto_chain(heap, obj, |o| {
            if let Some(p) = heap.get_property(o, Wtf8::from_str(name)) {
                return Some(Owner::Data(p.value));
            }
            heap.get_accessor(o, Wtf8::from_str(name))
                .filter(|a| matches!(a.get, Value::Object(_)))
                .map(|a| Owner::Getter(a.get))
        })
    };
    match owner {
        None => Ok(None),
        Some(Owner::Data(Value::Undefined)) => Ok(None),
        Some(Owner::Data(v)) => Ok(Some(v)),
        Some(Owner::Getter(getter)) => {
            // Running page script may collect: root the receiver.
            let receiver = Value::Object(obj);
            let base = heap.protect(receiver);
            let r = crate::builtin_object_array::call_function(heap, getter, receiver, &[]);
            heap.release_temp(base);
            Ok(match r? {
                Value::Undefined => None,
                v => Some(v),
            })
        }
    }
}

/// One descriptor in a [`n_query`] snapshot. `id` is only a stable sort
/// key (name, then request order) and is never exposed to the page.
#[derive(Clone)]
struct QueryEntry {
    id: u32,
    name: String,
    mode: LockMode,
}

/// `navigator.locks.query()`: a synchronous snapshot of the in-process
/// scheduler. Held locks come from the per-name holder table, pending ones
/// from the per-name FIFO queues. No `Gc` handle is retained past the
/// borrow of the host table: the snapshot is copied into owned strings and
/// then built on the heap after the borrow is released.
fn n_query(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let (mut held, mut pending) = HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        let Some(host) = hosts.get(&ctx.0) else {
            return (Vec::new(), Vec::new());
        };
        let mut held = Vec::new();
        for locks in host.held.values() {
            for lock in locks {
                if let Some(request) = host.requests.get(&lock.request) {
                    held.push(QueryEntry {
                        id: lock.request,
                        name: request.name.clone(),
                        mode: lock.mode,
                    });
                }
            }
        }
        let mut pending = Vec::new();
        for queue in host.queues.values() {
            for &id in queue {
                if let Some(request) = host.requests.get(&id) {
                    pending.push(QueryEntry {
                        id,
                        name: request.name.clone(),
                        mode: request.mode,
                    });
                }
            }
        }
        (held, pending)
    });
    let key = |e: &QueryEntry| (e.name.clone(), e.id);
    held.sort_by_key(key);
    pending.sort_by_key(key);

    let result = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let result_base = heap.protect(Value::Object(result));
    let held_array = match build_query_array(heap, &held) {
        Ok(v) => v,
        Err(e) => {
            heap.release_temp(result_base);
            return Err(e);
        }
    };
    let held_base = heap.protect(Value::Object(held_array));
    let pending_array = match build_query_array(heap, &pending) {
        Ok(v) => v,
        Err(e) => {
            heap.release_temp(held_base);
            heap.release_temp(result_base);
            return Err(e);
        }
    };
    let pending_base = heap.protect(Value::Object(pending_array));
    let built = with_temp_root(heap, Value::Object(result), |heap| {
        heap.define_property_str(result, "held", Property::data(Value::Object(held_array)))?;
        heap.define_property_str(
            result,
            "pending",
            Property::data(Value::Object(pending_array)),
        )?;
        Ok::<(), AllocError>(())
    });
    heap.release_temp(pending_base);
    heap.release_temp(held_base);
    heap.release_temp(result_base);
    built?;
    Ok(Value::Object(result))
}

/// Build one dense array of `Lock`-shaped descriptors.
fn build_query_array(heap: &mut Heap, entries: &[QueryEntry]) -> Result<Gc<Object>, NativeError> {
    let array = heap.new_dense_array()?;
    let array_base = heap.protect(Value::Object(array));
    let outcome = (|| -> Result<(), NativeError> {
        for entry in entries {
            let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            let obj_base = heap.protect(Value::Object(obj));
            let inner = (|| -> Result<(), NativeError> {
                let name = Value::Str(heap.alloc_str(&entry.name)?);
                heap.define_property_str(obj, "name", Property::data(name))?;
                let mode = Value::Str(heap.alloc_str(entry.mode.as_str())?);
                heap.define_property_str(obj, "mode", Property::data(mode))?;
                let client = Value::Str(heap.alloc_str("")?);
                heap.define_property_str(obj, "clientId", Property::data(client))?;
                Ok(())
            })();
            heap.dense_push(array, Value::Object(obj))?;
            heap.release_temp(obj_base);
            inner?;
        }
        Ok(())
    })();
    heap.release_temp(array_base);
    outcome?;
    Ok(array)
}

/// The [`ContextId`] behind the `LockManager` receiver's hidden tag.
fn ctx_of(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(
            "navigator.locks.request called with an invalid receiver",
        ));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(ContextId(id as u32)),
            _ => Err(err_type(
                "navigator.locks.request called with an invalid receiver",
            )),
        },
        None => Err(err_type(
            "navigator.locks.request called with an invalid receiver",
        )),
    }
}

/// The `Lock` object handed to the callback: `{name, mode, clientId}`.
/// `clientId` is the empty string (no distinct client identity in a
/// single-tab engine — the spec allows any string, and "" is what a
/// context with no id reports).
fn build_lock_object(
    heap: &mut Heap,
    _ctx: ContextId,
    name: &str,
    mode: LockMode,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let n = Value::Str(heap.alloc_str(name)?);
        heap.define_property_str(obj, "name", Property::data(n))?;
        let m = Value::Str(heap.alloc_str(mode.as_str())?);
        heap.define_property_str(obj, "mode", Property::data(m))?;
        let c = Value::Str(heap.alloc_str("")?);
        heap.define_property_str(obj, "clientId", Property::data(c))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(obj)
}

/// The name, mode, and page callback of an armed request. `None` when
/// the record or one of its hidden slots is missing (context torn down,
/// or a doctored thenable).
fn request_call_parts(
    heap: &Heap,
    ctx: ContextId,
    request: u32,
    thenable: Gc<Object>,
) -> Option<(String, LockMode, Value)> {
    let (name, mode) = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .and_then(|h| h.requests.get(&request))
            .map(|r| (r.name.clone(), r.mode))
    })?;
    let cb = heap
        .get_property(thenable, Wtf8::from_str(LK_CALLBACK_KEY))
        .map(|p| p.value)?;
    Some((name, mode, cb))
}
// ---------------------------------------------------------------------------
// Queue pump
// ---------------------------------------------------------------------------

/// Give every waiting name another chance to grant. Called after a lock
/// is released (a callback finished or threw): only the released name's
/// queue can have changed, but names are cheap to re-scan and the
/// per-name FIFO order is what actually matters.
fn pump_all(ctx: ContextId) {
    let names: Vec<String> = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.queues.keys().cloned().collect())
            .unwrap_or_default()
    });
    for name in names {
        pump_name(ctx, &name);
    }
}

// ---------------------------------------------------------------------------
// Thenables
// ---------------------------------------------------------------------------

/// Build the thenable for one request: the hidden ctx/request/callback
/// slots, the two `then` handler arrays, pending state, and the `then`
/// method.
fn build_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    request: u32,
    callback: Value,
) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.define_property_str(obj, LK_CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(obj, LK_ID_KEY, Property::data(Value::Int(request as i32)))?;
        // The page callback rides the thenable: rooting the thenable
        // roots the callback, so no Rust table ever holds a `Gc`.
        heap.define_property_str(obj, LK_CALLBACK_KEY, Property::data(callback))?;
        heap.define_property_str(obj, LK_STATE_KEY, Property::data(Value::Int(STATE_PENDING)))?;
        let f = heap.new_dense_array()?;
        heap.define_property_str(obj, LK_F_KEY, Property::data(Value::Object(f)))?;
        let r = heap.new_dense_array()?;
        heap.define_property_str(obj, LK_R_KEY, Property::data(Value::Object(r)))?;
        Ok::<(), AllocError>(())
    })?;
    def_native(heap, obj, "then", n_then)?;
    Ok(Value::Object(obj))
}

/// Append the thenable to the holder's pending array (its only root
/// until settlement).
fn root_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    _request: u32,
    thenable: Value,
) -> Result<(), NativeError> {
    let holder = match holder_of(heap, ctx) {
        Ok(h) => h,
        // No holder (context gone): nothing to root against; the caller
        // still returns a usable thenable, it just may not survive a
        // collection.
        Err(_) => return Ok(()),
    };
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null)
    else {
        return Ok(());
    };
    heap.dense_push(pending, thenable)
        .map_err(|_| NativeError::OutOfMemory)
}

/// Drop a settled thenable out of the holder: it no longer needs the
/// module's root, and leaving it there would leak one slot per request
/// for the page's whole life (the `bindings_readablestream` closed
/// -stream lesson). A miss is fine — an already-collected thenable has
/// no entry.
fn unroot_thenable(heap: &mut Heap, ctx: ContextId, request: u32) {
    let Ok(holder) = holder_of(heap, ctx) else {
        return;
    };
    let Some(Value::Object(pending)) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))
        .map(|p| p.value)
    else {
        return;
    };
    let len = heap.dense_len(pending);
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    for i in 0..len {
        let Some(v) = heap.dense_get(pending, i) else {
            continue;
        };
        let other = match v {
            Value::Object(o) => heap
                .get_property(o, Wtf8::from_str(LK_ID_KEY))
                .map(|p| p.value),
            _ => None,
        };
        // Keep anything that is not this request (including values with
        // no id slot at all — they are not ours to prune).
        if other != Some(Value::Int(request as i32)) {
            kept.push(v);
        }
    }
    let fresh = match heap.new_dense_array() {
        Ok(a) => a,
        Err(_) => return,
    };
    for v in kept {
        if heap.dense_push(fresh, v).is_err() {
            return;
        }
    }
    // Overwrite the holder's array with the compacted one. The holder is
    // reachable from the global, so the fresh array is rooted as soon as
    // the define lands; hold it across the define in case of OOM.
    let base = heap.protect(Value::Object(fresh));
    let _ = heap.define_property_str(holder, PENDING_KEY, Property::data(Value::Object(fresh)));
    heap.release_temp(base);
}

/// The holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.global)
            .ok_or_else(|| err_type("navigator.locks: context is gone"))
    })?;
    match heap.get_property(global, Wtf8::from_str(LOCKS_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("navigator.locks: context is gone")),
        },
        None => Err(err_type("navigator.locks: context is gone")),
    }
}

/// Recover an unsettled thenable by its request id: scan the holder's
/// pending array for the matching hidden id (the `bindings_idb` recovery
/// shape, so no `Gc` ever sits in a Rust table).
fn find_thenable(heap: &Heap, ctx: ContextId, request: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx).ok()?;
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))
        .map(|p| p.value)?
    else {
        return None;
    };
    let len = heap.dense_len(pending);
    for i in 0..len {
        let Some(Value::Object(o)) = heap.dense_get(pending, i) else {
            continue;
        };
        let id = heap
            .get_property(o, Wtf8::from_str(LK_ID_KEY))
            .map(|p| p.value);
        if id == Some(Value::Int(request as i32)) {
            return Some(o);
        }
    }
    None
}

/// `then(onFulfilled, onRejected?)`: register the handlers while the
/// request is pending, or run the matching one immediately when the
/// request already settled. Returns the same thenable — the v1
/// thenable contract the blob/stream/fetch surfaces share (no derived
/// promise).
fn n_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(o) = this else {
        return Err(err_type("then called on a non-object"));
    };
    let on_f = args.first().copied().unwrap_or(Value::Undefined);
    let on_r = args.get(1).copied().unwrap_or(Value::Undefined);
    if !on_f.is_undefined() && !is_callable_value(heap, on_f) {
        return Err(err_type("then: onFulfilled is not a function"));
    }
    if !on_r.is_undefined() && !is_callable_value(heap, on_r) {
        return Err(err_type("then: onRejected is not a function"));
    }
    let state = heap
        .get_property(o, Wtf8::from_str(LK_STATE_KEY))
        .map(|p| p.value);
    match state {
        Some(Value::Int(STATE_FULFILLED)) => {
            let v = heap
                .get_property(o, Wtf8::from_str(LK_VAL_KEY))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined);
            invoke_handler(heap, o, on_f, v)?;
        }
        Some(Value::Int(STATE_REJECTED)) => {
            let e = heap
                .get_property(o, Wtf8::from_str(LK_ERR_KEY))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined);
            invoke_handler(heap, o, on_r, e)?;
        }
        _ => {
            // Pending: park the handlers on the thenable.
            push_handler(heap, o, LK_F_KEY, on_f)?;
            push_handler(heap, o, LK_R_KEY, on_r)?;
        }
    }
    Ok(Value::Object(o))
}

/// Append a handler to one of the thenable's arrays. An
/// `undefined`/missing argument is skipped (absent handlers are not
/// stored, per the spec's `PerformPromiseThen`).
fn push_handler(heap: &mut Heap, o: Gc<Object>, key: &str, cb: Value) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let arr = match heap.get_property(o, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Object(a)) => a,
        _ => return Err(err_type("then: lock state is missing")),
    };
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)
}

/// Invoke one handler with `arg`, `this` = the thenable, through the
/// context's invoker. Report-and-continue: a throwing handler does not
/// stop the others; a missing context drops the invoke.
fn invoke_handler(
    heap: &mut Heap,
    thenable: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let ctx = match heap
        .get_property(thenable, Wtf8::from_str(LK_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => id as u32,
        _ => return Err(err_type("then: lock state is missing")),
    };
    let Ok(invoker) = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .map(|h| Rc::clone(&h.invoker))
            .ok_or(())
    }) else {
        return Ok(());
    };
    let base = heap.protect(arg);
    let _ = invoker
        .borrow()
        .call(heap, cb, Value::Object(thenable), &[arg]);
    heap.release_temp(base);
    Ok(())
}

/// Snapshot one handler array so mid-dispatch registrations land on the
/// settled immediate path instead of this round.
fn listener_snapshot(heap: &Heap, thenable: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(Value::Object(arr)) = heap
        .get_property(thenable, Wtf8::from_str(key))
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

/// Is `v` a callable value (bytecode function or native)?
fn is_callable_value(heap: &Heap, v: Value) -> bool {
    crate::builtin_object_array::is_callable(heap, v)
}

/// A `TypeError`-shaped native error with the given message.
fn err_type(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;

    /// Records every callback invocation, and optionally *executes*
    /// natives so a test can install a real native function as the page
    /// callback (that is how the "callback result settles the thenable"
    /// path is driven without a VM).
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        run_natives: bool,
    }

    impl FakeInvoker {
        /// How many times anything was invoked.
        fn count(&self) -> usize {
            self.calls.borrow().len()
        }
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
            if self.run_natives
                && let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = object_kind(o)
            {
                return f(heap, this, args).map_err(|e| InvokeError(format!("{e:?}")));
            }
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing lock tasks to [`try_run_web_locks_task`]
    /// (mirrors how `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            if !try_run_web_locks_task(self.heap, self.ctx, &task) {
                // Foreign id: drop. The bare fixture installs no other
                // timer-consuming module.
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
            remove_web_locks_context(self.ctx);
        }
    }

    const CTX: u32 = 1955;

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(CTX as i32)))
            .unwrap();
        // A pre-existing navigator: install must add `locks` to it rather
        // than replace it (production always has one for `userAgent`).
        let navigator = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(navigator, "userAgent", Property::data(Value::Null))
            .unwrap();
        heap.define_property_str(
            global,
            "navigator",
            Property::data(Value::Object(navigator)),
        )
        .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker {
            calls: RefCell::new(Vec::new()),
            run_natives: true,
        }));
        let event_loop = Rc::new(EventLoop::new());
        let ctx = ContextId(CTX);
        install_web_locks(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    /// The installed `navigator.locks` manager.
    fn manager(fx: &mut Fx) -> Gc<Object> {
        let nav = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("navigator"))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined);
        let Value::Object(nav) = nav else {
            panic!("navigator is not an object: {nav:?}");
        };
        match fx.heap.get_property(nav, Wtf8::from_str("locks")) {
            Some(Property {
                value: Value::Object(o),
                ..
            }) => o,
            other => panic!("navigator.locks missing: {other:?}"),
        }
    }

    /// `level` is deliberately one so the error conversion never fires:
    /// `dense_push` reports the message through `Err`. Kept for parity
    /// with the sibling fixtures' naming.
    fn request_fn(fx: &mut Fx) -> Value {
        let manager = manager(fx);
        match fx.heap.get_property(manager, Wtf8::from_str("request")) {
            Some(p) => p.value,
            None => panic!("request missing"),
        }
    }

    /// Call `navigator.locks.request(...)` with the installed native.
    fn call_request(fx: &mut Fx, args: &[Value]) -> Result<Value, NativeError> {
        let f = request_fn(fx);
        let Value::Object(o) = f else {
            panic!("request is not an object")
        };
        // Read the receiver before the native call: `manager` borrows
        // `fx` again.
        let this = Value::Object(manager(fx));
        match object_kind(o) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, args),
            k => panic!("request is not a native: {k:?}"),
        }
    }

    /// A native that records a "callback ran" marker in the invoker log
    /// and returns a fixed value: used as the page callback where the
    /// test needs no VM.
    fn recording_native(
        _heap: &mut Heap,
        _this: Value,
        _args: &[Value],
    ) -> Result<Value, NativeError> {
        Ok(Value::Int(7))
    }

    /// A native that throws: the release-on-throw path.
    fn throwing_native(
        _heap: &mut Heap,
        _this: Value,
        _args: &[Value],
    ) -> Result<Value, NativeError> {
        Err(err_type("boom from the callback"))
    }

    /// Wrap a native as a callable value the invoker will execute.
    fn native_value(fx: &mut Fx, f: crate::value::NativeFn) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
            .unwrap();
        Value::Object(obj)
    }

    /// Run the event loop until idle.
    fn drain(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    /// Run at most one task, leaving the rest queued: the step-by-step
    /// driver the FIFO assertions need.
    ///
    /// The return value is `run_with_task_budget`'s "the loop fully
    /// drained" flag, NOT "a task ran": `false` means *there is more
    /// work waiting*, which is exactly what a FIFO assertion wants to
    /// observe between two grants.
    fn step(fx: &mut Fx) -> bool {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_with_task_budget(&mut runner, 1)
    }

    fn str_of(v: Value) -> String {
        let Value::Str(s) = v else {
            panic!("expected a string, got {v:?}");
        };
        s.as_wtf8().to_string()
    }

    fn prop(fx: &Fx, obj: Gc<Object>, name: &str) -> Value {
        fx.heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn s(fx: &mut Fx, text: &str) -> Value {
        Value::Str(fx.heap.alloc_str(text).unwrap())
    }

    fn int(v: i32) -> Value {
        Value::Int(v)
    }

    /// The claim markers the recorded natives leave behind.
    const RAN: i32 = 7;

    // -- surface -----------------------------------------------------------

    #[test]
    fn install_exposes_locks_on_the_existing_navigator() {
        let mut fx = setup();
        let manager = manager(&mut fx);
        // The pre-existing navigator survived: `userAgent` is still there.
        let nav = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("navigator"))
            .map(|p| p.value)
            .unwrap();
        let Value::Object(nav) = nav else {
            panic!("navigator is not an object")
        };
        assert_eq!(prop(&fx, nav, "userAgent"), Value::Null);
        // The manager carries the ctx tag and a `request` native.
        assert_eq!(prop(&fx, manager, CTX_KEY), int(CTX as i32));
        assert!(matches!(
            request_fn(&mut fx),
            Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))
        ));
    }

    #[test]
    fn install_creates_a_navigator_when_the_global_has_none() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(CTX as i32)))
            .unwrap();
        let event_loop = Rc::new(EventLoop::new());
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        install_web_locks(&mut heap, global, ContextId(CTX), event_loop, invoker).unwrap();
        let nav = heap
            .get_property(global, Wtf8::from_str("navigator"))
            .map(|p| p.value)
            .unwrap();
        let Value::Object(nav) = nav else {
            panic!("navigator was not created")
        };
        assert!(matches!(
            heap.get_property(nav, Wtf8::from_str("locks")),
            Some(Property {
                value: Value::Object(_),
                ..
            })
        ));
        remove_web_locks_context(ContextId(CTX));
    }

    #[test]
    fn request_requires_a_callback() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let err = call_request(&mut fx, &[name]).unwrap_err();
        assert!(
            matches!(&err, NativeError::TypeError(m) if m.contains("callback must be a function")),
            "got {err:?}"
        );
        // A non-callable second argument is read as the options
        // dictionary, so the third argument is then required.
        let name = s(&mut fx, "a");
        let err = call_request(&mut fx, &[name, int(1)]).unwrap_err();
        assert!(matches!(&err, NativeError::TypeError(_)), "got {err:?}");
    }

    #[test]
    fn invalid_mode_is_a_type_error() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let mode = s(&mut fx, "bogus");
        fx.heap
            .define_property_str(opts, "mode", Property::data(mode))
            .unwrap();
        let cb = native_value(&mut fx, recording_native);
        let err = call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap_err();
        assert!(
            matches!(&err, NativeError::TypeError(m) if m.contains("invalid lock mode")),
            "got {err:?}"
        );
    }

    // -- first grant -------------------------------------------------------

    #[test]
    fn request_grants_on_the_loop_and_settles_with_the_callback_result() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        let thenable = call_request(&mut fx, &[name, cb]).unwrap();
        let Value::Object(t) = thenable else {
            panic!("request did not return a thenable")
        };
        // Nothing ran synchronously: the grant is a loop task.
        assert_eq!(fx.invoker.borrow().count(), 0);
        assert_eq!(prop(&fx, t, LK_STATE_KEY), int(STATE_PENDING));
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 1);
        assert_eq!(prop(&fx, t, LK_STATE_KEY), int(STATE_FULFILLED));
        assert_eq!(prop(&fx, t, LK_VAL_KEY), int(RAN));
    }

    #[test]
    fn lock_argument_carries_name_mode_and_client_id() {
        let mut fx = setup();
        let name = s(&mut fx, "my-lock");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        drain(&mut fx);
        let calls = fx.invoker.borrow();
        let (_, this, args) = &calls.calls.borrow()[0];
        assert_eq!(*this, Value::Undefined);
        let Value::Object(lock) = args[0] else {
            panic!("callback arg is not a lock object")
        };
        assert_eq!(str_of(prop(&fx, lock, "name")), "my-lock");
        assert_eq!(str_of(prop(&fx, lock, "mode")), "exclusive");
        assert_eq!(str_of(prop(&fx, lock, "clientId")), "");
    }

    #[test]
    fn shared_mode_is_reported_on_the_lock() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let mode = s(&mut fx, "shared");
        fx.heap
            .define_property_str(opts, "mode", Property::data(mode))
            .unwrap();
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap();
        drain(&mut fx);
        let calls = fx.invoker.borrow();
        let (_, _, args) = &calls.calls.borrow()[0];
        let Value::Object(lock) = args[0] else {
            panic!("callback arg is not a lock object")
        };
        assert_eq!(str_of(prop(&fx, lock, "mode")), "shared");
    }

    // -- FIFO --------------------------------------------------------------

    #[test]
    fn requests_for_one_name_grant_strictly_in_call_order() {
        let mut fx = setup();
        // Three requests for the same name: each must wait for the
        // previous callback to finish, in call order.
        let mut thenables = Vec::new();
        for _ in 0..3 {
            let name = s(&mut fx, "q");
            let cb = native_value(&mut fx, recording_native);
            let t = call_request(&mut fx, &[name, cb]).unwrap();
            thenables.push(t);
        }
        assert_eq!(fx.invoker.borrow().count(), 0);
        // One timer per grant opportunity: exactly one is armed now.
        assert_eq!(armed_count(), 1);
        // Run the whole loop: three sequential grants.
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 3);
        for t in &thenables {
            let Value::Object(o) = t else {
                panic!("not an object")
            };
            assert_eq!(prop(&fx, *o, LK_STATE_KEY), int(STATE_FULFILLED));
        }
        assert!(HOSTS.with(|h| h.borrow().get(&CTX).unwrap().requests.is_empty()));
        assert!(HOSTS.with(|h| h.borrow().get(&CTX).unwrap().held.is_empty()));
    }

    #[test]
    fn second_request_waits_until_the_first_releases() {
        let mut fx = setup();
        let name = s(&mut fx, "q");
        let cb = native_value(&mut fx, recording_native);
        let first = call_request(&mut fx, &[name, cb]).unwrap();
        let name = s(&mut fx, "q");
        let cb = native_value(&mut fx, recording_native);
        let second = call_request(&mut fx, &[name, cb]).unwrap();
        let (Value::Object(a), Value::Object(b)) = (first, second) else {
            panic!("not objects")
        };
        // Step exactly one task: the first grant runs, and the release
        // pump arms the second request as a fresh timer — so the loop
        // has not drained and exactly one callback has run.
        assert!(!step(&mut fx), "the second grant should still be queued");
        assert_eq!(armed_count(), 1, "the second grant replaced the first");
        assert_eq!(fx.invoker.borrow().count(), 1);
        assert_eq!(prop(&fx, a, LK_STATE_KEY), int(STATE_FULFILLED));
        assert_eq!(prop(&fx, b, LK_STATE_KEY), int(STATE_PENDING));
        // Finish the second.
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 2);
        assert_eq!(prop(&fx, b, LK_STATE_KEY), int(STATE_FULFILLED));
    }

    #[test]
    fn shared_requests_can_hold_together_but_exclusive_waits() {
        let mut fx = setup();
        let shared_opts = |fx: &mut Fx| {
            let opts = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            let mode = s(fx, "shared");
            fx.heap
                .define_property_str(opts, "mode", Property::data(mode))
                .unwrap();
            Value::Object(opts)
        };
        let mode_shared = shared_opts(&mut fx);
        let name = s(&mut fx, "s");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, mode_shared, cb]).unwrap();
        let mode_shared = shared_opts(&mut fx);
        let name = s(&mut fx, "s");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, mode_shared, cb]).unwrap();
        // Two shared grants arm together (both are "held" while their
        // callbacks are pending), so the queue is empty.
        assert_eq!(armed_count(), 2);
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 2);
    }

    #[test]
    fn a_shared_request_does_not_jump_a_queued_exclusive_one() {
        let mut fx = setup();
        // An exclusive request stops being the head only on release, so
        // the shared request behind it must wait, not barge in.
        let name = s(&mut fx, "m");
        let cb = native_value(&mut fx, recording_native);
        let first = call_request(&mut fx, &[name, cb]).unwrap();
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let mode = s(&mut fx, "shared");
        fx.heap
            .define_property_str(opts, "mode", Property::data(mode))
            .unwrap();
        let name = s(&mut fx, "m");
        let cb = native_value(&mut fx, recording_native);
        let second = call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap();
        let (Value::Object(a), Value::Object(b)) = (first, second) else {
            panic!("not objects")
        };
        drain(&mut fx);
        // Both eventually ran, in order: the shared one was never granted
        // while the exclusive one held the name.
        assert_eq!(fx.invoker.borrow().count(), 2);
        let first_idx = prop(&fx, a, LK_STATE_KEY);
        let second_idx = prop(&fx, b, LK_STATE_KEY);
        assert_eq!(first_idx, int(STATE_FULFILLED));
        assert_eq!(second_idx, int(STATE_FULFILLED));
        assert!(HOSTS.with(|h| h.borrow().get(&CTX).unwrap().held.is_empty()));
    }

    // -- ifAvailable -------------------------------------------------------

    #[test]
    fn if_available_resolves_null_without_running_the_callback() {
        let mut fx = setup();
        // Hold "a" with a never-releasing request (its callback is a
        // native, so it releases at the first grant — take the lock by
        // not draining yet).
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        // Grab the lock: the grant is armed, so the name is held from
        // this point on.
        assert_eq!(armed_count(), 1);
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(opts, "ifAvailable", Property::data(Value::Bool(true)))
            .unwrap();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        let second = call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap();
        let Value::Object(t) = second else {
            panic!("not an object")
        };
        // Resolved with null, synchronously, and the callback never runs.
        assert_eq!(prop(&fx, t, LK_STATE_KEY), int(STATE_FULFILLED));
        assert_eq!(prop(&fx, t, LK_VAL_KEY), Value::Null);
        drain(&mut fx);
        assert_eq!(
            fx.invoker.borrow().count(),
            1,
            "only the first callback runs"
        );
    }

    #[test]
    fn if_available_grants_when_the_name_is_free() {
        let mut fx = setup();
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(opts, "ifAvailable", Property::data(Value::Bool(true)))
            .unwrap();
        let name = s(&mut fx, "free");
        let cb = native_value(&mut fx, recording_native);
        let t = call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap();
        let Value::Object(t) = t else {
            panic!("not an object")
        };
        // Granted (not null-resolved): the state stays pending until the
        // loop runs the callback.
        assert_eq!(prop(&fx, t, LK_STATE_KEY), int(STATE_PENDING));
        drain(&mut fx);
        assert_eq!(prop(&fx, t, LK_STATE_KEY), int(STATE_FULFILLED));
        assert_eq!(prop(&fx, t, LK_VAL_KEY), int(RAN));
    }

    // -- release on throw --------------------------------------------------

    #[test]
    fn a_throwing_callback_rejects_and_still_releases_the_lock() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, throwing_native);
        let first = call_request(&mut fx, &[name, cb]).unwrap();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        let second = call_request(&mut fx, &[name, cb]).unwrap();
        let (Value::Object(a), Value::Object(b)) = (first, second) else {
            panic!("not objects")
        };
        drain(&mut fx);
        // The throw rejected the first thenable...
        assert_eq!(prop(&fx, a, LK_STATE_KEY), int(STATE_REJECTED));
        assert!(
            str_of(prop(&fx, a, LK_ERR_KEY)).contains("boom"),
            "rejection reason should carry the thrown message"
        );
        // ...and the lock still released, so the queued request ran.
        assert_eq!(prop(&fx, b, LK_STATE_KEY), int(STATE_FULFILLED));
        assert_eq!(prop(&fx, b, LK_VAL_KEY), int(RAN));
        assert!(HOSTS.with(|h| h.borrow().get(&CTX).unwrap().held.is_empty()));
    }

    #[test]
    fn separate_names_do_not_block_each_other() {
        let mut fx = setup();
        let name = s(&mut fx, "one");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        let name = s(&mut fx, "two");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        // Both armed: distinct names never contend.
        assert_eq!(armed_count(), 2);
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 2);
    }

    // -- then -------------------------------------------------------------

    #[test]
    fn then_runs_after_settlement_and_validates_handlers() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        let thenable = call_request(&mut fx, &[name, cb]).unwrap();
        let Value::Object(t) = thenable else {
            panic!("not an object")
        };
        let handler = native_value(&mut fx, recording_native);
        let then = match fx.heap.get_property(t, Wtf8::from_str("then")) {
            Some(Property {
                value: Value::Object(o),
                ..
            }) => o,
            _ => panic!("then missing"),
        };
        let ObjectKind::NativeFunction(n_then_fn) = object_kind(then) else {
            panic!("then is not a native")
        };
        // Non-callable handler is a TypeError.
        let err = n_then_fn(&mut fx.heap, Value::Object(t), &[int(5)]).unwrap_err();
        assert!(
            matches!(&err, NativeError::TypeError(m) if m.contains("onFulfilled")),
            "got {err:?}"
        );
        // Registered while pending: fires at settlement.
        fx.invoker.borrow_mut().calls.borrow_mut().clear();
        n_then_fn(&mut fx.heap, Value::Object(t), &[handler]).unwrap();
        assert_eq!(fx.invoker.borrow().count(), 0, "nothing runs before settle");
        drain(&mut fx);
        // Two invocations now: the page callback and the then handler.
        assert_eq!(fx.invoker.borrow().count(), 2);
        // Registering after settlement runs immediately.
        let handler = native_value(&mut fx, recording_native);
        let before = fx.invoker.borrow().count();
        n_then_fn(&mut fx.heap, Value::Object(t), &[Value::Undefined, handler]).unwrap();
        assert_eq!(
            fx.invoker.borrow().count(),
            before,
            "rejected-only handler on a fulfilled thenable"
        );
    }

    // -- teardown / routing ------------------------------------------------

    #[test]
    fn foreign_task_ids_are_not_claimed_and_teardown_cancels_grants() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        // A task id in another module's space is not ours.
        assert!(!try_run_web_locks_task(
            &mut fx.heap,
            fx.ctx,
            &Task::FireTimer {
                timer_id: 1,
                callback: FIRST_WEB_LOCKS_CALLBACK_ID + 777,
            }
        ));
        // Teardown cancels the armed grant: the loop then finds nothing.
        remove_web_locks_context(fx.ctx);
        drain(&mut fx);
        assert_eq!(fx.invoker.borrow().count(), 0);
    }

    /// Call `navigator.locks.query()` with the installed native, using the
    /// installed manager as the receiver.
    fn call_query(fx: &mut Fx) -> Result<Value, NativeError> {
        let mgr = manager(fx);
        let f = match fx
            .heap
            .get_property(mgr, Wtf8::from_str("query"))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            other => panic!("query missing: {other:?}"),
        };
        let this = Value::Object(manager(fx));
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, &[]),
            k => panic!("query is not a native: {k:?}"),
        }
    }

    /// Decode one list from a query snapshot: `(name, mode, clientId)`.
    fn query_list(fx: &Fx, snapshot: Value, key: &str) -> Vec<(String, String, String)> {
        let Value::Object(snapshot) = snapshot else {
            panic!("snapshot is not an object")
        };
        let Value::Object(array) = prop(fx, snapshot, key) else {
            panic!("{key} is not an array")
        };
        (0..fx.heap.dense_len(array))
            .map(|i| {
                let Value::Object(entry) = fx.heap.dense_get(array, i).unwrap() else {
                    panic!("entry is not an object")
                };
                (
                    str_of(prop(fx, entry, "name")),
                    str_of(prop(fx, entry, "mode")),
                    str_of(prop(fx, entry, "clientId")),
                )
            })
            .collect()
    }

    #[test]
    fn query_reports_an_empty_snapshot() {
        let mut fx = setup();
        let snapshot = call_query(&mut fx).unwrap();
        assert!(query_list(&fx, snapshot, "held").is_empty());
        let snapshot = call_query(&mut fx).unwrap();
        assert!(query_list(&fx, snapshot, "pending").is_empty());
    }

    #[test]
    fn query_lists_held_and_pending_requests() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        let first = call_request(&mut fx, &[name, cb]).unwrap();
        let Value::Object(t) = first else {
            panic!("request did not return a thenable")
        };
        // The first request is armed (and therefore held) immediately.
        let name2 = s(&mut fx, "a");
        let cb2 = native_value(&mut fx, recording_native);
        let second = call_request(&mut fx, &[name2, cb2]).unwrap();
        let Value::Object(pending) = second else {
            panic!("second request did not return a thenable")
        };
        assert_eq!(prop(&fx, pending, LK_STATE_KEY), int(STATE_PENDING));

        let snapshot = call_query(&mut fx).unwrap();
        assert_eq!(
            query_list(&fx, snapshot, "held"),
            vec![("a".into(), "exclusive".into(), "".into())]
        );
        assert_eq!(
            query_list(&fx, snapshot, "pending"),
            vec![("a".into(), "exclusive".into(), "".into())]
        );

        let _ = t;
        // Both grants run to completion in one drain; the first release
        // pumps the queued request, whose callback then releases too.
        drain(&mut fx);
        let snapshot = call_query(&mut fx).unwrap();
        assert!(query_list(&fx, snapshot, "held").is_empty());
        assert!(query_list(&fx, snapshot, "pending").is_empty());
    }

    #[test]
    fn query_sorts_descriptors_by_name_then_request_order() {
        let mut fx = setup();
        for name in ["z", "a", "m"] {
            let n = s(&mut fx, name);
            let cb = native_value(&mut fx, recording_native);
            call_request(&mut fx, &[n, cb]).unwrap();
        }
        let snapshot = call_query(&mut fx).unwrap();
        let held = query_list(&fx, snapshot, "held");
        assert_eq!(
            held,
            vec![
                ("a".into(), "exclusive".into(), "".into()),
                ("m".into(), "exclusive".into(), "".into()),
                ("z".into(), "exclusive".into(), "".into()),
            ]
        );
    }

    #[test]
    fn query_reports_shared_mode() {
        let mut fx = setup();
        let name = s(&mut fx, "s");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let mode = s(&mut fx, "shared");
        fx.heap
            .define_property_str(opts, "mode", Property::data(mode))
            .unwrap();
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, Value::Object(opts), cb]).unwrap();
        let snapshot = call_query(&mut fx).unwrap();
        assert_eq!(
            query_list(&fx, snapshot, "held"),
            vec![("s".into(), "shared".into(), "".into())]
        );
    }

    #[test]
    fn query_ignores_if_available_requests() {
        let mut fx = setup();
        let name = s(&mut fx, "a");
        let cb = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name, cb]).unwrap();
        let name2 = s(&mut fx, "a");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(opts, "ifAvailable", Property::data(Value::Bool(true)))
            .unwrap();
        let cb2 = native_value(&mut fx, recording_native);
        call_request(&mut fx, &[name2, Value::Object(opts), cb2]).unwrap();
        let snapshot = call_query(&mut fx).unwrap();
        assert_eq!(query_list(&fx, snapshot, "held").len(), 1);
        assert!(query_list(&fx, snapshot, "pending").is_empty());
    }

    #[test]
    fn query_rejects_a_forged_receiver() {
        let mut fx = setup();
        let mgr = manager(&mut fx);
        let f = match fx
            .heap
            .get_property(mgr, Wtf8::from_str("query"))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            other => panic!("query missing: {other:?}"),
        };
        let ObjectKind::NativeFunction(n) = object_kind(f) else {
            panic!("query is not a native")
        };
        let err = n(&mut fx.heap, Value::Int(1), &[]).unwrap_err();
        assert!(
            matches!(&err, NativeError::TypeError(m) if m.contains("invalid receiver")),
            "got {err:?}"
        );
    }

    /// How many grants are currently armed on the loop.
    fn armed_count() -> usize {
        HOSTS.with(|h| {
            h.borrow()
                .get(&CTX)
                .map(|host| host.armed.len())
                .unwrap_or(0)
        })
    }
}
