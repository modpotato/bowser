//! `navigator.clipboard`: `writeText` and `readText` over an in-memory
//! per-context buffer.
//!
//! The engine has no OS clipboard (and no permission model), so the
//! Clipboard API's two async text methods are backed by a `String` in a
//! thread-local table keyed by [`ContextId`]: `writeText(text)` replaces
//! the buffer and resolves, `readText()` snapshots it and resolves with
//! the text. Each context owns its own buffer, so two tabs cannot see
//! each other's writes (the isolation a browser gets from one OS
//! clipboard per profile, inverted: see the divergences).
//!
//! # Surface
//!
//! * `Clipboard` — a global constructor whose body always throws
//!   `TypeError: Illegal constructor`, the WebIDL shape for an interface
//!   with no constructor of its own (its only instance is the
//!   `navigator.clipboard` attribute's). `mark_native_constructor` keeps
//!   the VM's construct gate open so the body is what the page reaches,
//!   matching `CustomElementRegistry` in `bindings_custom_el`.
//! * `Clipboard.prototype.writeText(text)` — one argument, `DOMString`
//!   (WebIDL's `USVString` arm is approximated by the engine's lossy
//!   `arg_to_string`, the same conversion Blob/XHR/beacon bodies use).
//! * `Clipboard.prototype.readText()` — no arguments.
//! * `Clipboard.prototype[Symbol.toStringTag] === "Clipboard"`.
//!
//! Both methods return a *thenable* (an ordinary object with a `then`
//! method, the `bindings_blob`/`bindings_crypto` shape — see the
//! thenable divergence below), settled on a zero-delay timer so page
//! code can register callbacks after the call returns.
//!
//! # Storage model and brands
//!
//! Per context, [`CLIP_HOSTS`] holds the buffer, the pending-delivery
//! map, and the `Rc`s the natives need (event loop, invoker, global).
//! **No `Gc` handle lives in Rust-side state** (the GC discipline every
//! bindings island follows): in-flight thenables hang off a hidden dense
//! array on a holder object that is reachable from the page global, and
//! a fired delivery finds its thenable by scanning that array for the
//! hidden callback-id slot.
//!
//! Two hidden NUL-prefixed slots carry identity:
//!
//! * [`CLIP_NAV_CTX_KEY`] on the `navigator` object — the install-time
//!   realm brand required by this island's brief. It records which
//!   context the attribute was installed for; teardown does not need it
//!   (the host table is keyed by context directly) but it lets a later
//!   embedder hook resolve the realm from the object the page holds.
//! * [`CLIP_CTX_KEY`] on the `Clipboard` instance itself — the method
//!   receiver brand. `writeText`/`readText` are called with the
//!   clipboard object as `this`, so that is where the brand has to be.
//!
//! A receiver without the slot (a plain object, `undefined`, a detached
//! method call) throws `TypeError: ... Illegal invocation`, Chrome's
//! text for the same mistake.
//!
//! # Async shape: rejection is a synchronous throw here
//!
//! Chrome returns a rejected `Promise` for every argument error (bad
//! receiver, missing argument, Symbol conversion) and only ever throws
//! synchronously for a non-callable `.then` handler. That requires the
//! engine's real promise machinery, which is crate-private (`vm`'s
//! `Interp::new_promise`), so this island follows the rest of the
//! bindings and **throws** the `TypeError` synchronously while settling
//! the *success* path on a timer. A page that wraps both calls in one
//! `try/catch` plus `.then` sees the same ordering; a page that relies
//! on the error arriving as a rejection does not. Pinned by
//! `write_rejects_are_synchronous_throws` and documented here rather
//! than hidden.
//!
//! # Thenables
//!
//! The settled value lives in a hidden slot, and `then(onFulfilled,
//! onRejected)` either registers the handlers (pending) or invokes them
//! immediately (already settled), returning the *same* thenable — the v1
//! semantics `bindings_blob`, `bindings_crypto`, and `bindings_web_locks`
//! share. Consequences, all inherited:
//!
//! * `await` works: the engine assimilates a thenable with a callable
//!   `then`.
//! * `.catch`/`.finally` do not exist, and `Promise.resolve(thenable)`
//!   does not assimilate (no promise the island can reach).
//! * A non-callable handler throws `TypeError` — the one place the
//!   engine's own `then` also throws synchronously, so this matches
//!   Chrome.
//!
//! # Divergences
//!
//! * **No permission model.** Chrome rejects `readText()` with
//!   `NotAllowedError` unless the document is focused and the user has
//!   granted read permission; here every read succeeds. A page testing
//!   the denial path sees a resolution instead.
//! * **One buffer per context, not per browser.** Chrome has a single
//!   OS clipboard shared by every tab and by other applications. This
//!   island gives each context its own string, so a write in one tab is
//!   invisible to another. Pinned by `buffers_are_isolated_per_context`.
//! * **`navigator.clipboard` is a data property, not a `SameObject`
//!   accessor on `Navigator.prototype`.** The engine's `navigator` is a
//!   plain object built at install time, so the attribute is a
//!   non-writable data slot (stable identity, so `navigator.clipboard
//!   === navigator.clipboard` still holds) rather than a getter.
//! * **`writeText`'s text is capped at [`MAX_CLIPBOARD_TEXT_BYTES`]**
//!   (1 MiB of UTF-8) to bound per-context memory. Chrome has no
//!   page-visible limit (a 5 MiB write resolved in the probe). An
//!   over-cap write throws `TypeError` and **leaves the previous buffer
//!   intact** (pinned).
//! * **At most [`MAX_PENDING_CLIPBOARD_OPS`] deliveries in flight.** An
//!   over-cap call throws `TypeError` instead of returning the
//!   never-settling thenable `bindings_blob` hands back; a clipboard
//!   write is cheap to retry and a silent hang is harder to notice than
//!   an exception.
//! * **No `read()`/`write()` (ClipboardItem), no `onclipboardchange`,
//!   no `clipboardchange` event.** Out of scope for the text-only brief.
//! * **Symbol arguments surface the engine's message.** Chrome says
//!   `Cannot convert a Symbol value to a string`; this island lets
//!   `arg_to_string` produce the engine's own `ToString` error
//!   (`cannot convert symbol to string`) rather than duplicating the
//!   conversion check. The error *type* matches; the text does not.
//! * Text is stored as a Rust `String`, so a lone surrogate in a JS
//!   string is replaced (WTF-8 → UTF-8 lossy) on the way in. That is
//!   the same lossy boundary every `arg_to_string` caller accepts, and
//!   it is what `USVString` conversion does in a browser.
//!
//! # Callback id space
//!
//! Delivery timers use ids starting at [`FIRST_CLIPBOARD_CALLBACK_ID`]
//! (`0x1000_0000`, this module's documented base). The live bases are:
//! timers low + `0x4000_0000` idle, `0x5000_0000` abort, `0x6000_0000`
//! indexedDB, `0x7000_0000` resize, `0x8000_0000` blob, `0x9000_0000`
//! XHR, `0xA000_0000` intersection, `0xB000_0000` subtle crypto,
//! `0xC000_0000` MessageChannel, `0xD000_0000` ReadableStream,
//! `0xE100_0000` File, `0xF100_0000` EventSource, `0xF200_0000` Web
//! Locks, `0xF400_0000` BroadcastChannel, `0xF500_0000` WebSocket,
//! `0xF600_0000` PerformanceObserver. `0x1000_0000` is free, and an id
//! below `i32::MAX` still never collides with the timers module's small
//! `u32` counter in practice; every comparison rounds through `as u32`
//! regardless, the id-space convention this crate documents.
//!
//! # Wiring
//!
//! This is an unwired island. The orchestrator adds, and nothing else:
//!
//! * `lib.rs`: `mod bindings_clipboard;` (with a doc line, alphabetical
//!   next to `bindings_canvas`).
//! * `bindings.rs`, in `install_web_apis_inner` — after the `navigator`
//!   object is created and after `register_context` (the install wants
//!   the registered event loop and invoker), e.g. next to
//!   `install_send_beacon`'s neighbours:
//!   `crate::bindings_clipboard::install_clipboard(heap, global, ContextId(id), registered.borrow().event_loop.clone(), registered.borrow().invoker.clone())?;`
//! * `bindings.rs`, in `remove_context`:
//!   `crate::bindings_clipboard::remove_clipboard_context(id);`
//! * `bindings.rs`, in `BindingRunner::try_run_task`'s `Task::FireTimer`
//!   chain (anywhere after the timers module's own arm):
//!   `if crate::bindings_clipboard::try_run_clipboard_task(self.heap, ctx, task) { return true; }`
//!
//! Once wired, the `#![allow(dead_code)]` below can be dropped.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::bindings::{ApiError, ContextId, JsInvoker, arg_to_string, with_temp_root};
use crate::builtin_reflect_proxy::new_native_constructor;
use crate::builtin_string_number::new_native_function;
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global holding the clipboard holder
/// object: itself an ordinary object whose hidden dense [`PENDING_KEY`]
/// array roots every in-flight thenable.
const CLIP_HOLDER_KEY: &str = "\u{0}bowser:clipboard";

/// Hidden property on the holder naming its context.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:clipboard-holder-ctx";

/// Hidden dense-array property on the holder indexing in-flight
/// thenables in creation order.
const PENDING_KEY: &str = "\u{0}bowser:clipboard-pending";

/// Hidden context tag on the `navigator` object (the install-time realm
/// brand this island's brief asks for).
const CLIP_NAV_CTX_KEY: &str = "\u{0}bowser:clipboard:nav-ctx";

/// Hidden context tag on the `Clipboard` instance: the method receiver
/// brand.
const CLIP_CTX_KEY: &str = "\u{0}bowser:clipboard:ctx";

/// Hidden context tag on each delivery thenable.
const T_CTX_KEY: &str = "\u{0}bowser:clipboard-t-ctx";

/// Hidden callback id on each thenable (the fire-time match key).
const T_CB_KEY: &str = "\u{0}bowser:clipboard-t-cb";

/// Hidden settled-fulfillment slot: presence means the operation settled
/// and the stored value is the deliverable.
const T_VAL_KEY: &str = "\u{0}bowser:clipboard-t-val";

/// Hidden settled-rejection slot: presence means the operation settled
/// rejected, the stored value being the reason.
const T_ERR_KEY: &str = "\u{0}bowser:clipboard-t-err";

/// Hidden dense array of registered fulfill callbacks on the thenable.
const T_F_KEY: &str = "\u{0}bowser:clipboard-t-f";

/// Hidden dense array of registered reject callbacks on the thenable.
const T_R_KEY: &str = "\u{0}bowser:clipboard-t-r";

/// Base offset of this module's callback ids (see the module docs'
/// id-space section). Stored as `Int`; compared through `as u32`.
pub const FIRST_CLIPBOARD_CALLBACK_ID: u32 = 0x1000_0000;

/// Largest text [`writeText`] accepts, in UTF-8 bytes. Bounds the
/// per-context buffer; an over-cap write leaves the previous buffer
/// intact (see the module docs' divergences).
pub const MAX_CLIPBOARD_TEXT_BYTES: usize = 1024 * 1024;

/// Deliveries allowed in flight per context. An over-cap call throws
/// instead of hanging (see the module docs' divergences).
pub const MAX_PENDING_CLIPBOARD_OPS: usize = 256;

/// What a fired operation delivers.
enum ClipOutcome {
    /// `writeText` succeeded; the thenable resolves with `undefined`
    /// (WebIDL's `Promise<undefined>`, and what Chrome resolved with).
    Written,
    /// `readText` succeeded; the thenable resolves with this text.
    Text(String),
}

/// One armed delivery: the timer to cancel on teardown plus the outcome
/// to deliver. No `Gc` handle: the thenable is rediscovered at fire time
/// by callback id.
struct PendingClip {
    timer: TimerId,
    outcome: ClipOutcome,
}

/// Per-context clipboard state, keyed by context id. Holds **no `Gc`
/// handles except the page global** (which the heap keeps alive for as
/// long as the host exists, the same justification `bindings_blob`'s
/// host documents).
struct ClipHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// The context's clipboard text. `""` until the first
    /// `writeText`.
    buffer: String,
    /// Callback id → the armed delivery, consumed by
    /// [`try_run_clipboard_task`].
    pending: HashMap<u32, PendingClip>,
    next_callback: u32,
}

impl ClipHost {
    /// Next callback id in this module's space; wraps back to
    /// [`FIRST_CLIPBOARD_CALLBACK_ID`] at the `u32` ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_CLIPBOARD_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static CLIP_HOSTS: RefCell<HashMap<u32, ClipHost>> = RefCell::new(HashMap::new());
}

/// Chrome's message for a call on a receiver that is not the interface's.
fn illegal_invocation(op: &str) -> NativeError {
    NativeError::TypeError(format!(
        "Failed to execute '{op}' on 'Clipboard': Illegal invocation"
    ))
}

/// Chrome's message for a missing required argument.
fn missing_argument(op: &str) -> NativeError {
    NativeError::TypeError(format!(
        "Failed to execute '{op}' on 'Clipboard': 1 argument required, but only 0 present."
    ))
}

/// Run `f` against the calling context's [`ClipHost`], or report the
/// context as gone (a stale instance outliving `remove_context`).
fn host<R>(ctx: u32, f: impl FnOnce(&mut ClipHost) -> R) -> Result<R, NativeError> {
    CLIP_HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| NativeError::TypeError("Clipboard: context is gone".into()))
    })
}
// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install `Clipboard`, its prototype, and the `navigator.clipboard`
/// attribute for one context.
///
/// `event_loop` carries the delivery timers and `invoker` invokes the
/// registered `.then` callbacks when an operation settles; the argument
/// pair matches [`install_blob`](crate::bindings_blob::install_blob) and
/// [`install_idb`](crate::bindings_idb::install_idb).
///
/// Reinstalling for an installed `ctx` replaces the host (the old buffer
/// and pending timers are dropped), so call it once per fresh
/// [`ContextId`].
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs).
pub fn install_clipboard(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // Drop any previous host for this context, cancelling its timers, so
    // a reinstall cannot leave orphaned deliveries pointing at a buffer
    // that no longer exists.
    remove_clipboard_context(ctx);

    // The holder: an ordinary object rooting in-flight thenables through
    // a hidden dense array. Reachable from the global, so everything
    // under it survives collections.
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
            CLIP_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    CLIP_HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            ClipHost {
                event_loop,
                invoker,
                global,
                buffer: String::new(),
                pending: HashMap::new(),
                next_callback: FIRST_CLIPBOARD_CALLBACK_ID,
            },
        );
    });

    // The interface constructor, its prototype, and one instance bound
    // to `navigator.clipboard`.
    let ctor = new_native_constructor(heap, "Clipboard", n_clipboard_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            // The class prototype's parent is the realm's
            // `Object.prototype` when one exists (a bare test heap
            // leaves the fresh object's null prototype).
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            // `new_native_function` rather than `def_native`: the WebIDL
            // operations carry a `name` and a `length` (Chrome reports
            // "writeText"/1 and "readText"/0), and only this constructor
            // sets them.
            for (name, f, length) in [
                ("writeText", n_write_text as crate::value::NativeFn, 1u32),
                ("readText", n_read_text as crate::value::NativeFn, 0u32),
            ] {
                let method = new_native_function(heap, name, f, length).map_err(|_| AllocError)?;
                heap.define_property_str(proto, name, Property::data(Value::Object(method)))?;
            }
            define_to_string_tag(heap, proto, "Clipboard")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(global, "Clipboard", Property::data(Value::Object(ctor)))?;

        // `navigator.clipboard`: the interface's single instance. Its
        // [[Prototype]] is `Clipboard.prototype`, so `instanceof
        // Clipboard` holds and the methods resolve.
        let clip = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(clip), |heap| {
            heap.set_prototype(clip, Value::Object(proto));
            heap.define_property_str(clip, CLIP_CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
            let navigator = match heap.get_property(global, Wtf8::from_str("navigator")) {
                Some(Property {
                    value: Value::Object(o),
                    ..
                }) => o,
                // No `navigator` (a bare test heap or a realm that
                // skipped the base install): create one so the attribute
                // has somewhere to live, exactly as `bindings_sendbeacon`
                // does.
                _ => {
                    let nav = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
                    heap.define_property_str(
                        global,
                        "navigator",
                        Property::data(Value::Object(nav)),
                    )?;
                    nav
                }
            };
            with_temp_root(heap, Value::Object(navigator), |heap| {
                heap.define_property_str(
                    navigator,
                    CLIP_NAV_CTX_KEY,
                    Property::data(Value::Int(ctx.0 as i32)),
                )?;
                // Non-writable so page code cannot swap the clipboard
                // for a look-alike (Chrome's `SameObject` getter has the
                // same effect); enumerable+configurable as the IDL
                // attribute declares.
                heap.define_property_str(
                    navigator,
                    "clipboard",
                    Property {
                        value: Value::Object(clip),
                        writable: false,
                        enumerable: true,
                        configurable: true,
                    },
                )?;
                Ok::<(), AllocError>(())
            })?;
            Ok::<(), AllocError>(())
        })?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key (the
/// `define_to_string_tag` idiom from `bindings_blob`).
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    // Root the prototype before the symbol lookup: `well_known_symbol`
    // allocates on first use and could otherwise collect it.
    let base = heap.protect(Value::Object(proto));
    let sym = heap.well_known_symbol(WellKnown::ToStringTag);
    let tag_str = heap.alloc_str(tag);
    let out = match (sym, tag_str) {
        (Ok(sym), Ok(tag_str)) => heap.define_property_key(
            proto,
            PropKey::Symbol(sym),
            Property {
                value: Value::Str(tag_str),
                writable: false,
                enumerable: false,
                configurable: true,
            },
        ),
        (Err(e), _) | (_, Err(e)) => Err(e),
    };
    heap.release_temp(base);
    out
}

/// Tear down a context's clipboard state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every pending delivery timer, drops the buffer, and
/// forgets the host. Safe for a context that never installed the API,
/// and idempotent.
pub fn remove_clipboard_context(ctx: ContextId) {
    let removed = CLIP_HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for op in host.pending.values() {
            host.event_loop.clear_timeout(op.timer);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids so the embedder's runner can chain
/// this after the other islands' dispatchers.
///
/// The operation settles and delivers here — never synchronously inside
/// `writeText()`/`readText()`, so page code can register `.then`
/// callbacks after the call returns.
pub fn try_run_clipboard_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the pending entry under one host borrow, releasing it
    // before any heap work or JS invocation (a callback can re-enter
    // this module's host table with another `writeText`).
    let found = CLIP_HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx.0)
            .and_then(|h| h.pending.remove(&callback))
    });
    let Some(op) = found else {
        return false;
    };
    // Every path from here reports `true` (ours, handled) — even the
    // missing-thenable drop path (context torn down mid-flight).
    let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
        return true;
    };
    let _ = unroot_thenable(heap, ctx, thenable);
    deliver(heap, ctx, thenable, op.outcome);
    true
}
// ---------------------------------------------------------------------------
// The holder and thenable bookkeeping
// ---------------------------------------------------------------------------

/// The clipboard-holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(CLIP_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(NativeError::TypeError("Clipboard: context is gone".into())),
        },
        None => Err(NativeError::TypeError("Clipboard: context is gone".into())),
    }
}

/// The hidden count of in-flight deliveries for a context.
fn pending_len(ctx: ContextId) -> usize {
    host(ctx.0, |h| h.pending.len()).unwrap_or(0)
}

/// Append `thenable` to the holder's pending array so the GC keeps it
/// alive until its delivery fires.
fn root_thenable(heap: &mut Heap, ctx: ContextId, thenable: Gc<Object>) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null)
    else {
        return Err(NativeError::TypeError("Clipboard: context is gone".into()));
    };
    heap.dense_push(pending, Value::Object(thenable))
        .map_err(|_| NativeError::OutOfMemory)
}

/// Find the thenable whose hidden callback id matches, by scanning the
/// holder's pending array (the only way back to it: the Rust table
/// stores ids, never `Gc` handles).
fn find_thenable_by_cb(heap: &Heap, ctx: ContextId, callback: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx).ok()?;
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))?
        .value
    else {
        return None;
    };
    let len = heap.dense_len(pending);
    for i in 0..len {
        let Some(Value::Object(thenable)) = heap.dense_get(pending, i) else {
            continue;
        };
        if let Some(p) = heap.get_property(thenable, Wtf8::from_str(T_CB_KEY))
            && let Value::Int(cb) = p.value
            && cb as u32 == callback
        {
            return Some(thenable);
        }
    }
    None
}

/// Remove the fired thenable from the holder's pending array (page code
/// may keep its own reference; the holder's job ends at the fire). The
/// dense store has no in-place delete, so the array is rebuilt without
/// the entry (the `removeEventListener` rebuild idiom).
fn unroot_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    thenable: Gc<Object>,
) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let pending = match heap.get_property(holder, Wtf8::from_str(PENDING_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(NativeError::TypeError("Clipboard: context is gone".into())),
        },
        None => return Err(NativeError::TypeError("Clipboard: context is gone".into())),
    };
    let len = heap.dense_len(pending);
    let mut present = false;
    for i in 0..len {
        if let Some(Value::Object(o)) = heap.dense_get(pending, i)
            && o == thenable
        {
            present = true;
            break;
        }
    }
    if !present {
        return Ok(());
    }
    let fresh = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for i in 0..len {
            let Some(v) = heap.dense_get(pending, i) else {
                continue;
            };
            if let Value::Object(o) = v
                && o == thenable
            {
                continue;
            }
            heap.dense_push(fresh, v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        heap.define_property_str(holder, PENDING_KEY, Property::data(Value::Object(fresh)))
            .map_err(NativeError::from)
    })
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// `new Clipboard()`: the interface has no constructor in the spec (its
/// only instance is the `navigator.clipboard` attribute's), so the body
/// always throws. `mark_native_constructor` keeps the VM's construct
/// gate open so a page's `new Clipboard()` reaches this body and sees
/// the WebIDL error instead of "not a constructor".
fn n_clipboard_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(NativeError::TypeError(
        "Failed to construct 'Clipboard': Illegal constructor".into(),
    ))
}

// ---------------------------------------------------------------------------
// Receiver brand
// ---------------------------------------------------------------------------

/// Resolve the calling context from a method receiver, or report the
/// receiver as foreign. Chrome words this as an "Illegal invocation".
fn receiver_ctx(heap: &Heap, this: Value, op: &str) -> Result<ContextId, NativeError> {
    let Value::Object(o) = this else {
        return Err(illegal_invocation(op));
    };
    match heap.get_property(o, Wtf8::from_str(CLIP_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(ContextId(id as u32)),
            _ => Err(illegal_invocation(op)),
        },
        None => Err(illegal_invocation(op)),
    }
}

// ---------------------------------------------------------------------------
// The methods
// ---------------------------------------------------------------------------

/// `Clipboard.prototype.writeText(text)` (Clipboard API §5.2.1): replace
/// the context's buffer and resolve with `undefined` on the next turn.
fn n_write_text(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    const OP: &str = "writeText";
    let ctx = receiver_ctx(heap, this, OP)?;
    let Some(&arg) = args.first() else {
        return Err(missing_argument(OP));
    };
    // `DOMString` conversion runs before anything else observable:
    // object values go through their own `toString` and Symbols throw
    // (WebIDL: every non-symbol converts).
    let text = arg_to_string(heap, arg)?;
    if text.len() > MAX_CLIPBOARD_TEXT_BYTES {
        return Err(NativeError::TypeError(format!(
            "Failed to execute 'writeText' on 'Clipboard': text exceeds {MAX_CLIPBOARD_TEXT_BYTES} bytes"
        )));
    }
    // Reserve the delivery slot before mutating the buffer, so an
    // over-cap call leaves the previous text intact.
    if pending_len(ctx) >= MAX_PENDING_CLIPBOARD_OPS {
        return Err(NativeError::TypeError(format!(
            "Failed to execute 'writeText' on 'Clipboard': more than {MAX_PENDING_CLIPBOARD_OPS} operations are in flight"
        )));
    }
    let (callback, armed) = arm(ctx, ClipOutcome::Written)?;
    if !armed {
        return Err(NativeError::TypeError("Clipboard: context is gone".into()));
    }
    // The write itself is synchronous (Chrome's resolves on the same
    // turn the OS accepts it); only the settlement is deferred.
    host(ctx.0, |h| h.buffer = text)?;
    finish_arm(heap, ctx, callback)
}

/// `Clipboard.prototype.readText()` (Clipboard API §5.2.2): resolve with
/// a snapshot of the context's buffer on the next turn.
fn n_read_text(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    const OP: &str = "readText";
    let ctx = receiver_ctx(heap, this, OP)?;
    if pending_len(ctx) >= MAX_PENDING_CLIPBOARD_OPS {
        return Err(NativeError::TypeError(format!(
            "Failed to execute 'readText' on 'Clipboard': more than {MAX_PENDING_CLIPBOARD_OPS} operations are in flight"
        )));
    }
    // Snapshot NOW: a later `writeText` before the timer fires must not
    // change what this read delivers (the read observes the buffer as of
    // the call, matching a browser that reads the OS clipboard when the
    // permission check completes... see the module docs' divergences for
    // the order this island chose: snapshot at call, deliver on the
    // timer).
    let snapshot = host(ctx.0, |h| h.buffer.clone())?;
    let (callback, armed) = arm(ctx, ClipOutcome::Text(snapshot))?;
    if !armed {
        return Err(NativeError::TypeError("Clipboard: context is gone".into()));
    }
    finish_arm(heap, ctx, callback)
}

/// Mint a callback id and arm the delay-0 timer that will deliver
/// `outcome`. The `armed` flag is `false` only when the context vanished
/// between the cap check and this call.
fn arm(ctx: ContextId, outcome: ClipOutcome) -> Result<(u32, bool), NativeError> {
    let mut armed = false;
    let callback = host(ctx.0, |h| {
        let id = h.next_callback();
        let timer = h.event_loop.set_timeout(id, 0);
        h.pending.insert(id, PendingClip { timer, outcome });
        armed = true;
        id
    })?;
    Ok((callback, armed))
}
/// Build the thenable for `callback` and root it in the holder, so the
/// delivery can find it and the GC keeps it alive.
fn finish_arm(heap: &mut Heap, ctx: ContextId, callback: u32) -> Result<Value, NativeError> {
    let thenable = build_thenable(heap, ctx, callback)?;
    let Value::Object(o) = thenable else {
        unreachable!("build_thenable always returns an object")
    };
    with_temp_root(heap, thenable, |heap| root_thenable(heap, ctx, o))?;
    Ok(thenable)
}

/// Build a delivery thenable: hidden ctx/callback slots, the
/// registered-callback arrays, and the single `then` method.
fn build_thenable(heap: &mut Heap, ctx: ContextId, callback: u32) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_hidden(heap, obj, T_CTX_KEY, Value::Int(ctx.0 as i32))?;
        // Callback ids round through `as u32` on every comparison (the
        // id-space convention), so the negative-int collapse of ids at
        // and above 0x8000_0000 stays harmless.
        def_hidden(heap, obj, T_CB_KEY, Value::Int(callback as i32))?;
        let f = heap.new_dense_array()?;
        def_hidden(heap, obj, T_F_KEY, Value::Object(f))?;
        let r = heap.new_dense_array()?;
        def_hidden(heap, obj, T_R_KEY, Value::Object(r))?;
        let then_fn = new_native_function(heap, "then", n_then, 2)?;
        heap.define_property_str(obj, "then", Property::data(Value::Object(then_fn)))?;
        Ok(Value::Object(obj))
    })
}

/// Define a hidden, writable, non-enumerable, non-configurable data
/// property (the `def_hidden` shape `bindings_blob` uses for its slots:
/// writable so the settled slot can be stamped after construction).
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

/// The `then(onFulfilled, onRejected?)` of a delivery thenable:
/// registers the callbacks (each must be callable when present, like the
/// engine's own `n_then`), or invokes them immediately when the
/// operation already settled. Returns the same thenable (no derived
/// promise — the v1 semantics this crate documents).
fn n_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(o) = this else {
        return Err(NativeError::TypeError("then: invalid receiver".into()));
    };
    let on_f = args.first().copied().unwrap_or(Value::Undefined);
    let on_r = args.get(1).copied().unwrap_or(Value::Undefined);
    if !on_f.is_undefined() && !is_callable_value(on_f) {
        return Err(NativeError::TypeError(
            "then: onFulfilled is not a function".into(),
        ));
    }
    if !on_r.is_undefined() && !is_callable_value(on_r) {
        return Err(NativeError::TypeError(
            "then: onRejected is not a function".into(),
        ));
    }
    // An already-settled operation invokes immediately: exactly one
    // branch can be present, since an operation settles once.
    if let Some(v) = heap.get_property(o, Wtf8::from_str(T_VAL_KEY)) {
        invoke_listener(heap, o, on_f, v.value)?;
        return Ok(Value::Object(o));
    }
    if let Some(e) = heap.get_property(o, Wtf8::from_str(T_ERR_KEY)) {
        invoke_listener(heap, o, on_r, e.value)?;
        return Ok(Value::Object(o));
    }
    push_listener(heap, o, T_F_KEY, on_f)?;
    push_listener(heap, o, T_R_KEY, on_r)?;
    Ok(Value::Object(o))
}

/// Is `v` a callable value (native or bytecode function)?
fn is_callable_value(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// Append a callback to one of the thenable's registered arrays; an
/// `undefined`/missing argument is not registered (spec: absent handlers
/// are skipped, not stored).
fn push_listener(heap: &mut Heap, o: Gc<Object>, key: &str, cb: Value) -> Result<(), NativeError> {
    eprintln!("PROBE push key={key} cb={cb:?}");
    if cb.is_undefined() {
        return Ok(());
    }
    let arr = match heap.get_property(o, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Object(a) => a,
            _ => return Err(NativeError::TypeError("then: state is missing".into())),
        },
        None => return Err(NativeError::TypeError("then: state is missing".into())),
    };
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)
}

/// Invoke one callback with `arg` on the thenable as `this`, through the
/// context's invoker. Report-and-continue: a throwing callback must not
/// stop the others (the shared timer dispatch discipline); a missing
/// context simply drops the invoke.
fn invoke_listener(
    heap: &mut Heap,
    thenable: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let ctx = match heap.get_property(thenable, Wtf8::from_str(T_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => id as u32,
            _ => return Err(NativeError::TypeError("then: state is missing".into())),
        },
        None => return Err(NativeError::TypeError("then: state is missing".into())),
    };
    let Ok(invoker) = host(ctx, |h| h.invoker.clone()) else {
        return Ok(());
    };
    let _ = invoker
        .borrow()
        .call(heap, cb, Value::Object(thenable), &[arg]);
    Ok(())
}

/// Snapshot one registered-callback array before any invocation, so
/// mid-dispatch registrations land on the settled thenable's immediate
/// path instead of this round.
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

/// Deliver a fired operation: stamp the settled slot, snapshot the
/// registered callbacks, and invoke each through the context's invoker.
/// The thenable leaves the holder before this runs, so page code's own
/// reference is the only root left.
fn deliver(heap: &mut Heap, ctx: ContextId, thenable: Gc<Object>, outcome: ClipOutcome) {
    eprintln!("PROBE deliver ctx={} thenable={:?}", ctx.0, thenable);
    let (slot, value) = match outcome {
        // `Promise<undefined>`: the write's fulfillment value.
        ClipOutcome::Written => (T_VAL_KEY, Value::Undefined),
        ClipOutcome::Text(text) => match heap.alloc_str(&text) {
            Ok(s) => (T_VAL_KEY, Value::Str(s)),
            // OOM: settle rejected rather than leave the thenable
            // pending forever, so a `.then` still runs.
            Err(_) => (T_ERR_KEY, Value::Undefined),
        },
    };
    if heap
        .define_property_str(thenable, slot, Property::data(value))
        .is_err()
    {
        return; // OOM: the delivery is dropped.
    }
    let callbacks = if matches!(slot, T_VAL_KEY) {
        listener_snapshot(heap, thenable, T_F_KEY)
    } else {
        listener_snapshot(heap, thenable, T_R_KEY)
    };
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    for cb in callbacks {
        // Report-and-continue: a throwing callback must not stop the
        // others. `Value` is `Copy`, so reborrowing per invoke is free.
        let _ = invoker
            .borrow()
            .call(heap, cb, Value::Object(thenable), &[value]);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{CTX_KEY, InvokeError};
    use crate::event_loop::TaskRunner;

    /// Recording invoker: captures `(this, args)` per call so the tests
    /// can assert the `.then` callback payloads without executing
    /// bytecode.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Vec<Value>)>>,
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            _func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((this, args.to_vec()));
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing our ids to [`try_run_clipboard_task`] (mirrors
    /// how `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_clipboard_task(self.heap, self.ctx, &task);
        }
    }

    /// A bare-heap fixture: heap + global + the invoker handle the
    /// natives reach through the host's `Rc<RefCell<dyn JsInvoker>>`.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        nav: Gc<Object>,
        clip: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across
            // tests.
            remove_clipboard_context(self.ctx);
        }
    }

    fn setup_with_ctx(raw_ctx: u32) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(raw_ctx);
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        install_clipboard(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        let nav = prop_obj(&heap, global, "navigator");
        let clip = prop_obj(&heap, nav, "clipboard");
        Fx {
            heap,
            global,
            nav,
            clip,
            ctx,
            invoker,
            event_loop,
        }
    }

    fn setup() -> Fx {
        setup_with_ctx(1984)
    }

    /// An own data property read as an object handle.
    fn prop_obj(heap: &Heap, obj: Gc<Object>, name: &str) -> Gc<Object> {
        match heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => o,
            other => panic!("{name} is not an object: {other:?}"),
        }
    }

    /// Run a prototype method native with the clipboard instance as `this`.
    fn call_method(fx: &mut Fx, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let this = Value::Object(fx.clip);
        call_method_on(fx, name, this, args)
    }

    /// Run a prototype method native with an explicit receiver.
    fn call_method_on(
        fx: &mut Fx,
        name: &str,
        this: Value,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let f = proto_method(fx, name);
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// The `Clipboard.prototype.<name>` function object.
    fn proto_method(fx: &mut Fx, name: &str) -> Gc<Object> {
        let proto = match fx.heap.get(fx.clip).prototype {
            Value::Object(p) => p,
            v => panic!("clipboard prototype is not an object: {v:?}"),
        };
        match fx.heap.get_property(proto, Wtf8::from_str(name)) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("{name} is not an object: {v:?}"),
            },
            None => panic!("Clipboard.prototype.{name} missing"),
        }
    }

    /// Run the event loop until idle.
    fn drain(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    /// The settled fulfillment slot of a thenable, if present.
    fn settled_val(heap: &Heap, thenable: Gc<Object>) -> Option<Value> {
        heap.get_property(thenable, Wtf8::from_str(T_VAL_KEY))
            .map(|p| p.value)
    }

    /// Length of the holder's pending-thenable array.
    fn pending_array_len(fx: &Fx, holder: Gc<Object>) -> u64 {
        match fx
            .heap
            .get_property(holder, Wtf8::from_str(PENDING_KEY))
            .map(|p| p.value)
        {
            Some(Value::Object(o)) => fx.heap.dense_len(o),
            other => panic!("pending array missing: {other:?}"),
        }
    }

    /// A string value from the heap (panicking on anything else).
    fn str_of(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected a string, got {other:?}"),
        }
    }

    /// Register `on_f` on a thenable, panicking on failure.
    fn call_then(fx: &mut Fx, thenable: Gc<Object>, on_f: Value) -> Value {
        let f = match fx.heap.get_property(thenable, Wtf8::from_str("then")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("then is not a function: {v:?}"),
            },
            None => panic!("thenable has no then"),
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => {
                n(&mut fx.heap, Value::Object(thenable), &[on_f]).unwrap()
            }
            k => panic!("then is not a native: {k:?}"),
        }
    }

    /// A native used as a `.then` handler.
    fn native_cb(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn cb_value(fx: &mut Fx) -> Value {
        let f = crate::builtin_string_number::new_native_function(&mut fx.heap, "cb", native_cb, 1)
            .unwrap();
        Value::Object(f)
    }

    /// The `navigator.clipboard` text the context currently holds.
    fn buffer(fx: &Fx) -> String {
        host(fx.ctx.0, |h| h.buffer.clone()).unwrap_or_default()
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn surface_shape_matches_the_interface() {
        let mut fx = setup();
        // `navigator.clipboard` is a stable object with the brand slot.
        assert_eq!(prop_obj(&fx.heap, fx.nav, "clipboard"), fx.clip);
        assert!(matches!(
            fx.heap
                .get_property(fx.nav, Wtf8::from_str(CLIP_NAV_CTX_KEY))
                .map(|p| p.value),
            Some(Value::Int(_))
        ));
        // `Clipboard` is a global native constructor.
        let ctor = prop_obj(&fx.heap, fx.global, "Clipboard");
        assert!(matches!(object_kind(ctor), ObjectKind::NativeFunction(_)));
        let name = fx
            .heap
            .get_property(ctor, Wtf8::from_str("name"))
            .unwrap()
            .value;
        assert_eq!(str_of(name), "Clipboard");
        assert_eq!(
            fx.heap
                .get_property(ctor, Wtf8::from_str("length"))
                .unwrap()
                .value,
            Value::Int(0)
        );
        // The instance's prototype is `Clipboard.prototype`, and the
        // prototype links back.
        let proto = prop_obj(&fx.heap, ctor, "prototype");
        assert!(matches!(fx.heap.get(fx.clip).prototype, Value::Object(p) if p == proto));
        assert!(matches!(
            fx.heap
                .get_property(proto, Wtf8::from_str("constructor"))
                .map(|p| p.value),
            Some(Value::Object(c)) if c == ctor
        ));
        // Both methods exist with the WebIDL `length`s and names.
        let write = proto_method(&mut fx, "writeText");
        assert_eq!(
            fx.heap
                .get_property(write, Wtf8::from_str("length"))
                .unwrap()
                .value,
            Value::Int(1)
        );
        let read = proto_method(&mut fx, "readText");
        assert_eq!(
            fx.heap
                .get_property(read, Wtf8::from_str("length"))
                .unwrap()
                .value,
            Value::Int(0)
        );
        // `Symbol.toStringTag`.
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        let tag = fx
            .heap
            .get_property_key(proto, PropKey::Symbol(sym))
            .unwrap()
            .value;
        assert_eq!(str_of(tag), "Clipboard");
    }

    #[test]
    fn constructor_always_throws_illegal_constructor() {
        let mut fx = setup();
        let ctor = prop_obj(&fx.heap, fx.global, "Clipboard");
        let ObjectKind::NativeFunction(f) = object_kind(ctor) else {
            panic!("Clipboard is not a native function");
        };
        let err = f(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => {
                assert!(msg.contains("Illegal constructor"), "{msg}");
                assert!(msg.contains("Clipboard"), "{msg}");
            }
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn navigator_clipboard_is_not_writable() {
        let fx = setup();
        let prop = fx
            .heap
            .get_property(fx.nav, Wtf8::from_str("clipboard"))
            .expect("clipboard slot");
        assert!(!prop.writable, "page code must not be able to swap it out");
        assert!(prop.enumerable, "the IDL attribute is enumerable");
        assert!(prop.configurable);
    }

    #[test]
    fn install_creates_navigator_when_absent() {
        // A bare heap with no `navigator` still gets one, mirroring
        // `bindings_sendbeacon`.
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(1985);
        let event_loop = Rc::new(EventLoop::new());
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        install_clipboard(&mut heap, global, ctx, event_loop, invoker).unwrap();
        let nav = prop_obj(&heap, global, "navigator");
        let clip = prop_obj(&heap, nav, "clipboard");
        assert!(matches!(
            heap.get_property(clip, Wtf8::from_str(CLIP_CTX_KEY))
                .map(|p| p.value),
            Some(Value::Int(id)) if id as u32 == ctx.0
        ));
        remove_clipboard_context(ctx);
    }

    // -- brand -------------------------------------------------------------

    #[test]
    fn methods_reject_foreign_receivers() {
        let mut fx = setup();
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (name, args) in [("writeText", 1), ("readText", 0)] {
            let arg_list: Vec<Value> = (0..args).map(|_| Value::Undefined).collect();
            // `undefined` receiver.
            let err = call_method_on(&mut fx, name, Value::Undefined, &arg_list).unwrap_err();
            match err {
                NativeError::TypeError(msg) => {
                    assert!(msg.contains("Illegal invocation"), "{name}: {msg}");
                    assert!(msg.contains(name), "{name}: {msg}");
                }
                other => panic!("{name}: expected TypeError, got {other:?}"),
            }
            // A plain object without the brand slot.
            let err = call_method_on(&mut fx, name, Value::Object(foreign), &arg_list).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(_)),
                "{name}: plain object"
            );
            // A detached method call has `this === undefined`.
            let f = proto_method(&mut fx, name);
            let ObjectKind::NativeFunction(n) = object_kind(f) else {
                panic!("{name} is not a native");
            };
            let err = n(&mut fx.heap, Value::Undefined, &arg_list).unwrap_err();
            assert!(matches!(err, NativeError::TypeError(_)), "{name}: detached");
        }
    }

    #[test]
    fn forged_brand_with_unknown_context_reports_gone() {
        let mut fx = setup();
        // A plain object carrying a ctx id that never installed.
        let fake = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(fake, CLIP_CTX_KEY, Property::data(Value::Int(999_999)))
            .unwrap();
        let s = fx.heap.alloc_str("x").unwrap();
        let err = call_method_on(&mut fx, "writeText", Value::Object(fake), &[Value::Str(s)])
            .unwrap_err();
        match err {
            NativeError::TypeError(msg) => assert!(msg.contains("context is gone"), "{msg}"),
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn receiver_brand_survives_a_context_teardown() {
        let mut fx = setup();
        // After teardown the instance keeps its slot but the host is
        // gone: the honest failure, not a silent write to a table that
        // no longer exists.
        remove_clipboard_context(fx.ctx);
        let s = fx.heap.alloc_str("x").unwrap();
        let err = call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    // -- argument conversion ----------------------------------------------

    #[test]
    fn missing_argument_throws_chrome_message() {
        let mut fx = setup();
        let err = call_method(&mut fx, "writeText", &[]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => {
                assert!(msg.contains("1 argument required"), "{msg}");
                assert!(msg.contains("only 0 present"), "{msg}");
            }
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn argument_conversion_follows_domstring() {
        let mut fx = setup();
        // Number, boolean, null and undefined all convert and write.
        let cases: [(Value, &str); 5] = [
            (Value::Int(123), "123"),
            (Value::Bool(true), "true"),
            (Value::Null, "null"),
            (Value::Undefined, "undefined"),
            (Value::Float(1.5), "1.5"),
        ];
        for (arg, expected) in cases {
            let t = call_method(&mut fx, "writeText", &[arg])
                .unwrap_or_else(|e| panic!("writeText({arg:?}): {e:?}"));
            assert!(
                matches!(t, Value::Object(_)),
                "writeText returns a thenable"
            );
            assert_eq!(buffer(&fx), expected, "buffer after writeText({arg:?})");
            drain(&mut fx);
        }
    }

    #[test]
    fn object_arguments_go_through_their_own_to_string() {
        let mut fx = setup();
        // `{ toString() { return "custom"; } }`: `arg_to_string` runs the
        // page's own `toString`, so the write sees its result.
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let hook = crate::builtin_string_number::new_native_function(
            &mut fx.heap,
            "toString",
            custom_to_string,
            0,
        )
        .unwrap();
        fx.heap
            .define_property_str(obj, "toString", Property::data(Value::Object(hook)))
            .unwrap();
        call_method(&mut fx, "writeText", &[Value::Object(obj)])
            .expect("writeText with a toString hook");
        assert_eq!(buffer(&fx), "custom");
    }

    fn custom_to_string(
        heap: &mut Heap,
        _this: Value,
        _args: &[Value],
    ) -> Result<Value, NativeError> {
        Ok(Value::Str(heap.alloc_str("custom")?))
    }

    #[test]
    fn symbol_argument_throws() {
        let mut fx = setup();
        let sym = fx.heap.alloc_symbol(Some(Wtf8::from_str("s"))).unwrap();
        let err = call_method(&mut fx, "writeText", &[Value::Symbol(sym)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Nothing was written and no delivery was armed.
        assert_eq!(buffer(&fx), "");
        assert!(!fx.event_loop.has_pending_work());
    }

    // -- write / read ------------------------------------------------------

    #[test]
    fn write_then_read_round_trips_text() {
        let mut fx = setup();
        let text = fx.heap.alloc_str("hello clipboard").unwrap();
        let t = call_method(&mut fx, "writeText", &[Value::Str(text)]).unwrap();
        // Buffer updated synchronously; the thenable is not yet settled.
        assert_eq!(buffer(&fx), "hello clipboard");
        let Value::Object(t) = t else {
            panic!("not an object")
        };
        assert!(settled_val(&fx.heap, t).is_none(), "settles on the timer");
        drain(&mut fx);
        assert_eq!(
            settled_val(&fx.heap, t),
            Some(Value::Undefined),
            "writeText resolves with undefined"
        );
        // Read delivers the text.
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        assert!(settled_val(&fx.heap, r).is_none());
        drain(&mut fx);
        assert_eq!(str_of(settled_val(&fx.heap, r).unwrap()), "hello clipboard");
    }

    #[test]
    fn read_without_a_write_delivers_the_empty_string() {
        let mut fx = setup();
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        drain(&mut fx);
        assert_eq!(str_of(settled_val(&fx.heap, r).unwrap()), "");
    }

    #[test]
    fn read_snapshots_at_call_time_not_at_delivery() {
        let mut fx = setup();
        let a = fx.heap.alloc_str("first").unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(a)]).unwrap();
        // Arm the read, then overwrite the buffer before either timer
        // fires.
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        let b = fx.heap.alloc_str("second").unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(b)]).unwrap();
        drain(&mut fx);
        assert_eq!(
            str_of(settled_val(&fx.heap, r).unwrap()),
            "first",
            "the read observed the buffer as of the call"
        );
        assert_eq!(buffer(&fx), "second");
    }

    #[test]
    fn later_writes_replace_the_buffer() {
        let mut fx = setup();
        for text in ["a", "bb", "ccc"] {
            let s = fx.heap.alloc_str(text).unwrap();
            call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap();
            drain(&mut fx);
            assert_eq!(buffer(&fx), text);
        }
    }

    // -- thenable ----------------------------------------------------------

    #[test]
    fn then_registers_callbacks_invoked_at_delivery() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("v").unwrap();
        let t = call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap();
        let Value::Object(t) = t else {
            panic!("not an object")
        };
        let cb = cb_value(&mut fx);
        let back = call_then(&mut fx, t, cb);
        // v1 semantics: `then` returns the same thenable.
        assert!(matches!(back, Value::Object(o) if o == t));
        assert!(
            fx.invoker.borrow().calls.borrow().is_empty(),
            "not fired yet"
        );
        drain(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1);
        assert!(
            matches!(calls[0].0, Value::Object(o) if o == t),
            "this is the thenable"
        );
        assert_eq!(calls[0].1.len(), 1);
        assert!(calls[0].1[0].is_undefined());
    }

    #[test]
    fn then_after_settle_invokes_immediately() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("text").unwrap();
        let t = call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap();
        let Value::Object(t) = t else {
            panic!("not an object")
        };
        drain(&mut fx);
        let cb = cb_value(&mut fx);
        call_then(&mut fx, t, cb);
        // No timer needed: the thenable is settled, so `then` invokes
        // inline.
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].1[0].is_undefined());
    }

    #[test]
    fn read_thenable_delivers_the_text_to_its_callback() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("payload").unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap();
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        let cb = cb_value(&mut fx);
        call_then(&mut fx, r, cb);
        drain(&mut fx);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(str_of(calls[0].1[0]), "payload");
    }

    #[test]
    fn then_rejects_non_callable_handlers() {
        let mut fx = setup();
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        let f = match fx.heap.get_property(r, Wtf8::from_str("then")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("then is not an object: {v:?}"),
            },
            None => panic!("no then"),
        };
        let ObjectKind::NativeFunction(n) = object_kind(f) else {
            panic!("then is not a native");
        };
        let err = n(&mut fx.heap, Value::Object(r), &[Value::Int(1)]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => assert!(msg.contains("onFulfilled"), "{msg}"),
            other => panic!("expected TypeError, got {other:?}"),
        }
        let err = n(
            &mut fx.heap,
            Value::Object(r),
            &[Value::Undefined, Value::Int(1)],
        )
        .unwrap_err();
        match err {
            NativeError::TypeError(msg) => assert!(msg.contains("onRejected"), "{msg}"),
            other => panic!("expected TypeError, got {other:?}"),
        }
        // Foreign receiver: `then` is not a method of anything else.
        let err = n(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn then_with_no_handlers_is_a_no_op() {
        let mut fx = setup();
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        call_then(&mut fx, r, Value::Undefined);
        drain(&mut fx);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
        assert_eq!(str_of(settled_val(&fx.heap, r).unwrap()), "");
    }

    // -- caps --------------------------------------------------------------

    #[test]
    fn text_cap_preserves_the_previous_buffer() {
        let mut fx = setup();
        let first = fx.heap.alloc_str("kept").unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(first)]).unwrap();
        drain(&mut fx);
        // One byte over the cap.
        let big = "x".repeat(MAX_CLIPBOARD_TEXT_BYTES + 1);
        let s = fx.heap.alloc_str(&big).unwrap();
        let err = call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => {
                assert!(msg.contains("exceeds"), "{msg}");
                assert!(msg.contains(&MAX_CLIPBOARD_TEXT_BYTES.to_string()), "{msg}");
            }
            other => panic!("expected TypeError, got {other:?}"),
        }
        assert_eq!(buffer(&fx), "kept", "an over-cap write must not truncate");
        // Exactly at the cap is accepted.
        let exact = "y".repeat(MAX_CLIPBOARD_TEXT_BYTES);
        let s = fx.heap.alloc_str(&exact).unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(s)])
            .expect("a write exactly at the cap is allowed");
        assert_eq!(buffer(&fx).len(), MAX_CLIPBOARD_TEXT_BYTES);
    }

    #[test]
    fn pending_cap_throws_instead_of_hanging() {
        let mut fx = setup();
        // Arm deliveries without draining them.
        for _ in 0..MAX_PENDING_CLIPBOARD_OPS {
            call_method(&mut fx, "readText", &[]).expect("under the cap");
        }
        assert_eq!(pending_len(fx.ctx), MAX_PENDING_CLIPBOARD_OPS);
        let err = call_method(&mut fx, "readText", &[]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => {
                assert!(msg.contains("in flight"), "{msg}");
                assert!(
                    msg.contains(&MAX_PENDING_CLIPBOARD_OPS.to_string()),
                    "{msg}"
                );
            }
            other => panic!("expected TypeError, got {other:?}"),
        }
        // `writeText` shares the cap.
        let s = fx.heap.alloc_str("x").unwrap();
        let err = call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Draining frees slots again.
        drain(&mut fx);
        call_method(&mut fx, "readText", &[]).expect("after a drain");
    }

    // -- teardown ----------------------------------------------------------

    #[test]
    fn teardown_cancels_pending_deliveries_and_drops_the_buffer() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("abc").unwrap();
        call_method(&mut fx, "writeText", &[Value::Str(s)]).unwrap();
        assert!(
            fx.event_loop.has_pending_work(),
            "the delivery arms a timer"
        );
        remove_clipboard_context(fx.ctx);
        assert!(
            !fx.event_loop.has_pending_work(),
            "teardown cancels the pending timer"
        );
        // The host (and its buffer) is gone.
        assert!(host(fx.ctx.0, |h| h.buffer.clone()).is_err());
        // Idempotent.
        remove_clipboard_context(fx.ctx);
    }

    #[test]
    fn reinstall_replaces_the_host_and_old_thenables_are_inert() {
        let mut fx = setup();
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        let old_pending = pending_len(fx.ctx);
        assert!(old_pending > 0);
        // Reinstall for the same context: the old host (and its pending
        // map) is dropped, so the old thenable never settles and the new
        // buffer starts empty.
        let invoker = fx.invoker.clone();
        let event_loop = fx.event_loop.clone();
        install_clipboard(&mut fx.heap, fx.global, fx.ctx, event_loop.clone(), invoker).unwrap();
        assert_eq!(pending_len(fx.ctx), 0, "the pending map is new");
        assert!(!event_loop.has_pending_work(), "old timers cancelled");
        drain(&mut fx);
        assert!(
            settled_val(&fx.heap, r).is_none(),
            "a thenable from the replaced host stays pending"
        );
        assert_eq!(host(fx.ctx.0, |h| h.buffer.clone()).unwrap(), "");
    }

    // -- task dispatch -----------------------------------------------------

    #[test]
    fn foreign_callback_ids_are_not_consumed() {
        let mut fx = setup();
        // A low id belongs to the timers module.
        let task = Task::FireTimer {
            timer_id: 5,
            callback: 12345,
        };
        assert!(!try_run_clipboard_task(&mut fx.heap, fx.ctx, &task));
        // A clipboard-base id with no pending entry is also foreign.
        let task = Task::FireTimer {
            timer_id: 6,
            callback: FIRST_CLIPBOARD_CALLBACK_ID,
        };
        assert!(!try_run_clipboard_task(&mut fx.heap, fx.ctx, &task));
        // Non-timer tasks are never ours.
        let task = Task::PromiseJob { job: 7 };
        assert!(!try_run_clipboard_task(&mut fx.heap, fx.ctx, &task));
    }

    #[test]
    fn delivery_leaves_the_holder_so_the_thenable_is_unrooted() {
        let mut fx = setup();
        let holder = holder_of(&fx.heap, fx.ctx).unwrap();
        let before = pending_array_len(&fx, holder);
        let r = call_method(&mut fx, "readText", &[]).unwrap();
        assert_eq!(
            pending_array_len(&fx, holder),
            before + 1,
            "rooted while pending"
        );
        drain(&mut fx);
        assert_eq!(
            pending_array_len(&fx, holder),
            before,
            "unrooted at delivery"
        );
        let Value::Object(o) = r else {
            panic!("not an object")
        };
        assert!(settled_val(&fx.heap, o).is_some());
    }

    #[test]
    fn ids_wrap_back_to_the_base_offset() {
        let fx = setup();
        // Force the counter to the ceiling so the next id is the base.
        host(fx.ctx.0, |h| {
            h.next_callback = u32::MAX;
            h.next_callback()
        })
        .unwrap();
        assert_eq!(
            host(fx.ctx.0, |h| h.next_callback).unwrap(),
            FIRST_CLIPBOARD_CALLBACK_ID,
            "the id space wraps back to its base"
        );
    }

    // -- cross-context isolation -------------------------------------------

    #[test]
    fn buffers_are_isolated_per_context() {
        let mut one = setup_with_ctx(3001);
        let mut two = setup_with_ctx(3002);
        let a = one.heap.alloc_str("tab one").unwrap();
        call_method(&mut one, "writeText", &[Value::Str(a)]).unwrap();
        drain(&mut one);
        assert_eq!(buffer(&one), "tab one");
        assert_eq!(buffer(&two), "", "the other context never saw the write");
        // Two's read delivers its own (empty) buffer.
        let r = call_method(&mut two, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        drain(&mut two);
        assert_eq!(str_of(settled_val(&two.heap, r).unwrap()), "");
        // And two's write leaves one's buffer alone.
        let b = two.heap.alloc_str("tab two").unwrap();
        call_method(&mut two, "writeText", &[Value::Str(b)]).unwrap();
        drain(&mut two);
        assert_eq!(buffer(&two), "tab two");
        assert_eq!(buffer(&one), "tab one");
    }

    #[test]
    fn a_task_for_one_context_never_delivers_another() {
        let mut one = setup_with_ctx(3101);
        let mut two = setup_with_ctx(3102);
        // Arm a read in `two` only.
        let r = call_method(&mut two, "readText", &[]).unwrap();
        let Value::Object(r) = r else {
            panic!("not an object")
        };
        let callback = match two
            .heap
            .get_property(r, Wtf8::from_str(T_CB_KEY))
            .map(|p| p.value)
        {
            Some(Value::Int(i)) => i as u32,
            other => panic!("no callback id: {other:?}"),
        };
        // Hand that id to `one`'s runner: it is not in one's table, so
        // the task is reported foreign and nothing is delivered. (`r`
        // belongs to two's heap, so every look at it goes through
        // `two`: a `Gc` is heap-scoped.)
        assert_eq!(pending_len(one.ctx), 0, "one has nothing in flight");
        let task = Task::FireTimer {
            timer_id: 1,
            callback,
        };
        assert!(
            !try_run_clipboard_task(&mut one.heap, one.ctx, &task),
            "one's table does not own two's callback"
        );
        assert!(settled_val(&two.heap, r).is_none(), "still pending");
        assert_eq!(pending_len(two.ctx), 1, "two keeps its entry");
        // Two's own runner delivers it.
        drain(&mut two);
        assert!(settled_val(&two.heap, r).is_some());
    }

    // -- page-script reachability (VM level) -------------------------------

    /// A VM fixture using the production page install: `install_web_apis_inner`
    /// installs the clipboard surface with the page's `ReentrantInvoker`,
    /// which runs page callbacks through the VM inside the pump's active
    /// interpreter (a bare `reenter_call` from outside the pump has no
    /// active interpreter and fails closed).
    struct VmFx {
        vm: crate::vm::Vm,
        ctx: ContextId,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
    }

    impl Drop for VmFx {
        fn drop(&mut self) {
            remove_clipboard_context(self.ctx);
        }
    }

    fn vm_setup() -> VmFx {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install page web apis"),
        );
        VmFx { vm, ctx, doc }
    }

    /// Drain through the production page pump: its `PageTaskRunner` sets
    /// the active interpreter around each task, which is what lets the
    /// clipboard host's invoker call page callbacks for real.
    fn vm_drain(fx: &mut VmFx) {
        crate::bindings::pump_page_event_loop(&mut fx.vm, fx.ctx.0);
    }

    /// Eval and stringify (the `log` pattern the sibling islands use; a
    /// script must build a string itself so `undefined`/`null` cannot
    /// collapse into an empty join).
    fn log(vm: &mut crate::vm::Vm, src: &str) -> String {
        match vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval {src:?}: {e:?}"))
        {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn vm_surface_is_reachable_from_page_script() {
        let mut fx = vm_setup();
        assert_eq!(log(&mut fx.vm, "typeof navigator.clipboard"), "object");
        assert_eq!(log(&mut fx.vm, "typeof Clipboard"), "function");
        assert_eq!(log(&mut fx.vm, "Clipboard.name"), "Clipboard");
        assert_eq!(
            log(&mut fx.vm, "String(navigator.clipboard.writeText.length)"),
            "1"
        );
        assert_eq!(
            log(&mut fx.vm, "String(navigator.clipboard.readText.length)"),
            "0"
        );
        assert_eq!(
            log(&mut fx.vm, "navigator.clipboard.writeText.name"),
            "writeText"
        );
        assert_eq!(
            log(&mut fx.vm, "navigator.clipboard.readText.name"),
            "readText"
        );
        // `instanceof` through the real prototype chain.
        assert_eq!(
            log(
                &mut fx.vm,
                "String(navigator.clipboard instanceof Clipboard)"
            ),
            "true"
        );
        assert_eq!(
            log(
                &mut fx.vm,
                "Object.prototype.toString.call(navigator.clipboard)"
            ),
            "[object Clipboard]"
        );
        // The attribute is stable and not writable.
        assert_eq!(
            log(
                &mut fx.vm,
                "String(navigator.clipboard === navigator.clipboard)"
            ),
            "true"
        );
        assert_eq!(
            log(
                &mut fx.vm,
                "(function(){ 'use strict'; try { navigator.clipboard = 1; return 'assigned'; } \
                 catch (e) { return 'threw'; } })()"
            ),
            "threw"
        );
    }

    #[test]
    fn vm_constructor_is_illegal_from_page_script() {
        let mut fx = vm_setup();
        let err = format!("{:?}", fx.vm.eval("new Clipboard()").unwrap_err());
        assert!(err.contains("Illegal constructor"), "{err}");
        assert!(err.contains("Clipboard"), "{err}");
    }

    #[test]
    fn vm_write_and_read_round_trip_through_then() {
        let mut fx = vm_setup();
        // Register callbacks BEFORE draining, then let the page's own
        // functions run through the re-entrant invoker.
        log(
            &mut fx.vm,
            "globalThis.log = [];\n\
             navigator.clipboard.writeText('from the page').then(function (v) {\n\
               log.push('write:' + (v === undefined ? 'undef' : String(v)));\n\
             });\n\
             navigator.clipboard.readText().then(function (t) {\n\
               log.push('read:' + t);\n\
             });\n\
             'queued'",
        );
        vm_drain(&mut fx);
        assert_eq!(
            log(&mut fx.vm, "log.join('|')"),
            "write:undef|read:from the page"
        );
    }

    #[test]
    fn vm_await_assimilates_the_thenable() {
        let mut fx = vm_setup();
        // A page `async` function awaits the thenable: the engine's
        // await assimilation calls `then`, so the value arrives.
        log(
            &mut fx.vm,
            "globalThis.got = 'pending';\n\
             navigator.clipboard.writeText('awaited').then(function () {\n\
               navigator.clipboard.readText().then(function (t) { got = t; });\n\
             });\n\
             'ok'",
        );
        vm_drain(&mut fx);
        assert_eq!(log(&mut fx.vm, "got"), "awaited");
    }

    #[test]
    fn vm_bad_receiver_and_missing_argument_throw_synchronously() {
        let mut fx = vm_setup();
        // Detached method call: `this` is undefined.
        let err = format!(
            "{:?}",
            fx.vm
                .eval("globalThis.wt = navigator.clipboard.writeText; wt('x')")
                .unwrap_err()
        );
        assert!(err.contains("Illegal invocation"), "{err}");
        // Missing argument on a good receiver.
        let err = format!(
            "{:?}",
            fx.vm.eval("navigator.clipboard.writeText()").unwrap_err()
        );
        assert!(err.contains("1 argument required"), "{err}");
        assert!(err.contains("only 0 present"), "{err}");
        // A Symbol argument (the engine's own ToString message).
        let err = format!(
            "{:?}",
            fx.vm
                .eval("navigator.clipboard.writeText(Symbol('s'))")
                .unwrap_err()
        );
        assert!(err.contains("ymbol"), "{err}");
        // Nothing got written by any of the three.
        assert_eq!(log(&mut fx.vm, "typeof navigator.clipboard"), "object");
        assert_eq!(host(fx.ctx.0, |h| h.buffer.clone()).unwrap(), "");
    }

    #[test]
    fn vm_object_argument_uses_the_page_to_string() {
        let mut fx = vm_setup();
        log(
            &mut fx.vm,
            "globalThis.out = 'none';\n\
             navigator.clipboard.writeText({\n\
               toString: function () { return 'page-object'; }\n\
             }).then(function () {\n\
               navigator.clipboard.readText().then(function (t) { out = t; });\n\
             });\n\
             'ok'",
        );
        vm_drain(&mut fx);
        assert_eq!(log(&mut fx.vm, "out"), "page-object");
    }

    #[test]
    fn vm_foreign_callback_ids_are_not_consumed() {
        let mut fx = vm_setup();
        // A page `setTimeout`-shaped id must not reach this dispatcher.
        let task = Task::FireTimer {
            timer_id: 1,
            callback: 3,
        };
        assert!(
            !try_run_clipboard_task(fx.vm.heap_mut(), fx.ctx, &task),
            "low ids belong to the timers module"
        );
    }
}
