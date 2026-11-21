//! `Element.requestFullscreen()` / `document.exitFullscreen()` bindings.
//!
//! The engine has no windowing awareness, so this island keeps the
//! fullscreen *state* the page can observe and lets the embedder act on
//! it separately if it ever wants to resize a real window. What the page
//! sees is the Fullscreen API's document-level surface:
//!
//! * `element.requestFullscreen()` — make `element` the fullscreen
//!   element;
//! * `document.exitFullscreen()` — clear it;
//! * `document.fullscreenElement` — the fullscreen element, or `null`;
//! * `document.fullscreenEnabled` — always `true` (`false` is only
//!   correct for a document in a sandboxed iframe that forbids it, which
//!   this engine has no notion of);
//! * `fullscreenchange` / `fullscreenerror` listeners on `document`.
//!
//! # Storage model
//!
//! [`install_fullscreen`] puts one holder object on the page global
//! under [`FS_HOLDER_KEY`]. Every JS value this module owns lives in a
//! hidden dense array *under that holder*: the fullscreen element's
//! wrapper, and the per-type listener lists. The Rust-side host
//! ([`FullscreenHost`]) therefore holds no `Gc` handle to a wrapper or a
//! callback — only the context's `global` (rooted by the engine for the
//! page's lifetime, the `bindings_idle`/`bindings_media` precedent) and
//! the active element's *node handle id*, which is plain data.
//!
//! Teardown is [`remove_fullscreen_context`]: it drops the host, so a
//! dispatch afterwards is a no-op and the natives fail closed. The
//! holder (and every wrapper under it) dies with the page global.
//!
//! # The listener seam
//!
//! Nothing in this crate can dispatch a *trusted* event at the document
//! from a bindings island: `run_event_dispatch` is private to
//! `bindings.rs`, and reaching it would mean editing that file. So the
//! island shadows `document.addEventListener` /
//! `document.removeEventListener` with natives that
//!
//! * record `fullscreenchange` / `fullscreenerror` callbacks in the
//!   holder's per-type dense array, and
//! * forward every other event type verbatim to the engine's original
//!   native (captured at install time and stashed on the holder), so the
//!   document's ordinary dispatch path is completely unaffected.
//!
//! Firing then goes through the context's [`JsInvoker`] — the existing
//! seam the timer, fetch and observer paths use — with the synthesized
//! event object as the single argument and the document wrapper as
//! `this`.
//!
//! # Divergences (all deliberate, all pinned by tests)
//!
//! * `requestFullscreen()` returns a *thenable*, not a real `Promise`: a
//!   plain object whose only method is `then(onFulfilled)`, invoked
//!   inline. `catch`/`finally` do not exist on it. This matches the
//!   `navigator.userAgentData.getHighEntropyValues` precedent and keeps
//!   the module free of any event-loop dependency.
//! * The event is fired at `document` only. Per the Fullscreen standard
//!   it is fired at the fullscreen *element* with `bubbles: true`, so an
//!   element-level listener would also see it; this engine's document
//!   listeners are the surface WPT and page code actually use, and the
//!   island has no access to the engine's per-node listener table.
//! * The event object is a plain object (`type`, `target`,
//!   `currentTarget`, `bubbles`, `cancelable`, `composed`, `trusted`,
//!   `defaultPrevented`, `eventPhase`, and no-op
//!   `preventDefault`/`stopPropagation`), not an `Event`-prototype
//!   instance — the same posture as the `matchMedia` change event.
//! * `requestFullscreen()` on the element that is already fullscreen is
//!   a `TypeError` (Chrome re-resolves instead). Requesting on a
//!   *different* element replaces the previous one and fires a single
//!   `fullscreenchange`.
//! * Eligibility is structural, not permission-based: the receiver must
//!   be an element wrapper of this context whose node is an
//!   `Element` connected to the live document. A detached element (one
//!   `createElement` produced and nobody appended) is rejected with a
//!   `TypeError`; there is no user-activation or permissions-policy
//!   gate, and no `fullscreenerror` is ever fired by this module — the
//!   rejection path is a synchronous throw, exactly like every other
//!   argument error in these bindings. The `fullscreenerror` listener
//!   surface exists so that an embedder-driven failure path would have
//!   somewhere to go.
//! * `Element.prototype.requestFullscreen` is installed on the realm's
//!   existing element prototype, so every wrapper (present and future)
//!   sees it. It is *not* installed on `Document`.

// wiring: add "mod bindings_fullscreen;" to lib.rs (alphabetical, after
// `bindings_form_data`); call
// `bindings_fullscreen::install_fullscreen(heap, global, ContextId(id),
// apis.invoker.clone())` from `install_web_apis_inner`, after the
// document wrapper and element prototype exist (next to
// `install_resize`); `bindings_fullscreen::remove_fullscreen_context(id)`
// from `remove_context`. No `BindingRunner` hook and no `event_loop`
// parameter: this module arms no timers and queues no microtasks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::{Document, NodeId, NodeKind};

use crate::bindings::{
    ApiError, ContextId, JsInvoker, apis_rc, arg_to_string, def_accessor, def_native,
    with_temp_root,
};
use crate::builtin_object_array::call_function;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Hidden global property holding this module's holder object. Everything
/// the page must keep alive — the fullscreen element's wrapper and the
/// per-type listener arrays — hangs off it.
const FS_HOLDER_KEY: &str = "\u{0}bowser:fullscreen";

/// Hidden property on the *document wrapper* naming the same holder, so a
/// document-receiver native can reach it without the page global.
const FS_DOC_HOLDER_KEY: &str = "\u{0}bowser:fullscreen:holder";

/// Hidden dense array on the holder: the active fullscreen element's
/// wrapper, at index 0 (empty when nothing is fullscreen). This array is
/// the only root for that wrapper.
const FS_STACK_KEY: &str = "\u{0}bowser:fullscreen:stack";

/// Hidden dense array on the holder: `fullscreenchange` callbacks in
/// registration order.
const FS_CHANGE_KEY: &str = "\u{0}bowser:fullscreen:change";

/// Hidden dense array on the holder: `fullscreenerror` callbacks in
/// registration order.
const FS_ERROR_KEY: &str = "\u{0}bowser:fullscreen:error";

/// Hidden property on the holder: the engine's own `addEventListener`
/// native captured from the document wrapper (or its prototype) at
/// install time. Every non-fullscreen event type is forwarded to it.
const FS_ORIG_ADD_KEY: &str = "\u{0}bowser:fullscreen:addEventListener";

/// Hidden property on the holder: the engine's own `removeEventListener`.
const FS_ORIG_REMOVE_KEY: &str = "\u{0}bowser:fullscreen:removeEventListener";

/// The hidden node-handle slot every element wrapper carries. Mirrors the
/// crate-private `bindings::NODE_KEY`; the string is an engine-internal
/// stable convention shared with `bindings_resize` and
/// `bindings_mutation_obs`.
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

/// Bound on the parent walk that proves a node is connected to the live
/// document. `bowser_dom` guarantees an acyclic tree, so the bound is
/// defensive only (a corrupted arena must not hang a page turn).
const MAX_ANCESTOR_STEPS: usize = 1 << 20;

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// Per-page fullscreen state, keyed by [`ContextId`].
///
/// Holds no `Gc` handle to any wrapper, callback or event: the fullscreen
/// element and every listener live under the holder object hanging off
/// `global`, which the engine roots for the page's lifetime. `global`
/// itself is a cached handle of a rooted object, which is sound for the
/// same reason (`bindings_idle`/`bindings_resize` do the same).
struct FullscreenHost {
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Node handle id of the fullscreen element, `None` when nothing is
    /// fullscreen. The *id* is plain data; the wrapper it names is only
    /// ever reachable through the holder's stack array.
    active: Option<u32>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, FullscreenHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the calling context's [`FullscreenHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut FullscreenHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("fullscreen context is gone"))
    })
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

/// A hidden data property: non-writable, non-enumerable, non-configurable.
/// The engine's internal `define_property_str` still overwrites these on
/// reinstall, so the lock binds page script, not the installer (the
/// `CTX_KEY` precedent).
fn locked_data(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            value: val,
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
}

/// [`def_native`], then re-define it locked, for the same reason.
// Kept for embedders/tests; page realms install through the shadowed
// document listeners instead.
#[allow(dead_code)]
fn locked_native(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    f: crate::value::NativeFn,
) -> Result<(), AllocError> {
    def_native(heap, obj, name, f)?;
    let val = heap
        .get_property(obj, Wtf8::from_str(name))
        .map(|p| p.value)
        .ok_or(AllocError)?;
    locked_data(heap, obj, name, val)
}

/// The module's holder object, reached through the page global.
fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str(FS_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(h)) => Some(h),
        _ => None,
    }
}

/// The module's holder object, reached through the document wrapper.
fn holder_of_doc(heap: &Heap, doc: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(doc, Wtf8::from_str(FS_DOC_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(h)) => Some(h),
        _ => None,
    }
}

/// The hidden dense array under `key` on the holder, if the page has not
/// (illegally) replaced it. The slots are locked, so this failing means
/// the holder itself is gone.
fn dense_of(heap: &Heap, holder: Gc<Object>, key: &str) -> Option<Gc<Object>> {
    match heap
        .get_property(holder, Wtf8::from_str(key))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) if matches!(object_kind(o), ObjectKind::Array) => Some(o),
        _ => None,
    }
}

/// The dense-array values under `key`, copied into a fresh `Vec`. Callers
/// that run page code while holding the copy must protect it (see
/// [`emit`]).
fn snapshot_dense(heap: &Heap, holder: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(arr) = dense_of(heap, holder, key) else {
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

/// Replace the holder's dense array under `key` with a fresh one carrying
/// `values` (dense arrays have no in-place delete; the rebuild idiom the
/// listener paths use). The old array keeps rooting its values until the
/// fresh one is installed, so a caller's `Vec` may be unrooted.
fn rewrite_dense(
    heap: &mut Heap,
    holder: Gc<Object>,
    key: &str,
    values: &[Value],
) -> Result<(), NativeError> {
    let fresh = heap.new_dense_array().map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for v in values {
            heap.dense_push(fresh, *v).map_err(|_| oom())?;
        }
        locked_data(heap, holder, key, Value::Object(fresh)).map_err(|_| oom())?;
        Ok::<(), NativeError>(())
    })
}

fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// The document wrapper hanging off the page global.
fn doc_wrapper_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str("document"))
        .map(|p| p.value)
    {
        Some(Value::Object(d)) => Some(d),
        _ => None,
    }
}

/// The listener-list key for a fullscreen event type, or `None` for any
/// other type (which is forwarded to the engine untouched).
fn listeners_key(etype: &str) -> Option<&'static str> {
    match etype {
        "fullscreenchange" => Some(FS_CHANGE_KEY),
        "fullscreenerror" => Some(FS_ERROR_KEY),
        _ => None,
    }
}

/// Whether `node` is connected to `doc`'s tree, i.e. walking parents
/// reaches the document root. Detached subtrees (`createElement`d and
/// never appended) fail here; so does a node from another document.
fn in_document(doc: &Document, node: NodeId) -> bool {
    let root = doc.root();
    let mut cur = node;
    for _ in 0..MAX_ANCESTOR_STEPS {
        if cur == root {
            return true;
        }
        match doc.parent(cur) {
            Some(p) => cur = p,
            None => return false,
        }
    }
    false
}
// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------

/// `Failed to execute ... on 'Element'` in the codebase's house style.
fn element_error(msg: &str) -> NativeError {
    type_error(format!(
        "Failed to execute 'requestFullscreen' on 'Element': {msg}"
    ))
}

fn readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn noop(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// Ordinary `[[Get]]` of `name` on `obj`, own property first, then the
/// prototype chain. Used to capture the engine's `addEventListener` /
/// `removeEventListener` natives before this module shadows them.
fn lookup(heap: &Heap, obj: Gc<Object>, name: &str) -> Option<Value> {
    let key = Wtf8::from_str(name);
    let mut cur = obj;
    for _ in 0..64 {
        if let Some(p) = heap.get_property(cur, key) {
            return Some(p.value);
        }
        if let Some(a) = heap.get_accessor(cur, key) {
            // An accessor here would mean the engine changed shape under
            // us; take the getter value only when it is a plain data
            // native, which it never is on this path.
            let _ = a;
            return None;
        }
        match heap.get(cur).prototype {
            Value::Object(p) => cur = p,
            _ => return None,
        }
    }
    None
}

fn orig_native(heap: &Heap, holder: Gc<Object>, key: &str) -> Option<Value> {
    match heap
        .get_property(holder, Wtf8::from_str(key))
        .map(|p| p.value)
    {
        Some(v @ Value::Object(o)) if matches!(object_kind(o), ObjectKind::NativeFunction(_)) => {
            Some(v)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Thenable
// ---------------------------------------------------------------------------

/// `then(onFulfilled)` on the object [`build_thenable`] mints: the
/// promise-shaped surface `await` and `.then(...)` need, resolved inline.
fn n_then(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let arg = args.first().copied().unwrap_or(Value::Undefined);
    if matches!(arg, Value::Undefined | Value::Null) {
        return Ok(Value::Undefined);
    }
    if !is_callable(arg) {
        return Err(type_error("then: argument is not a function"));
    }
    call_function(heap, arg, Value::Undefined, &[Value::Undefined])?;
    Ok(Value::Undefined)
}

/// A settled-on-read stand-in for the promise `requestFullscreen()` /
/// `exitFullscreen()` return. Settled, so `then` fires its callback
/// inline; there is no `catch`/`finally` (nothing can reject).
fn build_thenable(heap: &mut Heap) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let f = new_native_function(heap, "then", n_then, 1).map_err(|_| oom())?;
        locked_data(heap, obj, "then", Value::Object(f)).map_err(|_| oom())?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// Event objects and firing
// ---------------------------------------------------------------------------

/// Build one plain event object for `etype`. Minimal by design (see the
/// module docs): it carries the members page code actually reads and a
/// no-op `preventDefault`/`stopPropagation`, and it is not an
/// `Event`-prototype instance.
fn build_event(heap: &mut Heap, doc: Gc<Object>, etype: &str) -> Result<Gc<Object>, NativeError> {
    let event = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str(etype).map_err(|_| oom())?;
        locked_data(heap, event, "type", Value::Str(type_str)).map_err(|_| oom())?;
        // `fullscreenchange`/`fullscreenerror` do not bubble and are not
        // cancelable at the document (Fullscreen fires them at the
        // element with `bubbles: true`; we fire at the document, so the
        // bubble flag is reported as false to stay self-consistent).
        locked_data(heap, event, "bubbles", Value::Bool(false)).map_err(|_| oom())?;
        locked_data(heap, event, "cancelable", Value::Bool(false)).map_err(|_| oom())?;
        locked_data(heap, event, "composed", Value::Bool(true)).map_err(|_| oom())?;
        locked_data(heap, event, "target", Value::Object(doc)).map_err(|_| oom())?;
        locked_data(heap, event, "currentTarget", Value::Object(doc)).map_err(|_| oom())?;
        locked_data(heap, event, "trusted", Value::Bool(true)).map_err(|_| oom())?;
        locked_data(heap, event, "defaultPrevented", Value::Bool(false)).map_err(|_| oom())?;
        locked_data(heap, event, "eventPhase", Value::Int(2)).map_err(|_| oom())?;
        def_native(heap, event, "preventDefault", noop).map_err(|_| oom())?;
        def_native(heap, event, "stopPropagation", noop).map_err(|_| oom())?;
        Ok::<(), NativeError>(())
    })?;
    Ok(event)
}

/// Fire one fullscreen event at the document wrapper, invoking every
/// registered listener with the synthesized event. Returns the number of
/// invocations.
///
/// Report-and-continue: a missing holder, a missing document wrapper or
/// an allocation failure drops the notification (never half-delivers),
/// and a throwing listener is swallowed by the invoker `let _ =` — one
/// bad callback must not stop the others (the timer/observer discipline).
fn emit(heap: &mut Heap, ctx: u32, etype: &str) -> usize {
    let Ok((global, invoker)) = host(ctx, |h| (h.global, h.invoker.clone())) else {
        return 0;
    };
    let Some(holder) = holder_of(heap, global) else {
        return 0;
    };
    let Some(key) = listeners_key(etype) else {
        return 0;
    };
    let Some(doc) = doc_wrapper_of(heap, global) else {
        return 0;
    };
    let Ok(event) = build_event(heap, doc, etype) else {
        return 0;
    };
    let listeners = snapshot_dense(heap, holder, key);
    if listeners.is_empty() {
        return 0;
    }
    // The event, the document (`this` for every invocation) and every
    // listener must survive the invocations: a listener may register or
    // remove listeners — rewriting the holder's dense array, the one we
    // copied from — or even delete `global.document`, and every Rust
    // local here is invisible to the collector. Root the whole batch.
    let base = heap.protect(Value::Object(event));
    heap.protect(Value::Object(doc));
    for v in &listeners {
        heap.protect(*v);
    }
    let mut fired = 0usize;
    // `this` is the document (the dispatch target); the event arrives as
    // the single argument, which is the observable contract.
    for func in listeners {
        let _ = invoker
            .borrow()
            .call(heap, func, Value::Object(doc), &[Value::Object(event)]);
        fired += 1;
    }
    heap.release_temp(base);
    fired
}

// ---------------------------------------------------------------------------
// `Element.requestFullscreen()`
// ---------------------------------------------------------------------------

fn n_request_fullscreen(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    // Receiver shape first: a prototype method called on a primitive is
    // the interface's "Illegal invocation" shape, not the generic web-API
    // receiver error (Chrome's message for this exact case).
    let Value::Object(wrapper) = this else {
        return Err(element_error("Illegal invocation"));
    };
    let rc = apis_rc(heap, this)?;
    let ctx = rc.borrow().context_id().0;
    // The element's wrapper must carry a live node handle.
    let handle = match heap
        .get_property(wrapper, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(h)) if h >= 0 => h as u32,
        _ => return Err(element_error("the receiver is not an element")),
    };
    // Structural eligibility: an `Element` connected to the live document.
    // The document borrow is scoped so no heap work happens while held.
    {
        let g = rc.borrow();
        let doc_rc = g.live_document()?;
        let Some(node) = g.node_of_handle(handle) else {
            return Err(element_error("the receiver is not an element"));
        };
        let doc = doc_rc.borrow();
        if !matches!(doc.kind(node), NodeKind::Element(_)) {
            return Err(element_error("the receiver is not an element"));
        }
        if !in_document(&doc, node) {
            return Err(element_error("the element is not connected to a document"));
        }
    }

    let (global, already) = host(ctx, |h| (h.global, h.active == Some(handle)))?;
    if already {
        return Err(type_error(
            "Failed to execute 'requestFullscreen' on 'Element': the element is already the fullscreen element",
        ));
    }
    let Some(holder) = holder_of(heap, global) else {
        return Err(type_error("fullscreen context is gone"));
    };
    // Record the state *before* firing, so a listener reading
    // `document.fullscreenElement` inside its callback sees the element
    // (the ordering the spec requires).
    rewrite_dense(heap, holder, FS_STACK_KEY, &[this])?;
    host(ctx, |h| h.active = Some(handle))?;
    emit(heap, ctx, "fullscreenchange");
    build_thenable(heap)
}

// ---------------------------------------------------------------------------
// `Document.exitFullscreen()`
// ---------------------------------------------------------------------------

fn n_exit_fullscreen(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let rc = apis_rc(heap, this)?;
    let ctx = rc.borrow().context_id().0;
    let Value::Object(doc) = this else {
        return Err(type_error(
            "Failed to execute 'exitFullscreen' on 'Document': Illegal invocation",
        ));
    };
    let Some(holder) = holder_of_doc(heap, doc) else {
        return Err(type_error(
            "Failed to execute 'exitFullscreen' on 'Document': Illegal invocation",
        ));
    };
    let active = host(ctx, |h| h.active)?;
    // Per the Fullscreen standard, exiting while nothing is fullscreen
    // resolves (it does not reject).
    if active.is_none() {
        return build_thenable(heap);
    }
    rewrite_dense(heap, holder, FS_STACK_KEY, &[])?;
    host(ctx, |h| h.active = None)?;
    emit(heap, ctx, "fullscreenchange");
    build_thenable(heap)
}

// ---------------------------------------------------------------------------
// `Document.fullscreenElement` / `Document.fullscreenEnabled`
// ---------------------------------------------------------------------------

fn n_fullscreen_element_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Ok(Value::Null);
    };
    let Some(holder) = holder_of_doc(heap, doc) else {
        return Ok(Value::Null);
    };
    Ok(dense_of(heap, holder, FS_STACK_KEY)
        .and_then(|arr| heap.dense_get(arr, 0))
        .unwrap_or(Value::Null))
}

/// `fullscreenEnabled`: always `true`. The `false` case is a document in
/// a sandboxed iframe that withholds the token, which this engine has no
/// notion of (see the module docs).
fn n_fullscreen_enabled_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Err(type_error("fullscreenEnabled getter: invalid receiver"));
    };
    if holder_of_doc(heap, doc).is_none() {
        return Err(type_error("fullscreenEnabled getter: invalid receiver"));
    }
    Ok(Value::Bool(true))
}

// ---------------------------------------------------------------------------
// The listener seam: shadowed `document.addEventListener` /
// `removeEventListener`
// ---------------------------------------------------------------------------

/// Record (or forward) one listener registration.
///
/// `fullscreenchange` / `fullscreenerror` land in the holder's per-type
/// dense array; **every other type** is forwarded untouched to the
/// engine's original native, so the document's ordinary dispatch is
/// byte-for-byte what it was before this module was installed.
///
/// Documented divergences: the `options` argument (`capture`, `once`,
/// `passive`, `signal`) is ignored for the two fullscreen types, and
/// duplicate registrations dedup on the callback alone rather than on
/// `(callback, capture)`.
fn n_shadow_add_event_listener(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Err(type_error("addEventListener: invalid receiver"));
    };
    let Some(holder) = holder_of_doc(heap, doc) else {
        return Err(type_error("addEventListener: invalid receiver"));
    };
    // `type` coerces first (a Symbol throws before anything is recorded).
    let etype = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if let Some(key) = listeners_key(&etype) {
        let listener = args.get(1).copied().unwrap_or(Value::Undefined);
        // WHATWG DOM `addEventListener` step 1: a null callback is a
        // no-op. A non-callable one is the WebIDL "null" conversion —
        // also a no-op here (the `matchMedia` precedent).
        if !is_callable(listener) {
            return Ok(Value::Undefined);
        }
        let mut current = snapshot_dense(heap, holder, key);
        if current.contains(&listener) {
            return Ok(Value::Undefined);
        }
        current.push(listener);
        rewrite_dense(heap, holder, key, &current)?;
        return Ok(Value::Undefined);
    }
    match orig_native(heap, holder, FS_ORIG_ADD_KEY) {
        Some(orig) => {
            call_function(heap, orig, this, args)?;
            Ok(Value::Undefined)
        }
        // No captured original (a bare-heap install): the event cannot be
        // observed, but the call must not throw at the page.
        None => Ok(Value::Undefined),
    }
}

fn n_shadow_remove_event_listener(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Err(type_error("removeEventListener: invalid receiver"));
    };
    let Some(holder) = holder_of_doc(heap, doc) else {
        return Err(type_error("removeEventListener: invalid receiver"));
    };
    let etype = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if let Some(key) = listeners_key(&etype) {
        let listener = args.get(1).copied().unwrap_or(Value::Undefined);
        let current = snapshot_dense(heap, holder, key);
        let mut kept: Vec<Value> = Vec::with_capacity(current.len());
        let mut removed = false;
        for v in current {
            if !removed && v == listener {
                removed = true;
                continue;
            }
            kept.push(v);
        }
        if removed {
            rewrite_dense(heap, holder, key, &kept)?;
        }
        return Ok(Value::Undefined);
    }
    match orig_native(heap, holder, FS_ORIG_REMOVE_KEY) {
        Some(orig) => {
            call_function(heap, orig, this, args)?;
            Ok(Value::Undefined)
        }
        None => Ok(Value::Undefined),
    }
}

// `document.dispatchEvent` is untouched by this module: a page that
// synthesizes its own `fullscreenchange` still goes through the engine's
// ordinary dispatch, and its document listeners see it there. The two
// listener stores are separate, so a synthesized event does *not* reach
// the listeners this module records — documented divergence.

// ---------------------------------------------------------------------------
// Install / teardown
// ---------------------------------------------------------------------------

/// Install the fullscreen surface for one page context.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx` is
/// the [`ContextId`] the installation registers under, and `invoker`
/// fires the `fullscreenchange` / `fullscreenerror` listeners.
///
/// Installs, in order: the holder (and its empty arrays) on `global`; the
/// holder link plus `exitFullscreen`, `fullscreenElement`,
/// `fullscreenEnabled` and the two shadowed listener natives on the
/// document wrapper; and `requestFullscreen` on the realm's element
/// prototype (reached through the document wrapper's `[[Prototype]]`, so
/// every wrapper — present and future — sees it).
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// and resets the recorded fullscreen element.
pub fn install_fullscreen(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // A realm can be installed twice: `install_web_apis` installs this
    // surface for page realms, and embedders/tests may call this function
    // again with their own invoker. Re-shadowing `document.addEventListener`
    // would capture OUR OWN shadow as the captured "original" and recurse
    // forever on every non-fullscreen event. Keep the existing holder
    // (and, crucially, its captured engine natives) and replace only the
    // per-context host state.
    let existing_holder = holder_of(heap, global);
    let reinstall = existing_holder.is_some();
    let holder = match existing_holder {
        Some(h) => h,
        None => {
            let h = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            with_temp_root(heap, Value::Object(h), |heap| {
                for key in [FS_STACK_KEY, FS_CHANGE_KEY, FS_ERROR_KEY] {
                    let arr = heap.new_dense_array()?;
                    locked_data(heap, h, key, Value::Object(arr))?;
                }
                locked_data(heap, global, FS_HOLDER_KEY, Value::Object(h))?;
                Ok::<(), AllocError>(())
            })?;
            h
        }
    };

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            FullscreenHost {
                invoker,
                global,
                active: None,
            },
        );
    });

    if reinstall {
        return Ok(());
    }

    let Some(doc) = doc_wrapper_of(heap, global) else {
        // A bare heap with no document: the host is registered, but there
        // is no receiver to hang the document surface on. Requests fail
        // closed through the absent holder link.
        return Ok(());
    };
    let element_proto = match heap.get(doc).prototype {
        Value::Object(p) => Some(p),
        _ => None,
    };
    with_temp_root(heap, Value::Object(doc), |heap| {
        locked_data(heap, doc, FS_DOC_HOLDER_KEY, Value::Object(holder))?;
        // Capture the engine's own listener natives *before* shadowing
        // them: every non-fullscreen type is forwarded to these.
        for (key, name) in [
            (FS_ORIG_ADD_KEY, "addEventListener"),
            (FS_ORIG_REMOVE_KEY, "removeEventListener"),
        ] {
            if let Some(v) = lookup(heap, doc, name) {
                locked_data(heap, holder, key, v)?;
            }
        }
        def_native(heap, doc, "exitFullscreen", n_exit_fullscreen)?;
        def_native(heap, doc, "addEventListener", n_shadow_add_event_listener)?;
        def_native(
            heap,
            doc,
            "removeEventListener",
            n_shadow_remove_event_listener,
        )?;
        def_accessor(
            heap,
            doc,
            "fullscreenElement",
            n_fullscreen_element_get,
            readonly_set,
        )?;
        def_accessor(
            heap,
            doc,
            "fullscreenEnabled",
            n_fullscreen_enabled_get,
            readonly_set,
        )?;
        if let Some(proto) = element_proto {
            def_native(heap, proto, "requestFullscreen", n_request_fullscreen)?;
        }
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// Tear down a context's fullscreen state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes.
///
/// The holder and every wrapper it roots die with the page global; this
/// drops the bookkeeping that would otherwise dispatch to them. Safe for
/// an unknown id, and idempotent.
pub fn remove_fullscreen_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, install_web_apis, n_get_element_by_id};
    use crate::event_loop::EventLoop;
    use crate::value::NativeFn;
    use bowser_dom::Document;
    use std::cell::Cell;

    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        fail: Cell<bool>,
    }

    impl Default for FakeInvoker {
        fn default() -> Self {
            FakeInvoker {
                calls: RefCell::new(Vec::new()),
                fail: Cell::new(false),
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
            if self.fail.get() {
                return Err(InvokeError("listener threw".into()));
            }
            Ok(Value::Undefined)
        }
    }

    fn probe(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn probe_b(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    thread_local! {
        // Counts `then` callbacks that actually ran, for the thenable test
        // (a native cannot capture, so the record is module-local state).
        static THEN_HITS: Cell<u32> = const { Cell::new(0) };
    }

    fn then_marker(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        THEN_HITS.with(|c| c.set(c.get() + 1));
        Ok(Value::Undefined)
    }

    /// A real `install_web_apis` context over a parsed document (the
    /// `bindings_resize` fixture), with this module's install on top.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        /// The document `Rc` must outlive the context: `WebApis` keeps only
        /// a `Weak`, so dropping it strands every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_fullscreen_context(self.ctx);
        }
    }

    const HTML: &str =
        "<html><body><div id='a'><span id='b'>hi</span></div><p id='c'></p></body></html>";

    fn setup_with(html: &str) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            Rc::new(EventLoop::new()),
            invoker_obj.clone(),
            "Test/1.0",
        )
        .unwrap();
        install_fullscreen(&mut heap, global, ctx, invoker_obj).unwrap();
        Fx {
            heap,
            global,
            ctx,
            doc,
            invoker,
        }
    }

    fn setup() -> Fx {
        setup_with(HTML)
    }

    fn global_val(fx: &Fx) -> Value {
        Value::Object(fx.global)
    }

    fn prop(fx: &Fx, obj: Value, name: &str) -> Option<Value> {
        let Value::Object(o) = obj else {
            panic!("not an object: {obj:?}");
        };
        fx.heap
            .get_property(o, Wtf8::from_str(name))
            .map(|p| p.value)
    }

    fn doc_val(fx: &Fx) -> Value {
        prop(fx, global_val(fx), "document").expect("document installed")
    }

    fn element_proto(fx: &Fx) -> Gc<Object> {
        let Value::Object(doc) = doc_val(fx) else {
            panic!("document not an object");
        };
        match fx.heap.get(doc).prototype {
            Value::Object(p) => p,
            other => panic!("document prototype is {other:?}"),
        }
    }

    fn holder(fx: &Fx) -> Gc<Object> {
        holder_of(&fx.heap, fx.global).expect("holder installed")
    }

    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc = doc_val(fx);
        let id_val = Value::Str(fx.heap.alloc_str(id).unwrap());
        let out = n_get_element_by_id(&mut fx.heap, doc, &[id_val]).expect("getElementById");
        assert!(matches!(out, Value::Object(_)), "element {id}: {out:?}");
        out
    }

    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    /// Invoke a document-wrapper method by name.
    fn call_doc(fx: &mut Fx, doc: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let v = prop(fx, doc, name).unwrap_or_else(|| panic!("document.{name} present"));
        let Value::Object(f) = v else {
            panic!("document.{name} is not an object: {v:?}");
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, doc, args),
            k => panic!("document.{name} is not a native: {k:?}"),
        }
    }

    /// Invoke a method found on the element prototype with an arbitrary
    /// receiver (the `requestFullscreen.call(forged, ...)` shape).
    fn call_element(
        fx: &mut Fx,
        receiver: Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let proto = element_proto(fx);
        let v = fx
            .heap
            .get_property(proto, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("{name} present on the element prototype"))
            .value;
        let Value::Object(f) = v else {
            panic!("{name} is not an object: {v:?}");
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, receiver, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    fn add_listener(fx: &mut Fx, etype: &str, cb: Value) -> Result<Value, NativeError> {
        let t = Value::Str(fx.heap.alloc_str(etype).unwrap());
        call_doc(fx, doc_val(fx), "addEventListener", &[t, cb])
    }

    fn remove_listener(fx: &mut Fx, etype: &str, cb: Value) -> Result<Value, NativeError> {
        let t = Value::Str(fx.heap.alloc_str(etype).unwrap());
        call_doc(fx, doc_val(fx), "removeEventListener", &[t, cb])
    }

    fn fullscreen_element(fx: &mut Fx) -> Value {
        let doc = doc_val(fx);
        n_fullscreen_element_get(&mut fx.heap, doc, &[]).unwrap()
    }

    fn request(fx: &mut Fx, el: Value) -> Result<Value, NativeError> {
        call_element(fx, el, "requestFullscreen", &[])
    }

    fn exit(fx: &mut Fx) -> Result<Value, NativeError> {
        call_doc(fx, doc_val(fx), "exitFullscreen", &[])
    }

    fn listener_count(fx: &Fx, key: &str) -> usize {
        snapshot_dense(&fx.heap, holder(fx), key).len()
    }

    fn fired(fx: &Fx) -> Vec<Value> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(f, _, _)| *f)
            .collect()
    }

    // -- install and surface -------------------------------------------------

    #[test]
    fn install_exposes_the_document_surface() {
        let mut fx = setup();
        let doc = doc_val(&fx);
        assert!(matches!(
            prop(&fx, doc, "exitFullscreen"),
            Some(Value::Object(o)) if matches!(object_kind(o), ObjectKind::NativeFunction(_))
        ));
        assert_eq!(fullscreen_element(&mut fx), Value::Null);
        assert_eq!(
            n_fullscreen_enabled_get(&mut fx.heap, doc, &[]).unwrap(),
            Value::Bool(true)
        );
        // `requestFullscreen` lives on the element prototype, so every
        // wrapper — present and future — resolves it through the chain.
        let proto = element_proto(&fx);
        assert!(matches!(
            fx.heap.get_property(proto, Wtf8::from_str("requestFullscreen")),
            Some(p) if matches!(p.value, Value::Object(f)
                if matches!(object_kind(f), ObjectKind::NativeFunction(_)))
        ));
        let el = elem_by_id(&mut fx, "a");
        assert!(
            request(&mut fx, el).is_ok(),
            "an instance resolves the method"
        );
    }

    #[test]
    fn hidden_slots_are_locked() {
        let fx = setup();
        let h = holder(&fx);
        for key in [FS_STACK_KEY, FS_CHANGE_KEY, FS_ERROR_KEY] {
            let p = fx
                .heap
                .get_property(h, Wtf8::from_str(key))
                .unwrap_or_else(|| panic!("missing {key}"));
            assert!(
                !p.writable && !p.enumerable && !p.configurable,
                "hidden slot {key} must be locked"
            );
        }
        let global_prop = fx
            .heap
            .get_property(fx.global, Wtf8::from_str(FS_HOLDER_KEY))
            .expect("holder on global");
        assert!(
            !global_prop.writable && !global_prop.enumerable && !global_prop.configurable,
            "the holder must be locked against page writes"
        );
        let Value::Object(doc) = doc_val(&fx) else {
            panic!("document not an object");
        };
        let link = fx
            .heap
            .get_property(doc, Wtf8::from_str(FS_DOC_HOLDER_KEY))
            .expect("holder link on document");
        assert!(!link.writable && !link.enumerable && !link.configurable);
    }

    // -- request -------------------------------------------------------------

    #[test]
    fn request_sets_the_element_and_fires_change() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        assert_eq!(listener_count(&fx, FS_CHANGE_KEY), 1);

        let el = elem_by_id(&mut fx, "a");
        let thenable = request(&mut fx, el).expect("requestFullscreen");
        assert!(matches!(thenable, Value::Object(_)));
        assert_eq!(fullscreen_element(&mut fx), el);

        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1, "one fullscreenchange");
        let (f, this, args) = &calls[0];
        assert_eq!(*f, cb, "the stored callback ran");
        assert_eq!(*this, doc_val(&fx), "this = the document");
        assert_eq!(args.len(), 1);
        let Value::Object(evt) = args[0] else {
            panic!("event is not an object");
        };
        let field = |name: &str| {
            fx.heap
                .get_property(evt, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("event has {name}"))
                .value
        };
        assert!(matches!(field("type"), Value::Str(s) if s.as_wtf8() == "fullscreenchange"));
        assert!(matches!(field("trusted"), Value::Bool(true)));
        assert!(
            matches!(field("target"), Value::Object(o) if o == match doc_val(&fx) {
                Value::Object(d) => d,
                _ => panic!(),
            })
        );
    }

    #[test]
    fn requesting_the_active_element_again_throws() {
        let mut fx = setup();
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).expect("first request");
        let err = request(&mut fx, el).expect_err("second request");
        assert!(
            matches!(err, NativeError::TypeError(ref m)
                if m.contains("already the fullscreen element")),
            "{err:?}"
        );
        assert_eq!(fullscreen_element(&mut fx), el, "state is untouched");
    }

    #[test]
    fn requesting_a_different_element_replaces_it() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        let a = elem_by_id(&mut fx, "a");
        let c = elem_by_id(&mut fx, "c");
        request(&mut fx, a).expect("request a");
        request(&mut fx, c).expect("request c");
        assert_eq!(fullscreen_element(&mut fx), c);
        assert_eq!(fired(&fx), vec![cb, cb], "one change per transition");
    }

    #[test]
    fn request_returns_a_thenable_that_resolves_inline() {
        THEN_HITS.with(|c| c.set(0));
        let mut fx = setup();
        let el = elem_by_id(&mut fx, "a");
        let thenable = request(&mut fx, el).unwrap();
        let Value::Object(t) = thenable else {
            panic!("not an object");
        };
        // `catch`/`finally` do not exist: nothing can reject.
        assert!(fx.heap.get_property(t, Wtf8::from_str("catch")).is_none());
        assert!(fx.heap.get_property(t, Wtf8::from_str("finally")).is_none());
        let then = fx
            .heap
            .get_property(t, Wtf8::from_str("then"))
            .expect("then present")
            .value;
        let Value::Object(f) = then else {
            panic!("then is not an object");
        };
        let ObjectKind::NativeFunction(nf) = object_kind(f) else {
            panic!("then is not a native");
        };
        let cb = callable(&mut fx, then_marker);
        nf(&mut fx.heap, Value::Object(t), &[cb]).expect("then");
        assert_eq!(THEN_HITS.with(|c| c.get()), 1, "then fired inline");
        // A non-callable argument is the WebIDL error, not a silent skip.
        let err = nf(&mut fx.heap, Value::Object(t), &[Value::Int(1)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    // -- exit ----------------------------------------------------------------

    #[test]
    fn exit_clears_the_element_and_fires_change() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).expect("request");
        exit(&mut fx).expect("exitFullscreen");
        assert_eq!(fullscreen_element(&mut fx), Value::Null);
        assert_eq!(fired(&fx), vec![cb, cb]);
    }

    #[test]
    fn exit_with_nothing_fullscreen_is_silent_and_resolves() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        let thenable = exit(&mut fx).expect("exitFullscreen");
        assert!(
            matches!(thenable, Value::Object(_)),
            "exiting twice resolves, never rejects"
        );
        assert!(fired(&fx).is_empty(), "no transition, no event");
        assert_eq!(fullscreen_element(&mut fx), Value::Null);
    }

    // -- rejections ----------------------------------------------------------

    #[test]
    fn detached_elements_are_rejected() {
        let mut fx = setup();
        let doc = doc_val(&fx);
        let name = Value::Str(fx.heap.alloc_str("div").unwrap());
        let el = call_doc(&mut fx, doc, "createElement", &[name]).expect("createElement");
        let err = request(&mut fx, el).expect_err("detached element");
        assert!(
            matches!(err, NativeError::TypeError(ref m)
                if m.contains("not connected to a document")),
            "{err:?}"
        );
        assert_eq!(fullscreen_element(&mut fx), Value::Null);
    }

    #[test]
    fn non_element_receivers_are_rejected() {
        let mut fx = setup();
        let doc = doc_val(&fx);
        // The document wrapper carries no node handle.
        let err = request(&mut fx, doc).expect_err("document receiver");
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("not an element")),
            "{err:?}"
        );
        let plain = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap(),
        );
        let err = request(&mut fx, plain).expect_err("plain object");
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        let err = request(&mut fx, Value::Int(1)).expect_err("primitive receiver");
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("Illegal invocation")),
            "{err:?}"
        );
    }

    /// A wrapper whose node handle this context does not know (a stale
    /// handle, or one minted by another realm's table) is rejected rather
    /// than resolving to an unrelated node.
    #[test]
    fn unknown_node_handles_are_rejected() {
        let mut fx = setup();
        let forged = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(
                forged,
                crate::bindings::CTX_KEY,
                Property::data(Value::Int(fx.ctx.0 as i32)),
            )
            .unwrap();
        fx.heap
            .define_property_str(forged, NODE_HANDLE_KEY, Property::data(Value::Int(999_999)))
            .unwrap();
        let err = request(&mut fx, Value::Object(forged)).expect_err("stale handle");
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("not an element")),
            "{err:?}"
        );
    }

    // -- listeners -----------------------------------------------------------

    #[test]
    fn listeners_dedup_and_remove() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        assert_eq!(listener_count(&fx, FS_CHANGE_KEY), 1, "one registration");
        remove_listener(&mut fx, "fullscreenchange", cb).unwrap();
        assert_eq!(listener_count(&fx, FS_CHANGE_KEY), 0);
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).unwrap();
        assert!(fired(&fx).is_empty(), "nothing registered, nothing fired");
    }

    #[test]
    fn non_callable_listeners_are_ignored() {
        let mut fx = setup();
        add_listener(&mut fx, "fullscreenchange", Value::Int(1)).unwrap();
        add_listener(&mut fx, "fullscreenchange", Value::Null).unwrap();
        add_listener(&mut fx, "fullscreenchange", Value::Undefined).unwrap();
        assert_eq!(listener_count(&fx, FS_CHANGE_KEY), 0);
        // A Symbol still throws: `type` coerces before the callback is
        // considered, exactly as WebIDL's argument order requires.
        let sym_gc = fx
            .heap
            .well_known_symbol(crate::gc::WellKnown::Iterator)
            .unwrap();
        let sym = Value::Symbol(sym_gc);
        let doc = doc_val(&fx);
        let err =
            n_shadow_add_event_listener(&mut fx.heap, doc, &[sym, Value::Int(1)]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_) | NativeError::JsThrown(_)),
            "{err:?}"
        );
    }

    /// Non-fullscreen event types go to the engine's own
    /// `addEventListener`, so the document's ordinary dispatch is
    /// unaffected by the shadow.
    #[test]
    fn other_event_types_are_forwarded_to_the_engine() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "click", cb).unwrap();
        assert_eq!(
            listener_count(&fx, FS_CHANGE_KEY),
            0,
            "a non-fullscreen type is not recorded by this module"
        );
        // The engine's own dispatch still reaches it.
        let doc = doc_val(&fx);
        let t = Value::Str(fx.heap.alloc_str("click").unwrap());
        let evt = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(evt, "type", Property::data(t))
            .unwrap();
        call_element(&mut fx, doc, "dispatchEvent", &[Value::Object(evt)]).expect("dispatchEvent");
        assert_eq!(fired(&fx), vec![cb], "the click listener ran");

        // Removal forwards too: the second dispatch reaches nothing.
        remove_listener(&mut fx, "click", cb).unwrap();
        let evt2 = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(evt2, "type", Property::data(t))
            .unwrap();
        call_element(&mut fx, doc, "dispatchEvent", &[Value::Object(evt2)]).expect("dispatchEvent");
        assert_eq!(fired(&fx).len(), 1, "no second invocation after removal");
    }

    #[test]
    fn a_throwing_listener_does_not_stop_the_others() {
        let mut fx = setup();
        let a = callable(&mut fx, probe);
        let b = callable(&mut fx, probe_b);
        add_listener(&mut fx, "fullscreenchange", a).unwrap();
        add_listener(&mut fx, "fullscreenchange", b).unwrap();
        fx.invoker.borrow_mut().fail.set(true);
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).expect("request");
        assert_eq!(fired(&fx), vec![a, b], "report-and-continue");
    }

    /// Both fullscreen types are independent stores.
    #[test]
    fn the_two_fullscreen_types_are_separate() {
        let mut fx = setup();
        let change = callable(&mut fx, probe);
        let error = callable(&mut fx, probe_b);
        add_listener(&mut fx, "fullscreenerror", error).unwrap();
        add_listener(&mut fx, "fullscreenchange", change).unwrap();
        assert_eq!(listener_count(&fx, FS_CHANGE_KEY), 1);
        assert_eq!(listener_count(&fx, FS_ERROR_KEY), 1);
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).unwrap();
        assert_eq!(fired(&fx), vec![change], "only change listeners fire");
    }

    /// The holder is the only root for the recorded listeners and for the
    /// fullscreen element's wrapper: a collection with the page's own
    /// references gone must not disturb either.
    #[test]
    fn state_survives_a_forced_collection() {
        let mut fx = setup();
        let cb = callable(&mut fx, probe);
        add_listener(&mut fx, "fullscreenchange", cb).unwrap();
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).expect("request");
        assert_eq!(fired(&fx).len(), 1);

        // `Value` locals are never GC roots, so this collection already
        // exercises the invariant: only the holder (and the wrapper cache
        // that owns the element) may keep the recorded values alive.
        fx.heap.collect();

        // The element is still readable through the document surface, and
        // the recorded listener still fires.
        let el = fullscreen_element(&mut fx);
        assert!(matches!(el, Value::Object(_)), "element survived: {el:?}");
        exit(&mut fx).expect("exit");
        assert_eq!(fired(&fx).len(), 2, "the listener survived too");
        assert_eq!(fullscreen_element(&mut fx), Value::Null);
        // And it is still the same wrapper the getElementById lookup
        // returns, so wrapper identity held across the collection.
        let again = elem_by_id(&mut fx, "a");
        assert_eq!(again, el, "wrapper identity across a collection");
    }

    // -- teardown ------------------------------------------------------------

    #[test]
    fn teardown_fails_closed_and_is_idempotent() {
        let mut fx = setup();
        let el = elem_by_id(&mut fx, "a");
        request(&mut fx, el).expect("request");
        remove_fullscreen_context(fx.ctx);
        // The natives still resolve their realm (the apis registry is
        // untouched) but the module's host is gone: the request throws.
        let err = request(&mut fx, el).expect_err("context gone");
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("context is gone")),
            "{err:?}"
        );
        // A dispatch after teardown is a silent no-op.
        assert_eq!(emit(&mut fx.heap, fx.ctx.0, "fullscreenchange"), 0);
        remove_fullscreen_context(fx.ctx); // idempotent
        remove_fullscreen_context(ContextId(4242)); // unknown id: no panic
    }

    #[test]
    fn bare_heap_install_without_a_document_registers_cleanly() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(FakeInvoker::default()));
        install_fullscreen(&mut heap, global, ContextId(9), invoker).unwrap();
        assert!(holder_of(&heap, global).is_some());
        // No document wrapper: only the holder exists, and dispatch is a
        // no-op rather than a panic.
        assert_eq!(emit(&mut heap, 9, "fullscreenchange"), 0);
        remove_fullscreen_context(ContextId(9));
    }
}
