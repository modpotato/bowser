//! `window.matchMedia` + `MediaQueryList` bindings.
//!
//! `matchMedia(query)` returns a `MediaQueryList` whose `matches`
//! property is a live getter, re-evaluating the CSS media query string
//! against the viewport this module tracks for the context. Query parsing
//! is [`bowser_css::parse_media_query_string`] — the same parser the
//! stylesheet's `@media` preludes go through, so `matchMedia` and CSS
//! media rules can never disagree about what a query means.
//!
//! # Viewport source
//!
//! [`WebApis::viewport`](crate::bindings::WebApis) is a private field
//! with no accessor, so this module keeps its own copy, seeded by
//! [`install_media`] and updated only by [`dispatch_media_change`]. In
//! production the seed is the same value `window.innerWidth` /
//! `innerHeight` report, so the two surfaces agree.
//!
//! # Embedder-driven resize
//!
//! The engine has no independent resize/orientation-change event source:
//! the viewport this module evaluates against changes **only** when the
//! embedder calls [`dispatch_media_change`] (the app's real resize path
//! does, in the same task as its viewport and layout updates). That is
//! also the only path that fires `"change"` events. A page that never
//! gets a dispatch observes a constant viewport; this is the documented
//! embedder-driven divergence.
//!
//! # Listener storage and GC
//!
//! Each list's `"change"` listeners live in a dense array under a hidden
//! property on the list object itself ([`MQL_LISTENERS_KEY`]);
//! `addEventListener`/`addListener` append to it and
//! `removeEventListener`/`removeListener` rebuild it without the entry.
//! `onchange` reads and writes that same array (get = first entry,
//! set = replace all), so the legacy and modern surfaces are one list,
//! as the spec requires.
//!
//! The list objects themselves are held in a holder object hanging off
//! the page global ([`MEDIA_HOLDER_KEY`]), which the engine roots for
//! the page's lifetime. That keeps every registered list — and through
//! the hidden property, every listener function — alive through the
//! ordinary object graph, so the host state needs no `Trace` impl and
//! no pinned raw roots. The host ([`MediaHost`]) holds only handles into
//! that rooted structure plus plain Rust data.
//!
//! # Divergences
//!
//! * **Embedder-driven `"change"`.** Nothing fires unless the embedder
//!   calls [`dispatch_media_change`].
//! * Registered lists stay alive for the context's lifetime (the holder
//!   roots them) instead of becoming collectible when the page drops its
//!   last reference.
//! * The event object is a minimal `{type:"change", target,
//!   currentTarget, matches, media, trusted}` with a no-op
//!   `preventDefault`; there is no `Event` prototype chain behind it
//!   (the same posture as the bindings' other synthesized events).
//! * `addEventListener`'s third `options` argument is accepted and
//!   ignored: media lists have a single `"change"` type and this module
//!   keeps no capture-phase bookkeeping.
//! * A non-callable listener is silently ignored rather than throwing
//!   (WebIDL would coerce it to `null` and ignore it as well, so this
//!   matches observable behaviour).
//! * The hidden fire native resolves its context from the receiver's
//!   hidden `CTX_KEY`, never from a page-supplied argument, and is
//!   installed non-enumerable/non-writable/non-configurable. A page that
//!   stashes and calls it on a foreign receiver gets a `TypeError`; it
//!   cannot forge another realm's viewport or change events. The eval
//!   stub embeds the key as a literal (not via `String.fromCharCode`), so
//!   clobbering that builtin cannot silence resize dispatch.
//! * Listener type arguments must already be the string `"change"`;
//!   ToString coercion of an object with `toString` is not performed.
//!   Missing callback arguments are silent no-ops rather than WebIDL
//!   arity `TypeError`s. `onchange`'s getter returns the first registered
//!   change listener even when it was registered through
//!   `addEventListener` (Chrome reports `null` in that case).

// wiring: add "mod bindings_media;" to lib.rs; call
//   bindings_media::install_media(heap, global, ctx, invoker, viewport)
// in install_web_apis_inner, next to the other `install_*` calls (no
// `event_loop` needed — media lists never arm timers);
//   bindings_media::remove_media_context(ctx) in remove_context;
//   bindings_media::dispatch_media_change(heap, ctx, w, h) from the
// embedder's resize path.
// No `BindingRunner` hook: this module registers no event-loop tasks.

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_css::{MediaQuery, parse_media_query_string};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Hidden global property holding the object that roots every
/// `MediaQueryList` this context created. A dense array under this key
/// is what keeps a list (and its listeners) alive after page script
/// drops its own reference.
pub(crate) const MEDIA_HOLDER_KEY: &str = "\u{0}bowser:media-lists";

/// Hidden global native used by the embedder's resize path. Calling it
/// through `Vm::eval` runs the listener dispatch with the engine's
/// `ACTIVE` interpreter set, so bytecode listeners can re-enter the VM
/// (the same reason the page event loop pumps through `FIRE_TASK_KEY`).
pub(crate) const FIRE_MEDIA_KEY: &str = "\u{0}bowser:fireMedia";

/// Hidden property on a `MediaQueryList` naming the [`ContextId`] whose
/// viewport its `matches` getter reads.
pub(crate) const MQL_CTX_KEY: &str = "\u{0}bowser:mql-ctx";

/// Hidden property on a `MediaQueryList` holding the query string
/// verbatim, as passed to `matchMedia`.
pub(crate) const MQL_QUERY_KEY: &str = "\u{0}bowser:mql-query";

/// Hidden property on a `MediaQueryList` holding the `matches` value as
/// of the last evaluation. [`dispatch_media_change`] compares against
/// this to fire only on a transition.
pub(crate) const MQL_MATCHES_KEY: &str = "\u{0}bowser:mql-matches";

/// Hidden property on a `MediaQueryList` holding its `"change"` listener
/// functions as a dense array. Shared by `addEventListener`,
/// `addListener`, and the `onchange` accessor.
pub(crate) const MQL_LISTENERS_KEY: &str = "\u{0}bowser:mql-listeners";

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// One registered `MediaQueryList`.
///
/// The list object is reachable from the page global's holder array for
/// as long as the context lives, which is what keeps this handle valid
/// across collections — the same arrangement
/// [`bindings_idle`](crate::bindings_idle)'s task entries rely on. The
/// host therefore never has to run its own tracing: an object it can
/// name here is an object the holder roots.
#[derive(Debug, Clone)]
struct MediaListEntry {
    /// The list object.
    list: Gc<Object>,
    /// The query string, kept Rust-side so a dispatch does not have to
    /// read (and stringify) the hidden property.
    query: String,
    /// Parsed once at construction; resize dispatches test this instead
    /// of re-parsing every registered query on every viewport change.
    parsed: MediaQuery,
}

/// Per-page media-query state, keyed by [`ContextId`].
struct MediaHost {
    /// Invokes the listener functions when a dispatch fires them.
    invoker: std::rc::Rc<RefCell<dyn JsInvoker>>,
    /// The viewport `matches` is evaluated against. Seeded at install
    /// and changed only by [`dispatch_media_change`] (see the module
    /// docs' "Embedder-driven resize" section).
    viewport_w: f32,
    viewport_h: f32,
    /// Every list created through this context, in creation order.
    lists: Vec<MediaListEntry>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, MediaHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// Install `window.matchMedia` on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// is the [`ContextId`] the installation registers under, `invoker`
/// invokes listener functions when [`dispatch_media_change`] fires them,
/// and `viewport` is the initial `(width, height)` in CSS pixels that
/// `matches` is evaluated against — pass the same value
/// `window.innerWidth`/`innerHeight` report.
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// and forgets the previous install's lists: install once per freshly
/// minted [`ContextId`].
// Production install of this global is wired by the orchestrator (see
// the wiring note at the top of this file).
#[allow(dead_code)]
pub fn install_media(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    invoker: std::rc::Rc<RefCell<dyn JsInvoker>>,
    viewport: (f32, f32),
) -> Result<(), ApiError> {
    // Holder for the registered lists, reachable from the global so the
    // collector keeps them (and their listeners) alive. See the module
    // docs' "Listener storage and GC" section.
    let holder = heap.new_dense_array()?;
    locked_data(heap, global, MEDIA_HOLDER_KEY, Value::Object(holder))?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            MediaHost {
                invoker,
                viewport_w: viewport.0,
                viewport_h: viewport.1,
                lists: Vec::new(),
            },
        );
    });

    def_native(heap, global, "matchMedia", n_match_media)?;
    locked_native(heap, global, FIRE_MEDIA_KEY, n_fire_media_change)?;
    Ok(())
}

/// Coerce one trusted `u32` argument passed by the hidden fire native.
fn u32_arg(args: &[Value], idx: usize) -> Result<u32, NativeError> {
    let value = args.get(idx).copied().unwrap_or(Value::Undefined);
    let n = crate::builtin_object_array::to_number(value)?;
    if !n.is_finite() || n < 0.0 || n > u32::MAX as f64 || n.fract() != 0.0 {
        return Err(NativeError::TypeError(
            "media change: invalid u32 argument".into(),
        ));
    }
    Ok(n as u32)
}

/// Hidden native behind `Vm::dispatch_media_change`. The width and
/// height arrive as raw IEEE-754 bit patterns (`u32`) so non-finite
/// values survive the JS-number hop unchanged. The context is bound to
/// the receiver's realm, as in `n_fire_task`: a page that stashes the
/// native cannot drive another context's viewport or forge its events.
fn n_fire_media_change(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let w = f32::from_bits(u32_arg(args, 0)?);
    let h = f32::from_bits(u32_arg(args, 1)?);
    Ok(Value::Int(
        dispatch_media_change(heap, ContextId(ctx), w, h) as i32,
    ))
}

/// Tear down a context's media-query state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes.
///
/// The `MediaQueryList` objects themselves die with the page's global;
/// this drops the bookkeeping that would otherwise dispatch to them.
/// Safe to call for an unknown id, and idempotent.
// Reached from `bindings::remove_context` once wired.
#[allow(dead_code)]
pub fn remove_media_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

/// Set the viewport `matches` is evaluated against **without** firing
/// any `"change"` event.
///
/// For an embedder that wants `matches` to track the live window size
/// while firing change events on its own schedule (e.g. once per resize
/// frame). Most embedders want [`dispatch_media_change`] instead, which
/// sets the viewport and fires in one step. A no-op for an unknown
/// context.
// Wiring: optional; the resize path uses `dispatch_media_change`.
#[allow(dead_code)]
pub fn set_media_viewport(ctx: ContextId, w: f32, h: f32) {
    HOSTS.with(|hosts| {
        if let Some(host) = hosts.borrow_mut().get_mut(&ctx.0) {
            host.viewport_w = w;
            host.viewport_h = h;
        }
    });
}

/// The viewport `matches` is currently evaluated against, or `None` for
/// an unknown context. Lets the embedder assert that `matchMedia` and
/// `window.innerWidth` agree.
// Wiring: optional diagnostic; also used by the tests.
#[allow(dead_code)]
pub fn media_viewport(ctx: ContextId) -> Option<(f32, f32)> {
    HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| (h.viewport_w, h.viewport_h))
    })
}

/// Update the viewport to `(new_w, new_h)` and dispatch a `"change"`
/// event to every `MediaQueryList` whose `matches` value transitions.
///
/// Returns the number of listener invocations performed (`0` when
/// nothing transitioned, or when no list is registered for `ctx`).
///
/// The viewport is stored **before** any listener runs, so a listener
/// that reads `matches` inside its own callback sees the new value —
/// the ordering the spec requires. Lists are visited in creation order,
/// and each list's listeners in registration order. A listener that
/// throws is reported-and-continued, the same discipline the timer and
/// event dispatch paths follow: one bad callback must not stop the
/// others from seeing the transition.
// Wiring: the embedder calls this from its resize path.
#[allow(dead_code)]
pub fn dispatch_media_change(heap: &mut Heap, ctx: ContextId, new_w: f32, new_h: f32) -> usize {
    // Snapshot everything the dispatch needs under one host borrow, then
    // release it: listeners run page code, which may call `matchMedia`
    // (re-entering this module's host table) or read `matches` (which
    // borrows it too).
    let Some((invoker, viewport_w, viewport_h, lists)) = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx.0)?;
        host.viewport_w = new_w;
        host.viewport_h = new_h;
        Some((host.invoker.clone(), new_w, new_h, host.lists.clone()))
    }) else {
        return 0;
    };

    let mut fired = 0usize;
    for entry in &lists {
        let list = entry.list;
        let matches = entry.parsed.matches(viewport_w, viewport_h);
        // Transition check against the value stored on the list. A list
        // that never matched and still does not is silent, which is what
        // keeps a dispatch after an unrelated resize from waking every
        // listener on the page.
        let last = read_bool(heap, list, MQL_MATCHES_KEY).unwrap_or(!matches);
        if last == matches {
            continue;
        }
        let _ = locked_data(heap, list, MQL_MATCHES_KEY, Value::Bool(matches));
        let Ok(event) = make_change_event(heap, list, &entry.query, matches) else {
            // Allocation failure: the transition is recorded, the event
            // is dropped. Never report a half-built event.
            continue;
        };
        let event = Value::Object(event);
        // Hold the event as a temporary root across every invoke: a
        // listener can allocate through the invoker, and the house
        // `run_event_dispatch` pattern does the same for its event.
        let event_root = heap.protect(event);
        // Copy the listener handles out before invoking: a listener may
        // add or remove listeners, which rewrites the hidden array.
        let listeners = listener_snapshot(heap, list);
        // DOM dispatch: `this` is the target (the list object) and the
        // event arrives as the first argument. A `MediaQueryListEvent`
        // handler is written `function (e) { e.matches }`, so the
        // argument is the observable contract.
        for func in listeners {
            let _ = invoker
                .borrow()
                .call(heap, func, Value::Object(list), &[event]);
            fired += 1;
        }
        heap.release_temp(event_root);
    }
    fired
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Hidden data slots are locked: a page that can `delete` the holder or
/// rewrite a list's tracked query would let a dispatch reach a dead
/// `Gc` handle or compare against the wrong condition. The engine's
/// internal `define_property_str` still overwrites them on reinstall,
/// matching the CTX_KEY precedent in `bindings.rs`.
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    locked_data(heap, obj, name, val)
}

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

/// Locked native for the embedder's hidden dispatch trampoline: page
/// script cannot replace or delete it, so a resize always reaches the
/// real native. (The native is gated by the private key, not by an
/// armed flag; direct calls from page code are harmless — they only
/// recompute this context's media state.)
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

/// Run `f` against the calling context's [`MediaHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut MediaHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("media query context is gone"))
    })
}

/// Read a hidden `bool` property, or `None` when it is absent or not a
/// boolean (a page-forged receiver, or a deleted hidden slot).
fn read_bool(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<bool> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Bool(b)) => Some(b),
        _ => None,
    }
}

/// The [`ContextId`] behind the receiver's hidden id property.
fn ctx_of(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("matchMedia called with invalid receiver"));
    };
    match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => Ok(id as u32),
        _ => Err(err_type("matchMedia called with invalid receiver")),
    }
}

/// The media holder array hanging off the receiver (the page global).
fn holder_of(heap: &Heap, global: Value) -> Option<Gc<Object>> {
    let Value::Object(global) = global else {
        return None;
    };
    match heap
        .get_property(global, Wtf8::from_str(MEDIA_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// The list's hidden listener array, if the receiver still carries one.
fn listeners_of(heap: &Heap, obj: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(obj, Wtf8::from_str(MQL_LISTENERS_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// Copy the list's listener functions out of the hidden dense array.
///
/// Copied before invoking so a listener that registers or removes
/// listeners mid-dispatch cannot shift the iteration (the DOM's
/// "snapshot the listener list, then invoke" rule).
fn listener_snapshot(heap: &Heap, list: Gc<Object>) -> Vec<Value> {
    let Some(arr) = listeners_of(heap, list) else {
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

/// The context id and list object behind a `MediaQueryList` receiver.
fn list_parts(heap: &Heap, this: Value) -> Result<(u32, Gc<Object>), NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("MediaQueryList method called on invalid receiver"));
    };
    match heap
        .get_property(obj, Wtf8::from_str(MQL_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => Ok((id as u32, obj)),
        _ => Err(err_type("MediaQueryList method called on invalid receiver")),
    }
}

/// Build the `"change"` event handed to a listener.
///
/// Minimal by design (see the module docs' divergences): `type`,
/// `target`, `currentTarget`, `matches`, `media`, `trusted`, and a no-op
/// `preventDefault`. `matches` and `media` are what real page code
/// actually reads off a `MediaQueryListEvent`.
fn make_change_event(
    heap: &mut Heap,
    target: Gc<Object>,
    query: &str,
    matches: bool,
) -> Result<Gc<Object>, AllocError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // Unreachable until it is handed to the invoker, so root it across
    // the two `alloc_str` calls and `def_native` (same hazard as
    // `n_match_media`).
    with_temp_root(heap, Value::Object(event), |heap| {
        let type_str = heap.alloc_str("change")?;
        def(heap, event, "type", Value::Str(type_str))?;
        let media_str = heap.alloc_str(query)?;
        def(heap, event, "media", Value::Str(media_str))?;
        def(heap, event, "matches", Value::Bool(matches))?;
        def(heap, event, "target", Value::Object(target))?;
        def(heap, event, "currentTarget", Value::Object(target))?;
        def(heap, event, "trusted", Value::Bool(true))?;
        def_native(heap, event, "preventDefault", n_noop)?;
        Ok::<(), AllocError>(())
    })?;
    Ok(event)
}

// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------

/// `window.matchMedia(query)`: build a `MediaQueryList`.
fn n_match_media(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    // WebIDL: `query` is a required `DOMString`. A missing argument is a
    // `TypeError`; any other value coerces to a string.
    let Some(raw) = args.first().copied() else {
        return Err(err_type(
            "matchMedia: 1 argument required, but only 0 present",
        ));
    };
    let query = match raw {
        Value::Str(s) => s.as_wtf8().to_string(),
        other => arg_to_string(heap, other)?,
    };

    // The viewport this list starts out matching against. Read before
    // any allocation so the host borrow never spans one.
    let (w, h) = host(ctx, |host| (host.viewport_w, host.viewport_h))?;
    let parsed = parse_media_query_string(&query);
    let initial_matches = parsed.matches(w, h);
    // The holder that roots every list for this context, reached through
    // the receiver (the global). `None` means the page deleted the
    // hidden slot; the list is still built below, it just is not
    // registered for dispatch (an unrooted handle must never reach the
    // host).
    let holder = holder_of(heap, this);

    let list = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // The list is unreachable from any root until it is pushed onto the
    // global's holder below, so hold it as a temporary root across the
    // build: every `alloc_str`, `new_dense_array`, and `def_native` in
    // here can collect (see `with_temp_root`).
    with_temp_root(heap, Value::Object(list), |heap| {
        def(heap, list, MQL_CTX_KEY, Value::Int(ctx as i32))?;
        let query_str = heap.alloc_str(&query)?;
        def(heap, list, MQL_QUERY_KEY, Value::Str(query_str))?;
        // `media` is a plain data property per WebIDL, and it is the
        // string the page passed in — never a normalized
        // re-serialization.
        let media_str = heap.alloc_str(&query)?;
        def(heap, list, "media", Value::Str(media_str))?;
        def(heap, list, MQL_MATCHES_KEY, Value::Bool(initial_matches))?;
        def_accessor(heap, list, "matches", n_matches_get, n_readonly_set)?;
        def_accessor(heap, list, "onchange", n_onchange_get, n_onchange_set)?;
        def_native(heap, list, "addEventListener", n_add_listener)?;
        def_native(heap, list, "removeEventListener", n_remove_listener)?;
        def_native(heap, list, "addListener", n_add_listener)?;
        def_native(heap, list, "removeListener", n_remove_listener)?;
        let listeners = heap.new_dense_array()?;
        def(heap, list, MQL_LISTENERS_KEY, Value::Object(listeners))?;
        Ok::<(), AllocError>(())
    })?;

    // Root the list from the global's holder, then register the handle.
    // The push must come first: `MediaListEntry` names the object, and
    // only the holder makes that name survive a collection.
    if let Some(holder) = holder {
        heap.dense_push(holder, Value::Object(list))
            .map_err(|_| NativeError::OutOfMemory)?;
        host(ctx, |host| {
            host.lists.push(MediaListEntry {
                list,
                query,
                parsed,
            });
        })?;
    }
    Ok(Value::Object(list))
}

/// `matches` getter: evaluate the query against the context's current
/// viewport. Live, per the module docs.
fn n_matches_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obj) = list_parts(heap, this)?;
    let query = match heap
        .get_property(obj, Wtf8::from_str(MQL_QUERY_KEY))
        .map(|p| p.value)
    {
        Some(Value::Str(s)) => s.as_wtf8().to_string(),
        _ => return Err(err_type("matches: invalid receiver")),
    };
    let (w, h) = host(ctx, |host| (host.viewport_w, host.viewport_h))
        .map_err(|_| err_type("media query context is gone"))?;
    Ok(Value::Bool(parse_media_query_string(&query).matches(w, h)))
}

/// `matches` is read-only per WebIDL: a write is a silent no-op.
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `onchange` getter: the first registered `"change"` listener, or
/// `null` (WebIDL event-handler attribute semantics).
fn n_onchange_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Ok(Value::Null);
    };
    Ok(listener_snapshot(heap, obj)
        .first()
        .copied()
        .unwrap_or(Value::Null))
}

/// `onchange` setter: replace every `"change"` listener with `value`
/// when it is callable, or clear them when it is not.
fn n_onchange_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("onchange: invalid receiver"));
    };
    let value = args.first().copied().unwrap_or(Value::Null);
    let fresh = heap.new_dense_array()?;
    if is_callable(value) {
        heap.dense_push(fresh, value)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    def(heap, obj, MQL_LISTENERS_KEY, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

/// Resolve the callback argument for both registration spellings.
///
/// `addListener(cb)` passes the callback first; `addEventListener(type,
/// cb, options)` passes the event type first. Only `"change"` is a
/// registered event type on a `MediaQueryList`, so a two-argument call
/// with any other type is ignored, as in the browser.
fn listener_arg(args: &[Value]) -> Value {
    if args.len() >= 2 {
        let is_change = match args[0] {
            Value::Str(ref s) => s.as_wtf8().is_ascii() && s.as_wtf8().as_ascii_str() == "change",
            _ => false,
        };
        if !is_change {
            return Value::Undefined;
        }
        return args[1];
    }
    args.first().copied().unwrap_or(Value::Undefined)
}

/// `addEventListener("change", cb)` / `addListener(cb)`: append `cb` to
/// the hidden listener array unless it is already there.
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("addEventListener called on invalid receiver"));
    };
    let cb = listener_arg(args);
    // A non-callable listener is a no-op, not an error (see divergences).
    if !is_callable(cb) {
        return Ok(Value::Undefined);
    }
    let Some(arr) = listeners_of(heap, obj) else {
        return Ok(Value::Undefined);
    };
    // Registering the same function twice is one registration (DOM
    // `addEventListener` semantics; `addListener` inherits it).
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

/// `removeEventListener("change", cb)` / `removeListener(cb)`: drop the
/// matching registration.
///
/// The dense array is rebuilt rather than compacted in place so a
/// listener handle is never left in a hole (a hole would read as
/// `undefined` and then be skipped by dispatch, silently dropping a
/// registration).
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("removeEventListener called on invalid receiver"));
    };
    let cb = listener_arg(args);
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
    let fresh = heap.new_dense_array()?;
    for v in kept {
        heap.dense_push(fresh, v)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    def(heap, obj, MQL_LISTENERS_KEY, Value::Object(fresh))?;
    Ok(Value::Undefined)
}

fn n_noop(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::value::NativeFn;
    use std::cell::Cell;
    use std::rc::Rc;

    fn probe_a(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn probe_b(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// A stand-in for a listener; the invoker's hook reads `matches`
    /// on its receiver (used to check the ordering of a dispatch).
    fn probe_reader(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// Runs inside `call`, so a test can act from within a listener.
    /// The fake records every invocation before running the hook; hooks
    /// can read `matches` on the receiver or mutate the listener list
    /// exactly as a dispatched listener would.
    type OnCall = Option<Box<dyn FnMut(&mut Heap, Value)>>;

    /// Records `(function, this, args)` for every invocation, and runs
    /// `on_call` inside `call` so a test can act from within a listener.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        on_call: RefCell<OnCall>,
        fail: Cell<bool>,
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
            if let Some(f) = self.on_call.borrow_mut().as_mut() {
                f(heap, this);
            }
            if self.fail.get() {
                return Err(InvokeError("listener threw".into()));
            }
            Ok(Value::Undefined)
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    const VIEWPORT: (f32, f32) = (800.0, 600.0);

    fn setup() -> Fx {
        setup_with_viewport(VIEWPORT)
    }

    fn setup_with_viewport(viewport: (f32, f32)) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(7);
        // Mirror `install_web_apis`: the hidden context id on the global.
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        install_media(&mut heap, global, ctx, invoker_obj, viewport).unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
        }
    }

    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    /// `matchMedia(query)` through the native, returning the list object.
    fn match_media(fx: &mut Fx, query: &str) -> Value {
        let s = fx.heap.alloc_str(query).unwrap();
        let v = n_match_media(&mut fx.heap, Value::Object(fx.global), &[Value::Str(s)]).unwrap();
        assert!(
            matches!(v, Value::Object(_)),
            "matchMedia did not return an object"
        );
        v
    }

    fn obj_of(v: Value) -> Gc<Object> {
        match v {
            Value::Object(o) => o,
            other => panic!("expected an object, got {other:?}"),
        }
    }

    fn media_of(fx: &Fx, list: Value) -> String {
        match fx
            .heap
            .get_property(obj_of(list), Wtf8::from_str("media"))
            .expect("list has media")
            .value
        {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("media is {other:?}"),
        }
    }

    /// Read `matches` through the real accessor getter.
    fn matches_of(fx: &mut Fx, list: Value) -> bool {
        match n_matches_get(&mut fx.heap, list, &[]).unwrap() {
            Value::Bool(b) => b,
            other => panic!("matches is {other:?}"),
        }
    }

    fn add_listener(fx: &mut Fx, list: Value, cb: Value) {
        n_add_listener(&mut fx.heap, list, &[cb]).unwrap();
    }

    fn remove_listener(fx: &mut Fx, list: Value, cb: Value) {
        n_remove_listener(&mut fx.heap, list, &[cb]).unwrap();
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

    fn listener_count(fx: &Fx, list: Value) -> usize {
        let obj = obj_of(list);
        let arr = listeners_of(&fx.heap, obj).expect("list has a listener array");
        fx.heap.dense_len(arr) as usize
    }

    #[test]
    fn install_defines_match_media() {
        let fx = setup();
        let v = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("matchMedia"))
            .expect("global has matchMedia")
            .value;
        assert!(
            matches!(v, Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))),
            "matchMedia is not a native function"
        );
    }

    #[test]
    fn install_seeds_viewport() {
        let fx = setup_with_viewport((1024.0, 768.0));
        assert_eq!(media_viewport(fx.ctx), Some((1024.0, 768.0)));
        assert_eq!(media_viewport(ContextId(999)), None);
    }

    #[test]
    fn media_string_is_verbatim() {
        let mut fx = setup();
        // Deliberately odd spacing and case: `media` must echo the input,
        // not a normalized re-serialization.
        for q in [
            "(min-width: 100px)",
            "  SCREEN  and  ( max-width : 42px )  ",
            "not all",
            "",
        ] {
            let list = match_media(&mut fx, q);
            assert_eq!(media_of(&fx, list), q, "media did not echo {q:?}");
        }
    }

    #[test]
    fn matches_true_for_min_width_within_viewport() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 100px)");
        assert!(matches_of(&mut fx, list));
    }

    #[test]
    fn matches_false_for_min_width_beyond_viewport() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 2000px)");
        assert!(!matches_of(&mut fx, list));
    }

    #[test]
    fn matches_height_conditions() {
        let mut fx = setup();
        let at_least = match_media(&mut fx, "(min-height: 600px)");
        assert!(matches_of(&mut fx, at_least));
        let too_tall = match_media(&mut fx, "(min-height: 601px)");
        assert!(!matches_of(&mut fx, too_tall));
        let at_most = match_media(&mut fx, "(max-height: 600px)");
        assert!(matches_of(&mut fx, at_most));
        let too_short = match_media(&mut fx, "(max-height: 599px)");
        assert!(!matches_of(&mut fx, too_short));
    }

    #[test]
    fn junk_query_never_matches() {
        let mut fx = setup();
        // The CSS parser is total: unparseable queries become
        // "unsupported" and never match (same posture as a stylesheet).
        for q in ["!!!", "(bogus-feature: 1px)", "and and and", "not", "("] {
            let list = match_media(&mut fx, q);
            assert!(!matches_of(&mut fx, list), "{q:?} matched");
        }
    }

    #[test]
    fn comma_list_matches_any_part() {
        let mut fx = setup();
        // 800px wide: the second part matches even though the first does not.
        let list = match_media(&mut fx, "(min-width: 2000px), (min-width: 100px)");
        assert!(matches_of(&mut fx, list));
    }

    #[test]
    fn match_media_requires_an_argument() {
        let mut fx = setup();
        let err = n_match_media(&mut fx.heap, Value::Object(fx.global), &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn match_media_rejects_foreign_receiver() {
        let mut fx = setup();
        let err = n_match_media(&mut fx.heap, Value::Int(1), &[Value::Int(1)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn match_media_coerces_non_string_query() {
        let mut fx = setup();
        // WebIDL `DOMString`: a non-string argument is stringified, so
        // `matchMedia(123)` searches for the query "123" (unsupported,
        // hence never matching) rather than throwing.
        let v = n_match_media(&mut fx.heap, Value::Object(fx.global), &[Value::Int(123)]).unwrap();
        assert_eq!(media_of(&fx, v), "123");
        assert!(!matches_of(&mut fx, v));
    }

    #[test]
    fn add_listener_stores_and_dispatch_fires_with_list_as_this() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        assert_eq!(listener_count(&fx, list), 1);

        // 800 -> 2000 crosses the query from false to true.
        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 1);
        assert_eq!(fired_funcs(&fx), vec![a]);

        // DOM dispatch semantics: `this` is the list object itself and
        // the event object arrives as the single argument.
        let calls = fx.invoker.borrow();
        let (_, this, args) = calls.calls.borrow()[0].clone();
        assert_eq!(this, list, "`this` is the MediaQueryList");
        assert_eq!(args.len(), 1, "the change event is the one argument");
        assert!(matches!(args[0], Value::Object(_)));
    }

    #[test]
    fn event_carries_type_matches_and_media() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);

        let calls = fx.invoker.borrow();
        let (_, _, args) = calls.calls.borrow()[0].clone();
        let evt = obj_of(args[0]);
        let field = |name: &str| {
            fx.heap
                .get_property(evt, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("event has {name}"))
                .value
        };
        assert!(matches!(field("type"), Value::Str(s) if s.as_wtf8() == "change"));
        assert!(matches!(field("matches"), Value::Bool(true)));
        assert!(matches!(field("media"), Value::Str(s) if s.as_wtf8() == "(min-width: 2000px)"));
        assert!(matches!(field("trusted"), Value::Bool(true)));
    }

    #[test]
    fn remove_listener_stops_dispatch() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        remove_listener(&mut fx, list, a);
        assert_eq!(listener_count(&fx, list), 0);

        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 0);
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn removing_an_unregistered_listener_is_a_noop() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        // `b` was never registered: the list is untouched.
        remove_listener(&mut fx, list, b);
        assert_eq!(listener_count(&fx, list), 1);
    }

    #[test]
    fn duplicate_registration_is_one_listener() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        add_listener(&mut fx, list, a);
        assert_eq!(listener_count(&fx, list), 1);

        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 1);
        assert_eq!(fired_funcs(&fx), vec![a]);
    }

    #[test]
    fn non_callable_listener_is_ignored() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, Value::Int(7));
        add_listener(&mut fx, list, Value::Null);
        add_listener(&mut fx, list, Value::Undefined);
        assert_eq!(listener_count(&fx, list), 0);
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0),
            0
        );
    }

    #[test]
    fn no_transition_no_fire() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        // True at 800px and still true at 900px: no transition.
        let list = match_media(&mut fx, "(min-width: 100px)");
        add_listener(&mut fx, list, a);
        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 900.0, 600.0);
        assert_eq!(n, 0);
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn dispatch_fires_once_per_transition() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 1000px)");
        add_listener(&mut fx, list, a);
        // 800 (false) -> 1200 (true): fires.
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 1200.0, 600.0),
            1
        );
        // Still true: silent.
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 1300.0, 600.0),
            0
        );
        // Back below: fires again.
        assert_eq!(dispatch_media_change(&mut fx.heap, fx.ctx, 900.0, 600.0), 1);
        assert_eq!(fired_funcs(&fx), vec![a, a]);
    }

    #[test]
    fn dispatch_respects_the_new_viewport() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        // False at 800px...
        let list = match_media(&mut fx, "(min-width: 1000px)");
        assert!(!matches_of(&mut fx, list));
        add_listener(&mut fx, list, a);

        // ...and the dispatch both fires and updates `matches`.
        dispatch_media_change(&mut fx.heap, fx.ctx, 1100.0, 600.0);
        assert_eq!(fired_funcs(&fx), vec![a]);
        assert!(
            matches_of(&mut fx, list),
            "matches did not follow the dispatch"
        );
        assert_eq!(media_viewport(fx.ctx), Some((1100.0, 600.0)));
    }

    #[test]
    fn listener_reading_matches_inside_the_callback_sees_the_new_value() {
        // The viewport is stored before any listener runs, so a callback
        // that reads `matches` observes the post-resize value (the
        // ordering the spec requires). `probe_reader` calls the real
        // getter from inside the invocation and records the answer.
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 1000px)");
        let reader = callable(&mut fx, probe_reader);
        add_listener(&mut fx, list, reader);
        assert!(!matches_of(&mut fx, list), "starts out false at 800px");

        // The invoker records the getter's answer at call time.
        let seen = Rc::new(RefCell::new(None));
        let seen_in_invoker = seen.clone();
        fx.invoker.borrow_mut().on_call.replace(Some(Box::new(
            move |heap: &mut Heap, this: Value| {
                if let Ok(Value::Bool(b)) = n_matches_get(heap, this, &[]) {
                    *seen_in_invoker.borrow_mut() = Some(b);
                }
            },
        )));

        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 1100.0, 600.0),
            1
        );
        assert_eq!(
            *seen.borrow(),
            Some(true),
            "callback saw the pre-resize value"
        );
    }

    #[test]
    fn onchange_set_replaces_and_fires() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        // Seed a different listener first: `onchange` assignment replaces
        // the whole listener list, per the event-handler attribute spec.
        let seeded = callable(&mut fx, probe_b);
        add_listener(&mut fx, list, seeded);
        n_onchange_set(&mut fx.heap, list, &[a]).unwrap();
        assert_eq!(listener_count(&fx, list), 1);
        assert_eq!(n_onchange_get(&mut fx.heap, list, &[]).unwrap(), a);

        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0),
            1
        );
        assert_eq!(fired_funcs(&fx), vec![a]);
    }

    #[test]
    fn onchange_null_clears() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        n_onchange_set(&mut fx.heap, list, &[a]).unwrap();
        assert_eq!(listener_count(&fx, list), 1);
        n_onchange_set(&mut fx.heap, list, &[Value::Null]).unwrap();
        assert_eq!(listener_count(&fx, list), 0);
        assert_eq!(
            n_onchange_get(&mut fx.heap, list, &[]).unwrap(),
            Value::Null
        );
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0),
            0
        );
    }

    #[test]
    fn onchange_get_is_null_when_unset() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 100px)");
        assert_eq!(
            n_onchange_get(&mut fx.heap, list, &[]).unwrap(),
            Value::Null
        );
    }

    #[test]
    fn add_event_listener_is_the_same_surface_as_add_listener() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        // Register through the modern spelling, observe through the
        // legacy one: one backing list.
        let ty = Value::Str(fx.heap.alloc_str("change").unwrap());
        n_add_listener(&mut fx.heap, list, &[ty, a]).unwrap();
        assert_eq!(n_onchange_get(&mut fx.heap, list, &[]).unwrap(), a);
        n_remove_listener(&mut fx.heap, list, &[ty, a]).unwrap();
        assert_eq!(listener_count(&fx, list), 0);
    }

    #[test]
    fn two_lists_with_the_same_query_both_fire() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let l1 = match_media(&mut fx, "(min-width: 2000px)");
        let l2 = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, l1, a);
        add_listener(&mut fx, l2, b);

        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 2);
        assert_eq!(fired_funcs(&fx), vec![a, b]);
    }

    #[test]
    fn multiple_listeners_on_one_list_all_fire_in_order() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        add_listener(&mut fx, list, b);

        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 2);
        assert_eq!(fired_funcs(&fx), vec![a, b]);
    }

    #[test]
    fn only_transitioning_lists_fire() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        // `cross` flips at 1000px; `steady` is true throughout.
        let cross = match_media(&mut fx, "(min-width: 1000px)");
        let steady = match_media(&mut fx, "(min-width: 100px)");
        add_listener(&mut fx, cross, a);
        add_listener(&mut fx, steady, b);

        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 1200.0, 600.0),
            1
        );
        assert_eq!(fired_funcs(&fx), vec![a]);
    }

    #[test]
    fn remove_media_context_clears_registry() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);

        remove_media_context(fx.ctx);
        assert_eq!(media_viewport(fx.ctx), None);
        // Nothing fires and nothing panics afterwards.
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0),
            0
        );
        assert!(fired_funcs(&fx).is_empty());
        // Idempotent.
        remove_media_context(fx.ctx);
        // Registration now fails closed.
        let err =
            n_match_media(&mut fx.heap, Value::Object(fx.global), &[Value::Int(1)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn dispatch_for_unknown_context_is_a_noop() {
        let mut fx = setup();
        assert_eq!(
            dispatch_media_change(&mut fx.heap, ContextId(999), 1.0, 1.0),
            0
        );
        assert!(fired_funcs(&fx).is_empty());
    }

    #[test]
    fn matches_getter_rejects_foreign_receivers() {
        let mut fx = setup();
        assert!(n_matches_get(&mut fx.heap, Value::Int(1), &[]).is_err());
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        assert!(n_matches_get(&mut fx.heap, Value::Object(plain), &[]).is_err());
    }

    #[test]
    fn matches_write_is_a_silent_noop() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 100px)");
        assert_eq!(
            n_readonly_set(&mut fx.heap, list, &[Value::Bool(false)]).unwrap(),
            Value::Undefined
        );
        // Still the live value, not the write.
        assert!(matches_of(&mut fx, list));
    }

    #[test]
    fn lists_are_rooted_from_the_global_holder() {
        let mut fx = setup();
        let list = match_media(&mut fx, "(min-width: 100px)");
        let holder = match fx
            .heap
            .get_property(fx.global, Wtf8::from_str(MEDIA_HOLDER_KEY))
            .expect("global has the media holder")
            .value
        {
            Value::Object(o) => o,
            other => panic!("holder is {other:?}"),
        };
        let len = fx.heap.dense_len(holder);
        assert_eq!(len, 1);
        assert_eq!(fx.heap.dense_get(holder, 0), Some(list));
    }

    #[test]
    fn each_list_has_its_own_matches_state() {
        let mut fx = setup();
        let narrow = match_media(&mut fx, "(min-width: 2000px)");
        let wide = match_media(&mut fx, "(min-width: 100px)");
        // Same viewport, different queries, independent answers.
        assert!(!matches_of(&mut fx, narrow));
        assert!(matches_of(&mut fx, wide));
        assert_eq!(
            read_bool(&fx.heap, obj_of(narrow), MQL_MATCHES_KEY),
            Some(false)
        );
        assert_eq!(
            read_bool(&fx.heap, obj_of(wide), MQL_MATCHES_KEY),
            Some(true)
        );
    }

    #[test]
    fn set_media_viewport_moves_matches_without_firing() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let list = match_media(&mut fx, "(min-width: 1000px)");
        add_listener(&mut fx, list, a);

        set_media_viewport(fx.ctx, 1100.0, 600.0);
        // The getter is live: it already reports the new viewport.
        assert!(matches_of(&mut fx, list));
        // But no event fired (the embedder owns the dispatch schedule).
        assert!(fired_funcs(&fx).is_empty());
        // The transition is still pending, so a later dispatch fires.
        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 1100.0, 600.0),
            1
        );
    }

    #[test]
    fn listener_removed_inside_dispatch_does_not_break_iteration() {
        // The dispatch snapshots the listener array before invoking: a
        // callback that removes the NEXT listener cannot shift the loop.
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        add_listener(&mut fx, list, b);

        let removed = Rc::new(Cell::new(false));
        let removed_in_invoker = removed.clone();
        fx.invoker.borrow_mut().on_call.replace(Some(Box::new(
            move |heap: &mut Heap, this: Value| {
                if !removed_in_invoker.get() {
                    n_remove_listener(heap, this, &[b]).unwrap();
                    removed_in_invoker.set(true);
                }
            },
        )));

        let n = dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0);
        assert_eq!(n, 2, "both functions ran from the pre-dispatch snapshot");
        assert_eq!(fired_funcs(&fx), vec![a, b]);
        assert_eq!(listener_count(&fx, list), 1, "the live list lost b only");
    }

    #[test]
    fn throwing_listener_does_not_prevent_later_listeners() {
        let mut fx = setup();
        let a = callable(&mut fx, probe_a);
        let b = callable(&mut fx, probe_b);
        let list = match_media(&mut fx, "(min-width: 2000px)");
        add_listener(&mut fx, list, a);
        add_listener(&mut fx, list, b);
        fx.invoker.borrow_mut().fail.set(true);

        assert_eq!(
            dispatch_media_change(&mut fx.heap, fx.ctx, 2000.0, 600.0),
            2
        );
        assert_eq!(fired_funcs(&fx), vec![a, b]);
    }

    #[test]
    fn hidden_slots_are_locked_against_page_writes() {
        let mut fx = setup();
        let holder = fx
            .heap
            .get_property(fx.global, Wtf8::from_str(MEDIA_HOLDER_KEY))
            .expect("holder exists");
        assert!(!holder.writable && !holder.enumerable && !holder.configurable);
        let fire = fx
            .heap
            .get_property(fx.global, Wtf8::from_str(FIRE_MEDIA_KEY))
            .expect("fire native exists");
        assert!(!fire.writable && !fire.enumerable && !fire.configurable);

        let list = obj_of(match_media(&mut fx, "(min-width: 100px)"));
        for key in [
            MQL_CTX_KEY,
            MQL_QUERY_KEY,
            MQL_MATCHES_KEY,
            MQL_LISTENERS_KEY,
        ] {
            let prop = fx
                .heap
                .get_property(list, Wtf8::from_str(key))
                .unwrap_or_else(|| panic!("missing hidden slot {key}"));
            assert!(
                !prop.writable && !prop.enumerable && !prop.configurable,
                "hidden slot {key} must be locked"
            );
        }
    }

    #[test]
    fn fire_native_is_realm_bound() {
        let mut fx = setup();
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let bits = |v: f32| Value::Float(f64::from(v.to_bits()));
        assert!(
            n_fire_media_change(
                &mut fx.heap,
                Value::Object(foreign),
                &[bits(1000.0), bits(600.0)],
            )
            .is_err(),
            "a foreign receiver must not resolve a context"
        );
    }
}
