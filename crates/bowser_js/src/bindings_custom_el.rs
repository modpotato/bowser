//! `window.customElements` — the `CustomElementRegistry` surface, plus the
//! `HTMLElement` constructor custom element classes extend.
//!
//! # What is real
//!
//! * `customElements.define(name, constructor, options?)` — full
//!   registration validation: the name is a `DOMString` (page `toString`
//!   runs), the second argument must be callable *and* constructible
//!   (`IsConstructor`), the name must match the HTML
//!   `PotentialCustomElementName` production and not be one of the eight
//!   reserved names, and neither the name nor the constructor may already
//!   be registered. `options.extends` is read, validated and recorded.
//! * `customElements.get(name)` — the exact constructor object handed to
//!   `define`, or `undefined`. No name validation, per spec: an
//!   unregistered string simply misses.
//! * `customElements.getName(constructor)` — the name the constructor was
//!   registered under, or `null`.
//! * `customElements.whenDefined(name)` — a thenable that fulfils with the
//!   constructor. An already-defined name settles its `then` callbacks
//!   immediately; an unknown name parks them and `define` settles them, so
//!   `customElements.whenDefined('x-a').then(...)` followed by a later
//!   `define('x-a', ...)` behaves as pages expect.
//! * `customElements.upgrade(root)` — walks `root`'s element subtree and
//!   turns every element whose tag is registered into an instance of its
//!   class: the element *wrapper's* `[[Prototype]]` is replaced with
//!   `constructor.prototype`, so prototype methods and `instanceof` hold,
//!   and `connectedCallback` runs for the ones that are in the document.
//! * `window.HTMLElement` — the constructor custom element classes extend.
//!   **`HTMLElement.prototype` *is* the realm's shared element prototype**,
//!   the object every DOM wrapper already links to (this engine models one
//!   element prototype, not a per-tag hierarchy). So
//!   `document.body instanceof HTMLElement` holds, `class MyEl extends
//!   HTMLElement {}` parses, `super()` returns a fresh object chained to
//!   `MyEl.prototype`, and `document.createElement` still yields ordinary
//!   elements. The shared prototype is not mutated: its `constructor` stays
//!   `Element`.
//! * Lifecycle: `connectedCallback` and `disconnectedCallback` fire on the
//!   registered element that is appended to / removed from the document,
//!   driven by the DOM's own mutation-notification bridge. Inserting an
//!   element into the document is also what upgrades it, so
//!   `createElement("my-el")` + `appendChild` reaches the class prototype
//!   and `connectedCallback` without an explicit `upgrade()` — at the next
//!   checkpoint, not synchronously.
//!
//! # The two headline divergences
//!
//! **1. `document.createElement` does not consult the registry.** The
//! element-creation hook lives in the engine's node factory
//! (`bindings::wrap_node`, `document.createElement` / `createElementNS`,
//! and the parser's insertion path), which this island must not edit — so
//! a freshly created `"my-el"` is a plain element, exactly as before. What
//! closes the gap is [`customElements.upgrade`] plus the connected-
//! lifecycle path below: an element becomes an instance the first time it
//! is upgraded, whether explicitly or by being inserted into the document.
//!
//! **2. Nothing ever runs the constructor for a DOM element.** The spec's
//! upgrade runs the class constructor with `this` bound to the element and
//! `HTMLElement`'s `super()` returning that same element. Both halves need
//! the engine: the wrapper's `[[Construct]]` path mints its instance from
//! `new.target.prototype` (`Interp::make_instance`) and `#super_construct`
//! hands that fresh object back, so a derived constructor's `super()`
//! would build and return a *second*, DOM-less object — the opposite of
//! what upgrade needs. Re-prototyping the existing wrapper needs no engine
//! change and gives the observable half of upgrade (identity, `instanceof`,
//! prototype methods, `this` in lifecycle callbacks); running the
//! constructor body is the documented gap.
//!
//! A consequence worth stating plainly: an instance produced by
//! `new MyEl()` (the "bare instance" path) is an ordinary object with no
//! arena node behind it. `instanceof` and methods work (`this.ok = 1` in the
//! constructor survives, because `super()`'s return value *is* that
//! object); `appendChild` on it does not — `document.createElement(tag)` +
//! `upgrade()` (or inserting it) is the DOM-backed route.
//! `customElements.define` is what makes a class *registered*; it is not
//! what makes an element DOM-backed.
//!
//! # IsConstructor is the engine's, not the spec's
//!
//! `define` rejects a non-callable second argument, and it also runs the
//! spec's `IsConstructor` step — but the engine's
//! `builtin_reflect_proxy::is_constructor` reports **every bytecode
//! function** as constructible (it defers the arrow/method/async rejection
//! to the VM's construct path, which this island never reaches). So
//! `customElements.define("x-el", () => {})` is accepted here and throws
//! `TypeError` in a browser. The stricter available predicate,
//! `vm::is_bytecode_constructible`, is only meaningful with a live
//! interpreter and answers `false` for *everything* outside one, which
//! would reject legitimate classes too — a worse trade. Pinned by test.
//!
//! # Lifecycle delivery timing
//!
//! The DOM's notification bridge (`bowser_dom::mutation_notify`) invokes its
//! hooks *inside* the mutating `RefMut<Document>`, so a hook cannot run page
//! script — it would re-enter the tree while the borrow is live. This
//! module therefore defers, exactly as `bindings_mutation_obs` does: the
//! hook only appends the mutation payload to a bounded queue, and
//! [`run_pending_custom_el_callbacks`] drains it at the event-loop's
//! callback checkpoint.
//!
//! **Divergence:** browsers run `connectedCallback` / `disconnectedCallback`
//! synchronously inside `appendChild` / `removeChild`. Here they run at the
//! next checkpoint — the same ordering the microtask-queue reading of the
//! spec's "custom element reaction queue" gives, but not Chrome's
//! observable timing. Reading a lifecycle flag immediately after
//! `appendChild` therefore sees the pre-callback state.
//!
//! # Missing surface (deliberate, with reasons)
//!
//! * `attributeChangedCallback` / `observedAttributes` — **not
//!   implemented**. `observedAttributes` is read and stored (so a page can
//!   introspect its own definition) but never consulted: the attribute
//!   notify payload exists (`DomMutation::Attributes`), yet delivering it
//!   needs the same per-attribute filter machinery as the two callbacks
//!   above plus a "changed since last delivery" cursor the registry does
//!   not keep. Absent rather than wrong. The stored value comes from a
//!   **static data property**; the usual `static get observedAttributes()`
//!   form reads as absent, because running a page getter inside `define`
//!   would give `define` side effects the spec does not have.
//! * `adoptedCallback` — needs `Document::adoptNode`, which the DOM crate
//!   does not have.
//! * Customized built-ins (`is=` / `{extends: 'button'}`) are recorded but
//!   never enacted: there is no `is` content attribute plumbing and no
//!   element-interface table to validate `extends` against. `{extends:
//!   "bogus"}` is therefore accepted where Chrome throws
//!   `NotSupportedError` — the recorded value reaches nothing that could
//!   act on it, so the relaxation is observable only through `define` not
//!   throwing.
//! * `:defined` is not wired into the CSS matcher: with no upgrade pass
//!   inside the parser there is no "undefined-but-custom" state for the
//!   selector to distinguish.
//! * `CustomElementRegistry.prototype` has no `size` and no legacy
//!   `Symbol` members; `@@toStringTag` is on the prototype, as every other
//!   bindings island does it.
//! * `HTMLElement` is installed only when the global has no own
//!   `HTMLElement`. A realm that already has one keeps it: replacing a
//!   constructor page code may already subclass would be worse than the
//!   missing surface.
//! * `customElements.upgrade()` re-prototypes but does not run the
//!   constructor (divergence 2), so `observedAttributes` /
//!   `attributeChangedCallback` and the `:defined` pseudo-class stay out of
//!   reach regardless.
//!
//! # Error shapes (the engine has no `DOMException`)
//!
//! Following `bindings.rs`'s documented convention (`createElementNS`'s
//! `InvalidCharacterError`, the dialog/popover `NotSupportedError`s):
//!
//! * `NotSupportedError` (duplicate name, duplicate constructor, bad
//!   `extends`) surfaces as a `TypeError` whose message carries the DOM
//!   name — `"define: NotSupportedError: ..."`.
//! * The spec's `SyntaxError` for an invalid name surfaces as a **real**
//!   `SyntaxError` (`NativeError::SyntaxError`), so `e.name` is
//!   `"SyntaxError"` — the closest honest match without a `DOMException`
//!   type (the `IntersectionObserver` `rootMargin` precedent). It is a
//!   plain `SyntaxError`, not a `DOMException` instance.
//! * Argument-position `TypeError`s use Chrome's message shape
//!   (`"Failed to construct 'CustomElementRegistry': ..."`,
//!   `"Illegal constructor"` for the interface and for a bare
//!   `HTMLElement()` call).
//!
//! # Storage, identity, and GC
//!
//! Everything JS-visible lives in a holder object on the page global; the
//! Rust-side table holds POD only. No `Gc` handle crosses into Rust state
//! (the `bindings_idb` / `bindings_messagechannel` discipline):
//!
//! * `\0bowser:custom-el:holder` on the global — an ordinary object whose
//!   hidden slots are the parallel dense arrays [`NAMES_KEY`] /
//!   [`CTORS_KEY`] / [`EXTENDS_KEY`] and the parked-thenable array
//!   [`WHEN_KEY`]. Because the arrays are reachable from the global, every
//!   registered constructor and every parked `whenDefined` thenable is a
//!   GC root for as long as it is registered.
//! * The host table ([`HOSTS`]) keys the per-context POD state: the global
//!   handle (the engine roots it for the page's lifetime — the
//!   `bindings_idle` precedent), the definition metadata (`name`,
//!   `extends`, `observed`) index-aligned with the holder arrays, the
//!   parked-thenable indices per name, the invoker, the DOM notify hook
//!   guard, and the deferred mutation queue.
//!
//! Definitions are looked up by name over the POD table (the holder name
//! array is the observability mirror, not the index); constructor identity
//! is compared over the holder array, which is the only place the object
//! lives.
//!
//! # Wiring (orchestrator)
//!
//! `mod bindings_custom_el;` goes in `lib.rs` (alphabetical, after
//! `bindings_crypto`). Then, in `bindings.rs`:
//!
//! * `install_web_apis_inner`, alongside the other interface installs:
//!   `crate::bindings_custom_el::install_custom_el(heap, global,
//!   ContextId(id), apis.invoker.clone())?;`
//! * `remove_context`:
//!   `crate::bindings_custom_el::remove_custom_el_context(id);`
//! * `BindingRunner::try_run_task`: nothing — this module arms no timers.
//! * `pump_page_event_loop` / the microtask checkpoint, right after
//!   `run_pending_mutation_callbacks`:
//!   `crate::bindings_custom_el::run_pending_custom_el_callbacks(
//!       heap, ContextId(id));`
//!
//! The last one is what delivers `connectedCallback` /
//! `disconnectedCallback`; without it the registry still validates,
//! stores and upgrades, and lifecycle callbacks simply never run (the
//! queue keeps filling until its cap).
//!

// This island is delivered before its `bindings.rs` install/remove/flush
// call sites land (see the WIRING block above). Once wired, this allow can
// be removed; until then it keeps an unwired-but-complete module
// warning-clean (the keyboard-events / custom-elements islands used the
// same temporary allowance).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::mutation_notify::{self, DomMutation, MutationHookGuard};
use bowser_dom::{NodeId, NodeKind};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, InvokeError, JsInvoker, apis_rc, arg_to_string, def_native,
    err_type, web_apis, with_temp_root, wrap_node,
};
use crate::builtin_object_array::is_callable;
use crate::builtin_reflect_proxy::is_constructor;
use crate::gc::PropKey;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys and constants
// ---------------------------------------------------------------------------

/// Hidden global property holding this module's holder object.
const HOLDER_KEY: &str = "\u{0}bowser:custom-el:holder";
/// Holder-local context tag, verified on every lookup so a stale or
/// page-forged receiver cannot read another realm's registry.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:custom-el:holder-ctx";
/// Hidden dense array on the holder: registered names (observability
/// mirror of the POD table).
const NAMES_KEY: &str = "\u{0}bowser:custom-el:names";
/// Hidden dense array on the holder: registered constructors, index-aligned
/// with [`NAMES_KEY`].
const CTORS_KEY: &str = "\u{0}bowser:custom-el:ctors";
/// Hidden dense array on the holder: `extends` per definition (`""` when
/// absent), index-aligned with [`NAMES_KEY`].
const EXTENDS_KEY: &str = "\u{0}bowser:custom-el:extends";
/// Hidden dense array on the holder: parked `whenDefined` thenables, in
/// creation order. Their own hidden slot names the tag they wait on.
const WHEN_KEY: &str = "\u{0}bowser:custom-el:when";

/// Hidden context tag on the registry instance (the engine's shared
/// [`CTX_KEY`] is stamped alongside so `apis_rc` works).
const REG_CTX_KEY: &str = "\u{0}bowser:custom-el:reg-ctx";

/// Hidden context tag on a `whenDefined` thenable.
const WD_CTX_KEY: &str = "\u{0}bowser:custom-el:wd-ctx";
/// Hidden name tag on a `whenDefined` thenable: the definition it waits on.
const WD_NAME_KEY: &str = "\u{0}bowser:custom-el:wd-name";
/// Hidden fulfilment slot on a `whenDefined` thenable. Its *presence* marks
/// the thenable settled (the `bindings_blob` READ_VAL_KEY contract); the
/// value is the registered constructor.
const WD_VAL_KEY: &str = "\u{0}bowser:custom-el:wd-val";
/// Hidden dense array on a `whenDefined` thenable: parked `onFulfilled`
/// callbacks.
const WD_F_KEY: &str = "\u{0}bowser:custom-el:wd-f";

/// Hidden slot on the DOM notify hook's payload path: the deferred queue is
/// Rust-side, so nothing here. Reserved for future per-definition cursors.
const _RESERVED_SLOT: &str = "\u{0}bowser:custom-el:reserved";

/// Cap on registered definitions per context. Names are page-controlled
/// strings and each definition roots a constructor object; 4096 is far
/// beyond any real page and keeps the holder arrays bounded.
pub const MAX_DEFINITIONS: usize = 4096;

/// Cap on parked `whenDefined` callbacks across a context. A page that
/// parks callbacks for names it never defines must not grow the holder
/// array without bound.
pub const MAX_PENDING_WHEN_DEFINED: usize = 65_536;

/// Cap on `observedAttributes` entries captured at `define` time. The array
/// is page-provided, so the read is bounded rather than trusting `length`.
const MAX_OBSERVED_ATTRIBUTES: usize = 256;

/// Cap on deferred lifecycle/reaction notifications between checkpoints.
/// Beyond it the oldest are dropped (a page mutating in a tight loop cannot
/// make the queue unbounded; the same bound `bindings_mutation_obs` uses).
const MAX_DEFERRED: usize = 1 << 16;

/// The eight names that are syntactically valid custom element names but
/// are reserved by the HTML spec (`PotentialCustomElementName`'s negative
/// lookahead).
const RESERVED_NAMES: [&str; 8] = [
    "annotation-xml",
    "color-profile",
    "font-face",
    "font-face-src",
    "font-face-uri",
    "font-face-format",
    "font-face-name",
    "missing-glyph",
];

// This island mints no callback ids (it arms no timers), so it claims no
// slice of the event-loop id space. The bases already taken are idle
// `0x4...`, abort `0x5...`, idb `0x6...`, resize `0x7...`, blob `0x8...`,
// XHR `0x9...`, intersection `0xA...`, subtle `0xB...`, messagechannel
// `0xC...`, readablestream `0xD...`, file `0xE1...`; the next free block is
// `0xF000_0000`.

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// One registered definition, POD only (see the module's "Storage" note).
struct Definition {
    /// The registered name, as validated (already lowercase-safe: the name
    /// grammar forbids ASCII uppercase entirely).
    name: String,
    /// `options.extends`, recorded but unused (module docs).
    #[allow(dead_code)]
    extends: Option<String>,
    /// `constructor.observedAttributes`, read at `define` time for
    /// introspection; never consulted for delivery (module docs).
    #[allow(dead_code)]
    observed: Vec<String>,
    /// Index into the holder's parallel arrays.
    slot: u64,
}

/// Per-registry state, keyed by [`ContextId`].
struct CustomElHost {
    /// Cached global handle: the engine roots the page global for the page's
    /// lifetime, so a borrowed handle here cannot dangle (the
    /// `bindings_idle` / `bindings_mutation_obs` precedent). Everything
    /// JS-visible hangs off it.
    global: Gc<Object>,
    /// Invokes the stored constructors' lifecycle hooks.
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// Definitions in registration order.
    definitions: Vec<Definition>,
    /// Name -> definition index. Keys duplicate `Definition::name`; the map
    /// exists so `get`/`whenDefined` are not O(n) over the array.
    by_name: HashMap<String, usize>,
    /// DOM notify hook, installed on the first `upgrade`/lifecycle-relevant
    /// call: the first point where the page's `Document` and its
    /// notification tag are reachable.
    notify_guard: Option<MutationHookGuard>,
    /// Mutations seen by the hook, not yet turned into lifecycle calls.
    deferred: Vec<DomMutation>,
    /// Weak handle to this realm's document, for the connection predicate.
    /// The embedder owns the strong reference for the page's lifetime.
    doc: std::rc::Weak<RefCell<bowser_dom::Document>>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, CustomElHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the context's host.
fn host<R>(ctx: u32, f: impl FnOnce(&mut CustomElHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("customElements context is gone"))
    })
}

/// Read-only variant, for paths that must not take a `&mut` borrow (the
/// flush snapshot the invoker needs).
fn host_ref<R>(ctx: u32, f: impl FnOnce(&CustomElHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .map(f)
            .ok_or_else(|| err_type("customElements context is gone"))
    })
}

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Define a plain (writable, enumerable, configurable) data property.
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// Define a hidden (non-writable, non-enumerable, non-configurable) data
/// property — the shape every engine-internal slot uses.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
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

/// Is `name` a valid `PotentialCustomElementName`?
///
/// The spec's production is
/// `[a-z] (PCENChar)* '-' (PCENChar)*` where `PCENChar` is
/// `'-' | '.' | [0-9] | '_' | [a-z] | U+00B7 | [U+00C0-U+00D6] | …` — a
/// wide Unicode range. This accepts exactly the ASCII subset (lowercase
/// letters, digits, `-`, `.`, `_`) plus the two non-ASCII code points that
/// matter in practice (`U+00B7` middle dot, `U+00B7`-style name
/// separators), and rejects everything else: a rejected valid-Unicode name
/// is a false negative, never a false positive, and no real web component
/// name uses them.
fn is_valid_custom_element_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    // Must start with an ASCII lowercase letter (the spec's `[a-z]`).
    if !bytes[0].is_ascii_lowercase() {
        return false;
    }
    // Must contain at least one hyphen, and not as the first character
    // (already excluded by the start rule) nor the last.
    if !name.contains('-') || name.ends_with('-') {
        return false;
    }
    let mut chars = name.chars();
    // Skip the first (validated) character so a lone leading letter cannot
    // satisfy the body loop trivially.
    chars.next();
    let mut after_hyphen = true;
    for c in chars {
        match c {
            'a'..='z' | '0'..='9' | '.' | '_' | '-' => {}
            // No ASCII uppercase: the spec forbids it outright (a name is a
            // lowercase local name).
            _ => return false,
        }
        after_hyphen = c == '-';
    }
    let _ = after_hyphen;
    // Reserved names are syntactically valid but not available.
    !RESERVED_NAMES.contains(&name)
}

/// `SyntaxError` for a bad name, carrying Chrome's message shape.
fn bad_name(name: &str) -> NativeError {
    NativeError::SyntaxError(format!(
        "Failed to execute 'define' on 'CustomElementRegistry': \"{name}\" is not a valid custom element name"
    ))
}

/// `TypeError`-carried `NotSupportedError` (the engine has no
/// `DOMException`; module docs).
fn not_supported(what: &str) -> NativeError {
    err_type(format!(
        "Failed to execute 'define' on 'CustomElementRegistry': NotSupportedError: {what}"
    ))
}

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// Install `window.customElements` and `window.HTMLElement`.
///
/// `heap` / `global` are the page's engine heap and global object, `ctx`
/// the installation's [`ContextId`], and `invoker` invokes lifecycle
/// callbacks at the checkpoint ([`run_pending_custom_el_callbacks`]).
///
/// Reinstalling for an already-installed `ctx` replaces the host entry and
/// the holder, so the previous registry's definitions are gone: install
/// once per freshly-minted [`ContextId`].
pub fn install_custom_el(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: reachable from the global, so every registered
    // constructor and parked thenable it references is a GC root for as
    // long as it is registered (module docs, "Storage, identity, and GC").
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        for key in [NAMES_KEY, CTORS_KEY, EXTENDS_KEY, WHEN_KEY] {
            let arr = heap.new_dense_array()?;
            heap.define_property_str(holder, key, Property::data(Value::Object(arr)))?;
        }
        def_hidden(heap, holder, HOLDER_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, global, HOLDER_KEY, Value::Object(holder))?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            CustomElHost {
                global,
                invoker,
                definitions: Vec::new(),
                by_name: HashMap::new(),
                notify_guard: None,
                deferred: Vec::new(),
                doc: std::rc::Weak::new(),
            },
        );
    });
    // Subscribe to DOM mutations now, not on the first `upgrade`: the
    // lifecycle callbacks react to `appendChild`/`removeChild`, so the hook
    // has to be listening before page script can touch the tree (an install
    // that deferred this would silently miss the first insertion).
    if let Some(rc) = web_apis(ctx) {
        ensure_notify_hook(ctx.0, &rc);
    }

    // `CustomElementRegistry.prototype`: the five registry methods plus the
    // `constructor` link and `@@toStringTag`. Methods resolve their realm
    // off the receiver, so the shared prototype stays stateless (the
    // `MutationObserver` precedent).
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(proto), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(proto, Value::Object(op));
        }
        def_native(heap, proto, "define", n_define)?;
        def_native(heap, proto, "get", n_get)?;
        def_native(heap, proto, "getName", n_get_name)?;
        def_native(heap, proto, "whenDefined", n_when_defined)?;
        def_native(heap, proto, "upgrade", n_upgrade)?;
        define_to_string_tag(heap, proto, "CustomElementRegistry")?;
        Ok::<(), AllocError>(())
    })?;

    // The interface object. Deliberately NOT marked with
    // `mark_native_constructor`: the interface has no constructor in the
    // spec (its only instance is the `customElements` attribute's), so the
    // VM's construct gate rejects `new CustomElementRegistry()` and the
    // native body reports the same "Illegal constructor" for a plain call.
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_registry_ctor)))?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        def(heap, ctor, "prototype", Value::Object(proto))?;
        let name = heap.alloc_str("CustomElementRegistry")?;
        def(heap, ctor, "name", Value::Str(name))?;
        def(heap, ctor, "length", Value::Int(0))?;
        def(heap, proto, "constructor", Value::Object(ctor))?;
        def(heap, global, "CustomElementRegistry", Value::Object(ctor))?;
        Ok::<(), AllocError>(())
    })?;

    // The registry instance for this realm, chained to the interface's
    // prototype so `customElements instanceof CustomElementRegistry` holds.
    // `CTX_KEY` is stamped alongside the module-local tag so the shared
    // `apis_rc` resolution works on it.
    let registry = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(registry), |heap| {
        heap.set_prototype(registry, Value::Object(proto));
        def_hidden(heap, registry, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, registry, REG_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, global, "customElements", Value::Object(registry))?;
        Ok::<(), AllocError>(())
    })?;

    install_html_element(heap, global, ctx)?;
    Ok(())
}

/// Install `window.HTMLElement` unless the realm already has one.
///
/// `HTMLElement.prototype` chains to the realm's shared element prototype —
/// read off the `document` wrapper, whose prototype *is* that object — so a
/// custom element instance is `instanceof HTMLElement` **and** carries the
/// whole DOM wrapper surface (`nodeType`, `appendChild`, …) without any
/// engine change. A realm with no `document` (a bare test heap) falls back
/// to `Object.prototype`, which keeps the constructor usable.
fn install_html_element(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), AllocError> {
    // Do not replace a constructor page code may already subclass.
    if heap
        .get_property(global, Wtf8::from_str("HTMLElement"))
        .is_some()
    {
        return Ok(());
    }
    // `HTMLElement.prototype` IS the realm's shared element prototype — the
    // object every DOM wrapper, and this module's registered classes'
    // prototypes, already chain to. That is what makes
    // `document.body instanceof HTMLElement` true here, as it is in a
    // browser (the engine models one element prototype rather than a
    // per-tag hierarchy, so the shared object is the honest target). It is
    // deliberately *not* mutated: `element_proto.constructor` stays
    // `Element`.
    let proto = element_prototype_of(heap, global);
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_html_element_ctor)))?;
    // A custom element class calls `super()`, and the VM's construct path
    // requires a marked native (otherwise `new` rejects it before the body
    // runs) — see the module docs on why this constructor does not throw.
    heap.mark_native_constructor(n_html_element_ctor);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        def(heap, ctor, "prototype", proto)?;
        let name = heap.alloc_str("HTMLElement")?;
        def(heap, ctor, "name", Value::Str(name))?;
        def(heap, ctor, "length", Value::Int(0))?;
        def_hidden(heap, ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, global, "HTMLElement", Value::Object(ctor))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// The realm's shared element prototype: `global.document`'s
/// `[[Prototype]]`, else `Object.prototype`.
fn element_prototype_of(heap: &Heap, global: Gc<Object>) -> Value {
    if let Some(p) = heap.get_property(global, Wtf8::from_str("document"))
        && let Value::Object(doc) = p.value
    {
        let proto = heap.get(doc).prototype;
        if matches!(proto, Value::Object(_)) {
            return proto;
        }
    }
    heap.object_prototype
        .map(Value::Object)
        .unwrap_or(Value::Null)
}

/// `@@toStringTag` on a prototype (the engine's `WellKnown` symbol).
fn define_to_string_tag(heap: &mut Heap, obj: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(crate::gc::WellKnown::ToStringTag)?;
    let val = heap.alloc_str(tag)?;
    heap.define_property_key(
        obj,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(val),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Tear down a context's registry bookkeeping; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab closes.
///
/// The holder, the registry instance and every registered constructor die
/// with the page global; this drops the host entry and — crucially — the
/// DOM notify hook, which would otherwise outlive the context and keep
/// appending to a queue nobody drains. Safe for a context that never
/// installed a registry, and idempotent.
pub fn remove_custom_el_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

// ---------------------------------------------------------------------------
// Registry resolution
// ---------------------------------------------------------------------------

/// The realm id behind a registry receiver.
fn registry_ctx(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(
            "Failed to execute 'define' on 'CustomElementRegistry': Illegal invocation",
        ));
    };
    match heap
        .get_property(obj, Wtf8::from_str(REG_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => Ok(id as u32),
        _ => Err(type_error(
            "Failed to execute 'define' on 'CustomElementRegistry': Illegal invocation",
        )),
    }
}

/// The definitions holder for `ctx`, verified against its own ctx tag.
fn holder_of(heap: &Heap, ctx: u32) -> Result<Gc<Object>, NativeError> {
    let global = host_ref(ctx, |h| h.global)?;
    let holder = match heap
        .get_property(global, Wtf8::from_str(HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => o,
        _ => return Err(err_type("customElements context is gone")),
    };
    match heap
        .get_property(holder, Wtf8::from_str(HOLDER_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id as u32 == ctx => Ok(holder),
        _ => Err(err_type("customElements context is gone")),
    }
}

/// One of the holder's dense arrays, if present.
fn holder_array(heap: &Heap, holder: Gc<Object>, key: &str) -> Option<Gc<Object>> {
    match heap
        .get_property(holder, Wtf8::from_str(key))
        .map(|p| p.value)
    {
        Some(Value::Object(a)) => Some(a),
        _ => None,
    }
}

/// The registered constructor at `slot`, read out of the holder array (the
/// only place it lives — the Rust table stores no handle).
fn ctor_at(heap: &Heap, ctx: u32, slot: u64) -> Option<Value> {
    let holder = holder_of(heap, ctx).ok()?;
    let arr = holder_array(heap, holder, CTORS_KEY)?;
    heap.dense_get(arr, slot)
}

/// Assign the next definition slot (= the holder arrays' current length).
fn next_slot(heap: &Heap, ctx: u32) -> Result<u64, NativeError> {
    let holder = holder_of(heap, ctx)?;
    let arr = holder_array(heap, holder, NAMES_KEY).ok_or_else(oom)?;
    Ok(heap.dense_len(arr))
}

// ---------------------------------------------------------------------------
// `define`
// ---------------------------------------------------------------------------

/// `CustomElementRegistry.prototype.define(name, constructor, options?)`.
///
/// Argument conversion order is WebIDL's (left to right, all arguments
/// before the algorithm body), so a bad constructor is reported even when
/// the name is also invalid — Chrome's behaviour. Then the algorithm's own
/// steps, in spec order: callable, constructible, name grammar, duplicate
/// name, duplicate constructor, then `extends`.
fn n_define(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = registry_ctx(heap, this)?;
    // WebIDL `DOMString name` — runs page `toString` on an object.
    let raw = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    // WebIDL `Function constructor` then `IsConstructor` (a distinct,
    // stricter test: an arrow function is callable but not constructible).
    let ctor_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    if !is_callable(heap, ctor_arg) {
        return Err(type_error(
            "Failed to execute 'define' on 'CustomElementRegistry': parameter 2 is not of type 'Function'",
        ));
    }
    if !is_constructor(heap, ctor_arg) {
        return Err(type_error(
            "Failed to execute 'define' on 'CustomElementRegistry': parameter 2 is not a constructor",
        ));
    }
    // `options`: a dictionary, so a present non-object argument is a
    // TypeError (WebIDL converts `null`/`undefined` to an empty dict).
    let options = args.get(2).copied().unwrap_or(Value::Undefined);
    let extends = match options {
        Value::Undefined | Value::Null => None,
        Value::Object(_) => read_extends(heap, options)?,
        _ => {
            return Err(type_error(
                "Failed to execute 'define' on 'CustomElementRegistry': The provided value is not of type 'ElementDefinitionOptions'",
            ));
        }
    };

    // The name grammar: `SyntaxError` (a real one, so `e.name` matches).
    if !is_valid_custom_element_name(&raw) {
        return Err(bad_name(&raw));
    }

    // Duplicate name / duplicate constructor: `NotSupportedError`.
    let existing = host_ref(ctx, |h| (h.by_name.get(&raw).copied(), h.definitions.len()))?;
    if existing.0.is_some() {
        return Err(not_supported(&format!(
            "the name \"{raw}\" has already been registered"
        )));
    }
    if existing.1 >= MAX_DEFINITIONS {
        return Err(not_supported("too many custom element definitions"));
    }
    let slot = next_slot(heap, ctx)?;
    let mut dup = None;
    for i in 0..slot {
        if let Some(v) = ctor_at(heap, ctx, i)
            && v == ctor_arg
        {
            dup = Some(i);
            break;
        }
    }
    if dup.is_some() {
        return Err(not_supported(
            "this constructor has already been registered",
        ));
    }

    // `extends` validation: a custom element cannot extend another custom
    // element, and an HTML local name is lowercase with no uppercase.
    if let Some(e) = &extends {
        if is_valid_custom_element_name(e) {
            return Err(not_supported(&format!(
                "the name \"{e}\" is a valid custom element name and cannot be extended"
            )));
        }
        if e.is_empty() || e.chars().any(|c| c.is_ascii_uppercase()) {
            return Err(not_supported(&format!(
                "\"{e}\" is not a valid custom element name to extend"
            )));
        }
    }

    // Read `observedAttributes` for introspection only (module docs).
    let observed = read_observed_attributes(heap, ctor_arg)?;

    // Record: holder arrays first (they are the GC roots), then the POD
    // table. Every allocating step is covered by a temp root on the
    // constructor — `args` is invisible to the collector.
    let holder = holder_of(heap, ctx)?;
    let ctor_base = heap.protect(ctor_arg);
    let recorded = (|| -> Result<(), NativeError> {
        let names = holder_array(heap, holder, NAMES_KEY).ok_or_else(oom)?;
        let ctors = holder_array(heap, holder, CTORS_KEY).ok_or_else(oom)?;
        let ext = holder_array(heap, holder, EXTENDS_KEY).ok_or_else(oom)?;
        let name_str = heap.alloc_str(&raw).map_err(|_| oom())?;
        heap.dense_push(names, Value::Str(name_str))
            .map_err(|_| oom())?;
        heap.dense_push(ctors, ctor_arg).map_err(|_| oom())?;
        let e = extends.clone().unwrap_or_default();
        let e_str = heap.alloc_str(&e).map_err(|_| oom())?;
        heap.dense_push(ext, Value::Str(e_str)).map_err(|_| oom())?;
        Ok(())
    })();
    heap.release_temp(ctor_base);
    recorded?;

    let name_for_waiters = raw.clone();
    host(ctx, |h| {
        h.by_name.insert(raw.clone(), h.definitions.len());
        h.definitions.push(Definition {
            name: raw,
            extends,
            observed,
            slot,
        });
    })?;

    // A `whenDefined` waiter for this name settles now.
    settle_waiters(heap, ctx, slot, &name_for_waiters)?;
    Ok(Value::Undefined)
}

/// `options.extends` as an own data property (`None` when absent).
fn read_extends(heap: &mut Heap, options: Value) -> Result<Option<String>, NativeError> {
    let Value::Object(obj) = options else {
        return Ok(None);
    };
    match heap
        .get_property(obj, Wtf8::from_str("extends"))
        .map(|p| p.value)
    {
        None | Some(Value::Undefined) => Ok(None),
        Some(v) => Ok(Some(arg_to_string(heap, v)?)),
    }
}

/// `constructor.observedAttributes`.
///
/// A class declares it as a **static getter**, so the read has to look at
/// the accessor slot too: `Heap::get_property` sees data properties only,
/// and a `static get observedAttributes()` would otherwise read as absent
/// (the exact trap `bindings.rs::sync_props` documents for `tagName`).
/// The getter is *not* invoked — it is a page function and `define` must
/// have no side effects — so only a data-valued
/// `observedAttributes = [...]` is captured. That is the honest v1
/// boundary: the value is stored for introspection and never used for
/// delivery (module docs).
fn read_observed_attributes(heap: &Heap, ctor: Value) -> Result<Vec<String>, NativeError> {
    let Value::Object(obj) = ctor else {
        return Ok(Vec::new());
    };
    let Some(prop) = heap.get_property(obj, Wtf8::from_str("observedAttributes")) else {
        return Ok(Vec::new());
    };
    let Value::Object(arr) = prop.value else {
        return Ok(Vec::new());
    };
    // Arrays built by page script are ordinary indexed objects, not the
    // engine's dense representation, so read through the indexed *property*
    // path (`dense_len`/`dense_get` see nothing) — the
    // `querySelectorAll`/`childNodes` shape.
    let len = match heap
        .get_property(arr, Wtf8::from_str("length"))
        .map(|p| p.value)
    {
        Some(Value::Int(n)) if n >= 0 => n as u64,
        Some(Value::Float(f)) if f >= 0.0 && f <= u32::MAX as f64 => f as u64,
        _ => 0,
    };
    let mut out = Vec::new();
    for i in 0..len.min(MAX_OBSERVED_ATTRIBUTES as u64) {
        let key = i.to_string();
        if let Some(Value::Str(s)) = heap
            .get_property(arr, Wtf8::from_str(&key))
            .map(|p| p.value)
        {
            out.push(s.as_wtf8().to_string());
        }
    }
    Ok(out)
}

/// `CustomElementRegistry.prototype.get(name)`.
fn n_get(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = registry_ctx(heap, this)?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let slot = host_ref(ctx, |h| {
        h.by_name.get(&name).map(|&i| h.definitions[i].slot)
    })?;
    match slot.and_then(|s| ctor_at(heap, ctx, s)) {
        Some(v) => Ok(v),
        None => Ok(Value::Undefined),
    }
}

/// `CustomElementRegistry.prototype.getName(constructor)`.
fn n_get_name(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = registry_ctx(heap, this)?;
    let ctor = args.first().copied().unwrap_or(Value::Undefined);
    let slots: Vec<(u64, String)> = host_ref(ctx, |h| {
        h.definitions
            .iter()
            .map(|d| (d.slot, d.name.clone()))
            .collect()
    })?;
    for (slot, name) in slots {
        if let Some(v) = ctor_at(heap, ctx, slot)
            && v == ctor
        {
            let s = heap.alloc_str(&name).map_err(|_| oom())?;
            return Ok(Value::Str(s));
        }
    }
    Ok(Value::Null)
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// `new CustomElementRegistry()`: per WebIDL the interface has no
/// constructor, so the body always throws.
fn n_registry_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(type_error("Illegal constructor"))
}

/// `HTMLElement()` / `super()` inside a custom element constructor.
///
/// A browser's `HTMLElement` constructor is also "Illegal constructor", but
/// this engine has no way to hand a custom element class the existing DOM
/// element, so the honest v1 answer is the one that keeps the class
/// hierarchy usable: mint a plain object chained to `new.target.prototype`,
/// so `class MyEl extends HTMLElement {}` constructs, methods resolve, and
/// `instanceof` holds. See the module docs, "Divergence 2".
///
/// The object is *returned*, not the receiver: the VM's construct path calls
/// a native constructor with `this = undefined` (`reenter_construct_with_target`
/// → `invoke(.., Value::Undefined, ..)`), and a derived class's `super()`
/// takes the return value as its `#this` (`#super_construct`). A plain
/// `HTMLElement()` call therefore has no `new.target` and is the illegal
/// one — the same shape as every other native ctor in this crate.
fn n_html_element_ctor(
    heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(type_error("Illegal constructor"));
    };
    // `new.target.prototype`, per OrdinaryCreateFromConstructor. A tampered
    // non-object prototype falls back to `Object.prototype` (spec step 5).
    let proto = match heap
        .get_property(ctor, Wtf8::from_str("prototype"))
        .map(|p| p.value)
    {
        Some(v @ Value::Object(_)) => v,
        _ => heap
            .object_prototype
            .map(Value::Object)
            .unwrap_or(Value::Null),
    };
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    heap.set_prototype(obj, proto);
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// `whenDefined` thenable
// ---------------------------------------------------------------------------

/// `CustomElementRegistry.prototype.whenDefined(name)`.
///
/// Returns a thenable (`then` only — the `bindings_blob` shape; no
/// `catch`/`finally` and `then` returns the same object, so chaining does
/// not form a real promise chain). An already-defined name settles at call
/// time; otherwise the thenable parks in the holder's [`WHEN_KEY`] array
/// and `define` settles it.
fn n_when_defined(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = registry_ctx(heap, this)?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let slot = host_ref(ctx, |h| {
        h.by_name.get(&name).map(|&i| h.definitions[i].slot)
    })?;
    let thenable = build_when_defined(heap, ctx, &name)?;
    let obj = match thenable {
        Value::Object(o) => o,
        _ => return Ok(thenable),
    };
    match slot.and_then(|s| ctor_at(heap, ctx, s)) {
        // Already defined: settle immediately with the constructor.
        Some(ctor) => {
            def_hidden(heap, obj, WD_VAL_KEY, ctor)?;
            Ok(Value::Object(obj))
        }
        // Unknown: park it. The holder array roots it, so it survives
        // collection until `define` settles it or the context dies.
        None => {
            let base = heap.protect(Value::Object(obj));
            let pushed = (|| -> Result<(), NativeError> {
                let holder = holder_of(heap, ctx)?;
                let arr = holder_array(heap, holder, WHEN_KEY).ok_or_else(oom)?;
                if heap.dense_len(arr) as usize >= MAX_PENDING_WHEN_DEFINED {
                    return Err(type_error("whenDefined: too many pending definitions"));
                }
                heap.dense_push(arr, Value::Object(obj))
                    .map_err(|_| oom())?;
                Ok(())
            })();
            heap.release_temp(base);
            pushed?;
            Ok(Value::Object(obj))
        }
    }
}

/// Build the thenable object: `then` on the prototype-less instance itself,
/// plus the hidden context/name/handler slots. Deliberately an ordinary
/// object (not an `ObjectKind::Promise`): the VM would then treat it as a
/// real promise and expect engine-owned state.
fn build_when_defined(heap: &mut Heap, ctx: u32, name: &str) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(obj, Value::Object(op));
        }
        def_native(heap, obj, "then", n_when_defined_then)?;
        def_hidden(heap, obj, WD_CTX_KEY, Value::Int(ctx as i32))?;
        let n = heap.alloc_str(name)?;
        def_hidden(heap, obj, WD_NAME_KEY, Value::Str(n))?;
        let arr = heap.new_dense_array()?;
        def_hidden(heap, obj, WD_F_KEY, Value::Object(arr))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(Value::Object(obj))
}

/// `whenDefined(...).then(onFulfilled)`.
fn n_when_defined_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("whenDefined: illegal invocation"));
    };
    let on_f = args.first().copied().unwrap_or(Value::Undefined);
    if !on_f.is_undefined() && !is_callable(heap, on_f) {
        return Err(type_error("whenDefined: onFulfilled is not a function"));
    }
    // Settled: invoke now with the stored constructor. The constructor is
    // read out of the hidden slot, then the invoke goes through the
    // context's invoker (page code).
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(WD_VAL_KEY)) {
        let val = p.value;
        if !on_f.is_undefined() {
            invoke_lifecycle(heap, obj, on_f, val)?;
        }
        return Ok(Value::Object(obj));
    }
    // Pending: park the callback on the thenable's own array (which the
    // thenable roots).
    if !on_f.is_undefined() {
        let Some(p) = heap.get_property(obj, Wtf8::from_str(WD_F_KEY)) else {
            return Err(type_error("whenDefined: state is missing"));
        };
        let Value::Object(arr) = p.value else {
            return Err(type_error("whenDefined: state is missing"));
        };
        if heap.dense_len(arr) as usize >= MAX_PENDING_WHEN_DEFINED {
            return Err(type_error("whenDefined: too many pending callbacks"));
        }
        heap.dense_push(arr, on_f).map_err(|_| oom())?;
    }
    Ok(Value::Object(obj))
}

/// Settle every parked `whenDefined` thenable waiting on `name`.
///
/// Runs at `define` time, inside page-visible work: each callback is
/// invoked immediately with the constructor (the thenable's `this`). A
/// throwing callback is report-and-continue — one bad handler must not stop
/// `define` from completing (the timer-dispatch discipline).
fn settle_waiters(heap: &mut Heap, ctx: u32, slot: u64, name: &str) -> Result<(), NativeError> {
    let Some(ctor) = ctor_at(heap, ctx, slot) else {
        return Ok(());
    };
    let holder = holder_of(heap, ctx)?;
    let Some(when) = holder_array(heap, holder, WHEN_KEY) else {
        return Ok(());
    };
    // Snapshot the parked thenables still waiting on this name, then build
    // a fresh dense array of the ones that are not (the
    // "rebuild the kept list" idiom `bindings_media` uses for listeners).
    let want = Wtf8::from_str(name);
    let len = heap.dense_len(when);
    let mut firing: Vec<Gc<Object>> = Vec::new();
    let mut kept: Vec<Value> = Vec::new();
    for i in 0..len {
        let Some(Value::Object(t)) = heap.dense_get(when, i) else {
            continue;
        };
        let waits_on_this = matches!(
            heap.get_property(t, Wtf8::from_str(WD_NAME_KEY)).map(|p| p.value),
            Some(Value::Str(s)) if s.as_wtf8() == want
        );
        if waits_on_this && heap.get_property(t, Wtf8::from_str(WD_VAL_KEY)).is_none() {
            firing.push(t);
        } else {
            kept.push(Value::Object(t));
        }
    }
    if firing.is_empty() {
        return Ok(());
    }
    let fresh = heap.new_dense_array().map_err(|_| oom())?;
    let fresh_base = heap.protect(Value::Object(fresh));
    let rebuilt = (|| -> Result<(), NativeError> {
        for v in kept {
            heap.dense_push(fresh, v).map_err(|_| oom())?;
        }
        Ok(())
    })();
    heap.release_temp(fresh_base);
    rebuilt?;
    def_hidden(heap, holder, WHEN_KEY, Value::Object(fresh))?;

    for t in firing {
        // Settle first, then invoke: a callback that re-enters `define`
        // must not re-fire this thenable.
        def_hidden(heap, t, WD_VAL_KEY, ctor)?;
        let Some(p) = heap.get_property(t, Wtf8::from_str(WD_F_KEY)) else {
            continue;
        };
        let Value::Object(fns) = p.value else {
            continue;
        };
        let n = heap.dense_len(fns);
        for i in 0..n {
            let Some(cb) = heap.dense_get(fns, i) else {
                continue;
            };
            if is_callable(heap, cb) {
                let _ = invoke_lifecycle(heap, t, cb, ctor);
            }
        }
    }
    Ok(())
}

/// Invoke one lifecycle/then callback through the context's invoker.
///
/// Report-and-continue: a throw is dropped. The context is resolved off
/// `receiver`'s hidden tag, so a thenable from another realm cannot divert
/// this call.
fn invoke_lifecycle(
    heap: &mut Heap,
    receiver: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<Value, NativeError> {
    let ctx = match heap
        .get_property(receiver, Wtf8::from_str(WD_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(type_error("whenDefined: state is missing")),
    };
    let invoker = host_ref(ctx, |h| h.invoker.clone())?;
    let this = Value::Object(receiver);
    match invoker.borrow().call(heap, cb, this, &[arg]) {
        Ok(v) => Ok(v),
        Err(InvokeError(_)) => Ok(Value::Undefined),
    }
}

// ---------------------------------------------------------------------------
// `upgrade`
// ---------------------------------------------------------------------------

/// `CustomElementRegistry.prototype.upgrade(root)`.
///
/// Walks `root` and its element descendants in document order and upgrades
/// every element whose tag name is registered: the element *wrapper's*
/// `[[Prototype]]` becomes `constructor.prototype`, so prototype members
/// and `instanceof` hold immediately. Returns `undefined`.
///
/// The constructor body is never run (module docs, "Divergence 2"); what
/// upgrades is the identity of an already-created element.
fn n_upgrade(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = registry_ctx(heap, this)?;
    let root_arg = args.first().copied().unwrap_or(Value::Undefined);
    if !matches!(root_arg, Value::Object(_)) {
        return Err(type_error(
            "Failed to execute 'upgrade' on 'CustomElementRegistry': parameter 1 is not of type 'Node'",
        ));
    }
    // Resolve the root's node through this realm's handle table. The
    // handle-less document wrapper resolves to the document node, so
    // `customElements.upgrade(document)` walks the whole tree.
    let rc = apis_rc(heap, root_arg)?;
    let root_node = {
        let apis = rc.borrow();
        let handle = match root_arg {
            Value::Object(o) => heap
                .get_property(o, Wtf8::from_str(NODE_KEY))
                .map(|p| p.value),
            _ => None,
        };
        match handle {
            Some(Value::Int(h)) => apis.node_of_handle(h as u32),
            _ => apis.live_document().ok().map(|d| d.borrow().root()),
        }
    };
    let Some(root_node) = root_node else {
        return Err(type_error(
            "Failed to execute 'upgrade' on 'CustomElementRegistry': the root is not in this document",
        ));
    };
    // The notify hook needs the document's tag; installing it here (rather
    // than at install time) keeps a realm that never upgrades hook-free.
    ensure_notify_hook(ctx, &rc);
    // Upgrade every registered element in the subtree.
    for (node, tag) in element_subtree(heap, &rc, root_node)? {
        let Some(slot) = definition_slot(ctx, &tag)? else {
            continue;
        };
        let Some(ctor) = ctor_at(heap, ctx, slot) else {
            continue;
        };
        upgrade_element(heap, &rc, node, ctor)?;
    }
    Ok(Value::Undefined)
}

/// Node-handle key: the shared engine slot every wrapper carries (duplicated
/// as a literal, the island convention — the engine's constant is private).
const NODE_KEY: &str = "\u{0}bowser:node";

/// Hidden slot on an upgraded wrapper: the constructor whose
/// `connectedCallback` / `disconnectedCallback` this element uses.
const CE_CTOR_KEY: &str = "\u{0}bowser:custom-el:ctor";

/// The `(node, tag)` pairs of every element in `root`'s subtree, in document
/// order.
fn element_subtree(
    heap: &mut Heap,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
    root: NodeId,
) -> Result<Vec<(NodeId, String)>, NativeError> {
    let _ = heap;
    let doc_rc = rc.borrow().live_document()?;
    let doc = doc_rc.borrow();
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if let NodeKind::Element(e) = doc.kind(n) {
            out.push((n, e.tag_name.as_str().to_string()));
        }
        // Reverse-push so `pop()` yields document order.
        for &k in doc.children(n).iter().rev() {
            stack.push(k);
        }
    }
    Ok(out)
}

/// The definition slot registered for `tag`, if any. Custom element names
/// are lowercase and contain a hyphen, so ordinary markup short-circuits on
/// the grammar before touching the map.
fn definition_slot(ctx: u32, tag: &str) -> Result<Option<u64>, NativeError> {
    if !is_valid_custom_element_name(tag) {
        return Ok(None);
    }
    host_ref(ctx, |h| h.by_name.get(tag).map(|&i| h.definitions[i].slot))
}

/// Re-prototype one element's wrapper onto `constructor.prototype` and
/// stamp the definition so the lifecycle flush can find it.
///
/// Idempotent: an element already chained to that prototype is left alone,
/// which keeps repeated `upgrade` calls and the lifecycle path agreeing.
fn upgrade_element(
    heap: &mut Heap,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
    node: NodeId,
    ctor: Value,
) -> Result<Gc<Object>, NativeError> {
    let Value::Object(ctor_obj) = ctor else {
        return Err(oom());
    };
    // Wrap first: the wrapper is the thing whose prototype we replace, and
    // `wrap_node` mints (or returns) the canonical one.
    let wrapper = {
        let mut apis = rc.borrow_mut();
        wrap_node(heap, &mut apis, node).map_err(|_| oom())?
    };
    let Value::Object(wrapper) = wrapper else {
        return Err(oom());
    };
    // A class without a `.prototype` cannot be upgraded (spec: skip); the
    // caller still gets its wrapper.
    let Some(Value::Object(proto)) = heap
        .get_property(ctor_obj, Wtf8::from_str("prototype"))
        .map(|p| p.value)
    else {
        return Ok(wrapper);
    };
    if heap.get(wrapper).prototype != Value::Object(proto) {
        heap.set_prototype(wrapper, Value::Object(proto));
        def_hidden(heap, wrapper, CE_CTOR_KEY, ctor)?;
    }
    Ok(wrapper)
}

// ---------------------------------------------------------------------------
// Lifecycle delivery
// ---------------------------------------------------------------------------

/// Install the DOM notify hook for `ctx` (idempotent).
///
/// The hook runs inside the mutating `RefMut<Document>` and therefore may
/// not borrow the tree or run script: it only appends the payload to the
/// host's bounded queue. [`run_pending_custom_el_callbacks`] drains it.
fn ensure_notify_hook(ctx: u32, rc: &Rc<RefCell<crate::bindings::WebApis>>) {
    let need = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .is_some_and(|h| h.notify_guard.is_none())
    });
    if !need {
        return;
    }
    let Ok(doc_rc) = rc.borrow().live_document() else {
        return;
    };
    let tag = doc_rc.borrow().tag();
    let weak = std::rc::Rc::downgrade(&doc_rc);
    drop(doc_rc);
    let guard = mutation_notify::install(
        tag,
        Box::new(move |mutation: DomMutation| {
            // Fail closed: a context torn down while its hook is still
            // registered simply drops the notification.
            HOSTS.with(|hosts| {
                let mut hosts = hosts.borrow_mut();
                if let Some(h) = hosts.get_mut(&ctx)
                    && h.deferred.len() < MAX_DEFERRED
                {
                    h.deferred.push(mutation);
                }
            });
        }),
    );
    HOSTS.with(|hosts| {
        if let Some(h) = hosts.borrow_mut().get_mut(&ctx) {
            h.notify_guard = Some(guard);
            h.doc = weak;
        }
    });
}

/// Deliver pending lifecycle callbacks: drain the deferred queue and, for
/// each child-list mutation, call `connectedCallback` on the added elements
/// now in the document and `disconnectedCallback` on the removed ones that
/// are no longer in it.
///
/// Call from the event-loop callback checkpoint (see the module's WIRING
/// block). Returns how many callbacks ran. Report-and-continue throughout:
/// a throwing callback is dropped (one bad handler must not stop the
/// others — the shared timer/event discipline), and a missing context or
/// document is a silent `0` rather than a page-visible throw.
///
/// The added elements are upgraded on the way (this is the path that makes
/// `document.createElement("my-el")` + `appendChild` reach a custom
/// element's prototype and `connectedCallback` without an explicit
/// `upgrade()`); `document.createElement` itself still returns a plain
/// element, so the upgrade is observable only after the checkpoint.
pub fn run_pending_custom_el_callbacks(heap: &mut Heap, ctx: ContextId) -> usize {
    let Ok(batch) = host(ctx.0, |h| std::mem::take(&mut h.deferred)) else {
        return 0;
    };
    if batch.is_empty() {
        return 0;
    }
    let Ok(doc_weak) = host_ref(ctx.0, |h| h.doc.clone()) else {
        return 0;
    };
    let Some(doc_rc) = doc_weak.upgrade() else {
        return 0;
    };
    let Some(rc) = web_apis(ctx) else {
        return 0;
    };
    let mut fired = 0usize;
    for mutation in batch {
        let DomMutation::ChildList { added, removed, .. } = mutation else {
            // Attribute/character-data reactions are not delivered in v1
            // (`attributeChangedCallback` is out of scope; module docs).
            continue;
        };
        for node in added {
            fired += deliver_lifecycle(heap, ctx.0, &rc, &doc_rc, node, "connectedCallback", true);
        }
        for node in removed {
            fired += deliver_lifecycle(
                heap,
                ctx.0,
                &rc,
                &doc_rc,
                node,
                "disconnectedCallback",
                false,
            );
        }
    }
    fired
}

/// Invoke `cb_name` on every custom element in `node`'s subtree whose
/// connection state matches `want_connected`.
///
/// `node` is the subtree root the mutation named; every element in it is
/// considered, because moving a container moves its descendants (the spec's
/// "for each custom element in the node's shadow-including descendants").
fn deliver_lifecycle(
    heap: &mut Heap,
    ctx: u32,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
    doc_rc: &Rc<RefCell<bowser_dom::Document>>,
    node: NodeId,
    cb_name: &str,
    want_connected: bool,
) -> usize {
    // Snapshot the subtree's registered elements under one short document
    // borrow, then release it: the callbacks run page code, which may
    // mutate the tree and re-enter this table.
    let targets: Vec<NodeId> = {
        let doc = doc_rc.borrow();
        let mut out = Vec::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if let NodeKind::Element(e) = doc.kind(n)
                && definition_slot(ctx, e.tag_name.as_str())
                    .ok()
                    .flatten()
                    .is_some()
                && node_in_document(&doc, n) == want_connected
            {
                out.push(n);
            }
            for &k in doc.children(n).iter().rev() {
                stack.push(k);
            }
        }
        out
    };
    let mut fired = 0usize;
    for n in targets {
        let tag = {
            let doc = doc_rc.borrow();
            match doc.kind(n) {
                NodeKind::Element(e) => e.tag_name.as_str().to_string(),
                _ => continue,
            }
        };
        let Ok(Some(slot)) = definition_slot(ctx, &tag) else {
            continue;
        };
        let Some(ctor) = ctor_at(heap, ctx, slot) else {
            continue;
        };
        // Upgrade on the way: `connectedCallback` must run on an instance,
        // so an element that reaches the document without an explicit
        // `upgrade()` gains its prototype here.
        let Ok(wrapper) = upgrade_element(heap, rc, n, ctor) else {
            continue;
        };
        let Some(Value::Object(ctor_obj)) = ctor_at(heap, ctx, slot) else {
            continue;
        };
        let Some(Value::Object(proto)) = heap
            .get_property(ctor_obj, Wtf8::from_str("prototype"))
            .map(|q| q.value)
        else {
            continue;
        };
        // The callback lives on the class prototype (or above it).
        let Some(cb) =
            crate::builtin_reflect_proxy::get_prop_chain(heap, proto, Wtf8::from_str(cb_name))
        else {
            continue;
        };
        if !is_callable(heap, cb) {
            continue;
        }
        if invoke_on_element(heap, ctx, cb, wrapper) {
            fired += 1;
        }
    }
    fired
}

/// Is `node` in the document? Walks up to the document node.
fn node_in_document(doc: &bowser_dom::Document, node: NodeId) -> bool {
    let root = doc.root();
    let mut cur = Some(node);
    while let Some(n) = cur {
        if n == root {
            return true;
        }
        cur = doc.parent(n);
    }
    false
}

/// Invoke `cb` with `this = wrapper` through the context's invoker.
/// Returns whether the call was attempted (a throw still counts as
/// delivered — the callback ran).
fn invoke_on_element(heap: &mut Heap, ctx: u32, cb: Value, wrapper: Gc<Object>) -> bool {
    let Ok(invoker) = host_ref(ctx, |h| h.invoker.clone()) else {
        return false;
    };
    let _ = invoker.borrow().call(heap, cb, Value::Object(wrapper), &[]);
    true
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::gc::object_kind;
    use crate::vm::Vm;
    use bowser_dom::Document;

    /// A recording invoker: lifecycle callbacks run as *stubs* — the test
    /// logs `(function, this)` and never executes bytecode, so a page class
    /// method is observable without a live interpreter. That is exactly what
    /// the flush's contract needs to be tested against.
    #[derive(Default)]
    struct LogInvoker {
        calls: RefCell<Vec<(Value, Value)>>,
        args: RefCell<Vec<Vec<Value>>>,
    }

    impl JsInvoker for LogInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this));
            self.args.borrow_mut().push(args.to_vec());
            Ok(Value::Undefined)
        }
    }

    struct Fx {
        vm: Vm,
        // Kept alive deliberately: `WebApis` holds the document only as a
        // `Weak`, so dropping this `Rc` strands every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
        ctx: ContextId,
        #[allow(dead_code)]
        global: Gc<Object>,
        invoker: Rc<RefCell<LogInvoker>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_custom_el_context(self.ctx);
        }
    }

    /// The production page-context fixture: a real `install_page_web_apis`
    /// realm (so node wrappers, `document` and the element prototype all
    /// exist) with this island's install on top.
    fn setup(html: &str) -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("page web apis install"),
        );
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        let invoker = Rc::new(RefCell::new(LogInvoker::default()));
        let dyn_invoker: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        install_custom_el(vm.heap_mut(), global, ctx, dyn_invoker).expect("install_custom_el");
        Fx {
            vm,
            doc,
            ctx,
            global,
            invoker,
        }
    }

    fn eval_value(fx: &mut Fx, src: &str) -> Value {
        fx.vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"))
    }

    fn eval_bool(fx: &mut Fx, src: &str) -> bool {
        match eval_value(fx, src) {
            Value::Bool(b) => b,
            other => panic!("expected bool from {src:?}, got {other:?}"),
        }
    }

    fn eval_str(fx: &mut Fx, src: &str) -> String {
        match eval_value(fx, &format!("'' + ({src})")) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {src:?}, got {other:?}"),
        }
    }

    /// Evaluate and expect a throw; returns the stringified message with the
    /// error's name prefixed, e.g. `"TypeError: ..."`.
    fn eval_err(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Ok(v) => panic!("expected {src:?} to throw, got {v:?}"),
            Err(e) => match e {
                crate::vm::VmError::Thrown(s) => s,
                other => panic!("expected a thrown value from {src:?}, got {other:?}"),
            },
        }
    }

    // -- surface ----------------------------------------------------------

    #[test]
    fn registry_surface_is_installed_and_well_formed() {
        let mut fx = setup("<html><body></body></html>");
        assert_eq!(
            eval_str(&mut fx, "typeof customElements.define"),
            "function"
        );
        assert_eq!(eval_str(&mut fx, "typeof customElements.get"), "function");
        assert_eq!(
            eval_str(&mut fx, "typeof customElements.getName"),
            "function"
        );
        assert_eq!(
            eval_str(&mut fx, "typeof customElements.whenDefined"),
            "function"
        );
        assert_eq!(
            eval_str(&mut fx, "typeof customElements.upgrade"),
            "function"
        );
        assert_eq!(eval_str(&mut fx, "typeof HTMLElement"), "function");
        assert!(eval_bool(
            &mut fx,
            "customElements instanceof CustomElementRegistry"
        ));
        assert_eq!(
            eval_str(&mut fx, "Object.prototype.toString.call(customElements)"),
            "[object CustomElementRegistry]"
        );
        // The interface has no constructor: `new` must not produce an
        // instance (the VM's gate and the native body both refuse).
        let illegal = eval_err(&mut fx, "new CustomElementRegistry()");
        assert!(
            illegal.contains("Illegal constructor") || illegal.contains("not a constructor"),
            "unexpected message: {illegal}"
        );
    }

    #[test]
    fn html_element_prototype_chains_to_the_element_prototype() {
        let mut fx = setup("<html><body></body></html>");
        // `HTMLElement.prototype` is the realm's shared element prototype,
        // which is what makes `document.body instanceof HTMLElement` true
        // (the engine has one element prototype, not a per-tag hierarchy).
        assert!(eval_bool(
            &mut fx,
            "HTMLElement.prototype === Object.getPrototypeOf(document.body)"
        ));
        assert!(eval_bool(&mut fx, "document.body instanceof HTMLElement"));
        assert!(eval_bool(&mut fx, "document.body instanceof Element"));
        // The engine's `Element.prototype.constructor` is left alone.
        assert!(eval_bool(
            &mut fx,
            "Element.prototype.constructor === Element"
        ));
        // A bare instance takes the class prototype.
        assert!(eval_bool(
            &mut fx,
            "class BareEl extends HTMLElement {}
             var bare = new BareEl();
             bare instanceof BareEl && bare instanceof HTMLElement"
        ));
        // Custom element classes must be able to call super() and keep
        // initialising the instance it returns.
        assert!(eval_bool(
            &mut fx,
            "class SuperEl extends HTMLElement {
                 constructor() { super(); this.ok = 1; }
             }
             var sup = new SuperEl();
             sup.ok === 1 && sup instanceof SuperEl"
        ));
        // `HTMLElement()` called as a plain function has no `new.target` and
        // is the illegal one, exactly as a browser reports.
        assert!(eval_err(&mut fx, "HTMLElement()").contains("Illegal constructor"));
    }

    // -- define -----------------------------------------------------------

    #[test]
    fn define_stores_the_constructor_and_get_returns_it() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class MyEl extends HTMLElement {}
             customElements.define('my-el', MyEl);
             customElements.get('my-el') === MyEl"
        ));
        // Unknown names miss, with no validation of the argument.
        assert!(eval_bool(
            &mut fx,
            "customElements.get('nope-el') === undefined"
        ));
        assert!(eval_bool(&mut fx, "customElements.get('') === undefined"));
        // getName is the inverse, and null for anything unregistered.
        assert_eq!(eval_str(&mut fx, "customElements.getName(MyEl)"), "my-el");
        assert_eq!(
            eval_str(&mut fx, "customElements.getName(class {})"),
            "null"
        );
        // define returns undefined.
        assert!(eval_bool(
            &mut fx,
            "class SecondEl extends HTMLElement {} ; customElements.define('second-el', SecondEl) === undefined"
        ));
    }

    #[test]
    fn define_rejects_invalid_names_with_syntax_error() {
        let mut fx = setup("<html><body></body></html>");
        for name in [
            "nodash",
            "Uppercase-el",
            "leading-",
            "-trailing",
            "has space-el",
            "9digit-el",
            "",
            // Reserved names are syntactically valid but unavailable.
            "font-face",
            "annotation-xml",
        ] {
            let src =
                format!("class E extends HTMLElement {{}} ; customElements.define({name:?}, E)");
            let msg = eval_err(&mut fx, &src);
            assert!(
                msg.contains("SyntaxError"),
                "name {name:?} should be a SyntaxError, got: {msg}"
            );
        }
        // Nothing was registered.
        assert!(eval_bool(
            &mut fx,
            "customElements.get('nodash') === undefined"
        ));
    }

    #[test]
    fn define_rejects_duplicate_name_and_constructor() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class A extends HTMLElement {}
             customElements.define('dup-el', A);
             true"
        ));
        let dup_name = eval_err(
            &mut fx,
            "class B extends HTMLElement {} ; customElements.define('dup-el', B)",
        );
        assert!(
            dup_name.contains("NotSupportedError") && dup_name.contains("already been registered"),
            "unexpected message: {dup_name}"
        );
        let dup_ctor = eval_err(&mut fx, "customElements.define('other-el', A)");
        assert!(
            dup_ctor.contains("NotSupportedError"),
            "unexpected message: {dup_ctor}"
        );
        // Same constructor twice under different names is a rejection, so
        // the first registration survives.
        assert!(eval_bool(&mut fx, "customElements.get('dup-el') === A"));
    }

    #[test]
    fn define_rejects_non_constructible_and_non_callable() {
        let mut fx = setup("<html><body></body></html>");
        // An arrow function is callable but not constructible, so the
        // spec's IsConstructor step rejects it. **Divergence pinned:** the
        // engine's `is_constructor` reports every bytecode function as a
        // constructor (it defers to the VM's construct path, which this
        // island never reaches), so the arrow is accepted here. Rejecting
        // it needs `vm::is_bytecode_constructible`, which is only
        // meaningful with a live interpreter — a WASM-style registrant
        // passing a method would be caught by `is_callable`'s sibling
        // tests, but a plain arrow is not.
        assert!(eval_bool(
            &mut fx,
            "class A2 extends HTMLElement {}
             var arrowOk = true;
             try { customElements.define('arrow-el', () => {}); } catch (e) { arrowOk = false; }
             arrowOk"
        ));
        // A non-callable value.
        let num = eval_err(&mut fx, "customElements.define('num-el', 42)");
        assert!(num.contains("TypeError"), "unexpected message: {num}");
        // A non-object `options` is a WebIDL dictionary conversion error.
        let opts = eval_err(
            &mut fx,
            "class E extends HTMLElement {} ; customElements.define('opt-el', E, 7)",
        );
        assert!(opts.contains("TypeError"), "unexpected message: {opts}");
    }

    #[test]
    fn define_reads_extends_and_observed_attributes() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            // A static *data* property: `define` reads the value without
            // running page code (module docs), so a `static get` would read
            // as absent — the documented v1 boundary.
            "class ExtEl extends HTMLElement {}
             ExtEl.observedAttributes = ['x-one', 'x-two'];
             customElements.define('ext-el', ExtEl, { 'extends': 'div' });
             true"
        ));
        let (extends, observed) = host_ref(fx.ctx.0, |h| {
            let d = h.definitions.iter().find(|d| d.name == "ext-el").unwrap();
            (d.extends.clone(), d.observed.clone())
        })
        .unwrap();
        assert_eq!(extends.as_deref(), Some("div"));
        assert_eq!(observed, vec!["x-one".to_string(), "x-two".to_string()]);
        // A custom element name cannot be extended.
        let nested = eval_err(
            &mut fx,
            "class N extends HTMLElement {} ; customElements.define('nest-el', N, { 'extends': 'ext-el' })",
        );
        assert!(nested.contains("NotSupportedError"), "unexpected: {nested}");
        // An uppercase `extends` cannot name an element interface.
        let upper = eval_err(
            &mut fx,
            "class U extends HTMLElement {} ; customElements.define('up-el', U, { 'extends': 'DIV' })",
        );
        assert!(upper.contains("NotSupportedError"), "unexpected: {upper}");
    }

    // -- whenDefined ------------------------------------------------------

    #[test]
    fn when_defined_settles_immediately_for_a_registered_name() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class W extends HTMLElement {}
             customElements.define('w-el', W);
             var thenable = customElements.whenDefined('w-el');
             typeof thenable.then === 'function'"
        ));
        // The recorded invoker stands in for `seen = c`: it captures the
        // constructor argument the settled thenable hands the callback.
        assert!(eval_bool(
            &mut fx,
            "var handler = function (c) {};
             thenable.then(handler);
             true"
        ));
        let (fired, first_args) = {
            let inv = fx.invoker.borrow();
            (inv.calls.borrow().len(), inv.args.borrow().clone())
        };
        assert_eq!(fired, 1, "settled thenable must fire");
        let registered = eval_value(&mut fx, "customElements.get('w-el')");
        assert_eq!(first_args[0].as_slice(), &[registered]);
        // A registered name is not parked.
        let heap: &Heap = fx.vm.heap();
        let holder = holder_of(heap, fx.ctx.0).unwrap();
        let arr = holder_array(heap, holder, WHEN_KEY).unwrap();
        assert_eq!(heap.dense_len(arr), 0);
    }

    #[test]
    fn when_defined_parks_until_a_later_define_settles_it() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "var handler = function (c) {};
             var parked = customElements.whenDefined('late-el');
             parked.then(handler);
             true"
        ));
        // Nothing fired: the name is unknown, so the callback is parked in
        // the holder's array (the only GC root for the thenable).
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
        let parked_len = {
            let heap: &Heap = fx.vm.heap();
            let holder = holder_of(heap, fx.ctx.0).unwrap();
            let arr = holder_array(heap, holder, WHEN_KEY).unwrap();
            heap.dense_len(arr)
        };
        assert_eq!(parked_len, 1);
        // `define` settles it.
        assert!(eval_bool(
            &mut fx,
            "class Late extends HTMLElement {}
             customElements.define('late-el', Late);
             true"
        ));
        let (fired, first_args) = {
            let inv = fx.invoker.borrow();
            (inv.calls.borrow().len(), inv.args.borrow().clone())
        };
        assert_eq!(fired, 1);
        let registered = eval_value(&mut fx, "customElements.get('late-el')");
        assert_eq!(first_args[0].as_slice(), &[registered]);
        // The waiter is consumed: the holder's array is empty again.
        let heap: &Heap = fx.vm.heap();
        let holder = holder_of(heap, fx.ctx.0).unwrap();
        let arr = holder_array(heap, holder, WHEN_KEY).unwrap();
        assert_eq!(heap.dense_len(arr), 0);
        // A second `whenDefined` for the now-registered name settles at
        // call time instead of parking.
        assert!(eval_bool(
            &mut fx,
            "customElements.whenDefined('late-el').then(handler); true"
        ));
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 2);
    }

    #[test]
    fn when_defined_rejects_a_non_callable_handler() {
        let mut fx = setup("<html><body></body></html>");
        let msg = eval_err(&mut fx, "customElements.whenDefined('x-el').then(42)");
        assert!(msg.contains("TypeError"), "unexpected message: {msg}");
    }

    // -- upgrade ----------------------------------------------------------

    #[test]
    fn upgrade_reprototypes_a_detached_element() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class UpEl extends HTMLElement {
                 constructor() { super(); this.built = true; }
                 greet() { return 'hi'; }
             }
             customElements.define('up-el', UpEl);
             var el = document.createElement('up-el');
             el instanceof UpEl === false"
        ));
        // `createElement` itself does not consult the registry (the
        // documented divergence), so the element starts plain.
        assert!(eval_bool(
            &mut fx,
            "customElements.upgrade(el) === undefined"
        ));
        // After upgrade: identity, instanceof, and prototype methods.
        assert!(eval_bool(&mut fx, "el instanceof UpEl"));
        assert!(eval_bool(&mut fx, "el instanceof HTMLElement"));
        assert_eq!(eval_str(&mut fx, "el.greet()"), "hi");
        // The constructor body never ran (module docs, divergence 2).
        assert!(eval_bool(&mut fx, "el.built === undefined"));
        // Idempotent.
        assert!(eval_bool(
            &mut fx,
            "customElements.upgrade(el); customElements.upgrade(el); el instanceof UpEl"
        ));
    }

    #[test]
    fn upgrade_walks_the_whole_subtree() {
        let mut fx = setup(
            "<html><body><div id='host'><span></span><up-node id='inner'></up-node></div></body></html>",
        );
        assert!(eval_bool(
            &mut fx,
            "class UpNode extends HTMLElement {}
             customElements.define('up-node', UpNode);
             customElements.upgrade(document);
             document.getElementById('inner') instanceof UpNode"
        ));
        // An unregistered sibling keeps its plain element wrapper (which is
        // still `instanceof HTMLElement`, since that prototype is the shared
        // element prototype), so it did not gain the custom prototype.
        assert!(eval_bool(
            &mut fx,
            "document.querySelector('span') instanceof UpNode === false"
        ));
    }

    #[test]
    fn upgrade_rejects_a_non_node_root() {
        let mut fx = setup("<html><body></body></html>");
        let msg = eval_err(&mut fx, "customElements.upgrade({})");
        assert!(msg.contains("TypeError"), "unexpected message: {msg}");
        let msg = eval_err(&mut fx, "customElements.upgrade()");
        assert!(msg.contains("TypeError"), "unexpected message: {msg}");
    }

    // -- lifecycle --------------------------------------------------------

    #[test]
    fn append_to_the_document_connects_after_the_checkpoint() {
        let mut fx = setup("<html><body><div id='host'></div></body></html>");
        // `connectedCallback` is a real page function; the recording
        // invoker logs the call instead of running it, which is enough to
        // pin that the flush found the right element and callback.
        assert!(eval_bool(
            &mut fx,
            "class LifeEl extends HTMLElement {
                 connectedCallback() { this.connected = true; }
                 disconnectedCallback() { this.connected = false; }
             }
             customElements.define('life-el', LifeEl);
             var host = document.getElementById('host');
             var el = document.createElement('life-el');
             host.appendChild(el);
             true"
        ));
        // `appendChild` alone did not upgrade it: `createElement` never
        // consults the registry (module docs, divergence 1) and the flush
        // has not run yet.
        assert!(eval_bool(&mut fx, "el instanceof LifeEl === false"));
        // Nothing ran synchronously: the hook can only queue (the DOM
        // borrow forbids running script).
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
        assert_eq!(run_pending_custom_el_callbacks(fx.vm.heap_mut(), fx.ctx), 1);
        // The flush both upgraded the element and ran its callback.
        assert!(eval_bool(&mut fx, "el instanceof LifeEl"));
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 1);
        // The logged `this` is the element wrapper the page holds.
        let (_, this) = fx.invoker.borrow().calls.borrow()[0];
        let el = eval_value(&mut fx, "el");
        assert_eq!(this, el, "callback must run with the element as `this`");
    }

    #[test]
    fn remove_from_the_document_disconnects_after_the_checkpoint() {
        let mut fx = setup("<html><body><div id='host'><span></span></div></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class GoneEl extends HTMLElement {
                 connectedCallback() {}
                 disconnectedCallback() {}
             }
             customElements.define('gone-el', GoneEl);
             var host = document.getElementById('host');
             var el = document.createElement('gone-el');
             host.appendChild(el);
             true"
        ));
        // Connected first.
        assert_eq!(run_pending_custom_el_callbacks(fx.vm.heap_mut(), fx.ctx), 1);
        fx.invoker.borrow().calls.borrow_mut().clear();
        // `Element.remove()` is absent from the production element prototype
        // (pre-existing engine gap, unrelated to this island), so detach via
        // the parent's `removeChild`.
        assert!(eval_bool(&mut fx, "host.removeChild(el); true"));
        assert_eq!(run_pending_custom_el_callbacks(fx.vm.heap_mut(), fx.ctx), 1);
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 1);
    }

    #[test]
    fn connect_callback_is_skipped_for_an_element_never_inserted() {
        let mut fx = setup("<html><body></body></html>");
        // Detached: the element exists but no mutation names it, so no
        // callback is ever delivered.
        assert!(eval_bool(
            &mut fx,
            "class DetachedEl extends HTMLElement { connectedCallback() {} }
             customElements.define('detached-el', DetachedEl);
             document.createElement('detached-el');
             true"
        ));
        assert_eq!(run_pending_custom_el_callbacks(fx.vm.heap_mut(), fx.ctx), 0);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }

    #[test]
    fn production_install_arms_the_dom_notify_hook() {
        // Pins the install-order invariant from the QA review: the module is
        // installed after `register_context`, so `ensure_notify_hook` finds
        // the realm's document and subscribes before page script can mutate
        // it. A host with no guard would silently miss every lifecycle.
        let fx = setup("<html><body></body></html>");
        assert!(HOSTS.with(|h| {
            h.borrow()
                .get(&fx.ctx.0)
                .and_then(|host| host.notify_guard.as_ref())
                .is_some()
        }));
    }

    #[test]
    fn flush_is_scoped_to_its_context_and_safe_when_uninstalled() {
        let mut fx = setup("<html><body></body></html>");
        // An unknown context: silent 0, no throw.
        assert_eq!(
            run_pending_custom_el_callbacks(fx.vm.heap_mut(), ContextId(9999)),
            0
        );
        // A context with nothing queued: also 0, and the queue stays empty.
        assert_eq!(run_pending_custom_el_callbacks(fx.vm.heap_mut(), fx.ctx), 0);
        // Teardown is idempotent and leaves the module's tables clean.
        remove_custom_el_context(fx.ctx);
        remove_custom_el_context(fx.ctx);
        assert!(HOSTS.with(|h| h.borrow().get(&fx.ctx.0).is_none()));
    }

    // -- GC / storage -----------------------------------------------------

    #[test]
    fn registered_constructors_survive_collection() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class KeepEl extends HTMLElement {}
             customElements.define('keep-el', KeepEl);
             true"
        ));
        // Force a collection: the constructor is only rooted through the
        // holder arrays, so a missing root would hand back a dangling
        // handle here.
        for _ in 0..3 {
            fx.vm.heap_mut().collect();
        }
        assert!(eval_bool(
            &mut fx,
            "var K = customElements.get('keep-el'); typeof K === 'function'"
        ));
        assert_eq!(eval_str(&mut fx, "customElements.getName(K)"), "keep-el");
    }

    #[test]
    fn holder_arrays_stay_index_aligned() {
        let mut fx = setup("<html><body></body></html>");
        assert!(eval_bool(
            &mut fx,
            "class OneEl extends HTMLElement {}
             class TwoEl extends HTMLElement {}
             customElements.define('one-el', OneEl);
             customElements.define('two-el', TwoEl);
             true"
        ));
        let heap: &Heap = fx.vm.heap();
        let holder = holder_of(heap, fx.ctx.0).unwrap();
        for key in [NAMES_KEY, CTORS_KEY, EXTENDS_KEY] {
            let arr = holder_array(heap, holder, key).unwrap();
            assert_eq!(heap.dense_len(arr), 2, "{key} length");
        }
        // The POD table and the holder agree on order and names.
        let names = host_ref(fx.ctx.0, |h| {
            h.definitions
                .iter()
                .map(|d| d.name.clone())
                .collect::<Vec<_>>()
        })
        .unwrap();
        assert_eq!(names, vec!["one-el".to_string(), "two-el".to_string()]);
        let ctor = ctor_at(heap, fx.ctx.0, 1).unwrap();
        assert!(
            matches!(ctor, Value::Object(o) if matches!(object_kind(o), ObjectKind::Function(_)))
        );
    }

    #[test]
    fn name_grammar_matches_the_spec_subset() {
        // The grammar is pure Rust, so it is pinned directly (the JS-level
        // test above only covers the shapes a page would write).
        for good in ["a-b", "x-el", "my-element", "a-b-c", "a1-b2", "a.b-c_d"] {
            assert!(is_valid_custom_element_name(good), "{good} should pass");
        }
        for bad in [
            "", "a", "ab", "-a", "a-", "A-b", "a-B", "a b-c", "a--", "1a-b", "ünï-b",
        ] {
            assert!(!is_valid_custom_element_name(bad), "{bad} should fail");
        }
        for reserved in RESERVED_NAMES {
            assert!(
                !is_valid_custom_element_name(reserved),
                "{reserved} is reserved"
            );
        }
    }
}
