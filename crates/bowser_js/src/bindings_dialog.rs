//! The `HTMLDialogElement` interface object (HTML §4.11.4).
//!
//! # What already exists vs. what this module adds
//!
//! `bindings.rs` installs the dialog *state machine* on the realm's shared
//! element prototype: `show()` / `showModal()` / `close(returnValue)` /
//! `requestClose(returnValue)`, the `open` and `returnValue` IDL accessors,
//! and `closedBy` — as tag-gated natives/accessors, because this engine
//! models **one** element prototype rather than a per-tag hierarchy
//! (there is no `HTMLDivElement.prototype` either). Those natives own the
//! DOM side (`Document::show_dialog`, `show_dialog_modal`, `close_dialog`,
//! the modal flag, top-layer promotion, the trusted `cancel`/`close`
//! dispatch) and stay untouched: they are private to `bindings.rs` and
//! this module must not edit it.
//!
//! What the engine did **not** have is the `HTMLDialogElement` **interface
//! object**. `window.HTMLDialogElement` was undefined, so
//! `dialog instanceof HTMLDialogElement`
//! (`…/constraints/HTMLDialogElement.html`, and the `instanceof` half of
//! every dialog WPT) was a `ReferenceError`, and `class D extends
//! HTMLDialogElement {}` could not parse its heritage. That object — plus
//! `Symbol.hasInstance`, since one shared prototype cannot carry the
//! per-tag identity — is this module's whole subject.
//!
//! # Instance shape
//!
//! `HTMLDialogElement` is a non-constructible interface object ("Illegal
//! constructor", per WebIDL for an interface with no constructor
//! operation) whose `prototype` chains to the realm's shared element
//! prototype, so `dialog instanceof HTMLDialogElement` can never be
//! answered by the chain and is answered by `Symbol.hasInstance` instead.
//! The prototype carries the spec's member list:
//!
//! * `show`, `showModal`, `close`, `requestClose` — methods that
//!   **delegate to the production natives**. The production functions are
//!   captured at install time into hidden slots on this prototype, so a
//!   later page overwrite of `Element.prototype.show` cannot divert them
//!   (the same reason the engine keeps its host trampolines in locked
//!   slots). Delegation — rather than reimplementation — is what keeps one
//!   state machine: the island's methods and the inherited ones behave
//!   identically because they *are* the same functions.
//! * `open`, `returnValue`, `closedBy` — accessors implemented here over
//!   public `Document` queries, mirroring the production accessors'
//!   coercion and error semantics exactly (see the divergence note).
//! * `constructor` (the interface object itself) and
//!   `Symbol.toStringTag` = `"HTMLDialogElement"`, so
//!   `Object.prototype.toString.call(dialog)` reads
//!   `[object HTMLDialogElement]` for dialogs while other elements keep
//!   their existing tag.
//!
//! # Why the accessors are reimplemented (documented seam)
//!
//! Methods could be delegated because a native function value is an
//! ordinary object this module can hold. Accessors could not:
//! `Heap::get_property` reads **own data properties only** (no accessor
//! lookup), and the engine's accessor form is
//! [`AccessorProp`](crate::value::AccessorProp) whose getter/setter values
//! live in `AccessorProp`, not in `Property::value`. The bindings' dialog
//! getters are private fns and are installed via a private `def_accessor`,
//! so there is no reachable handle to re-install. Rather than duplicate
//! the *state* (this module keeps none), the accessors below read and
//! write the same `Document` state the production accessors do — one
//! source of truth, two doors. Behavioural parity with the production
//! accessors is pinned by tests (`interface_accessors_match_production`).
//!
//! # Events
//!
//! This module fires **no** events and installs **no** listener lists.
//! Page listeners register through the realm's single `addEventListener`
//! (installed by `bindings.rs` on the shared element prototype), and the
//! production `close()`/`requestClose()` natives already dispatch the
//! trusted, non-bubbling `close` and cancelable `cancel` events through
//! the engine's dispatch core. An island-owned emitter would either
//! double-fire (two deliveries for one close) or silently miss every
//! listener registered the normal way, and the island cannot interpose on
//! `addEventListener` without editing `bindings.rs`. Delegation is the
//! only sound shape, and it means the events a page sees are the
//! engine's real DOM events — correct `target`, `isTrusted`, and
//! `defaultPrevented` included, none of which an inert plain-object event
//! could carry.
//!
//! The one observable difference from a browser is **timing**: Chrome
//! queues the `close` event as a task (so `close()` returns before any
//! `close` listener runs — verified on this box: `firedNow=0`,
//! `firedLater=1`), while this engine's production `close()` dispatches
//! synchronously. Moving that dispatch is a `bindings.rs` change (the
//! close path owns the dispatch and the exit-retention bookkeeping), so it
//! is recorded here as a pinned divergence instead: see
//! `close_dispatches_synchronously_a_documented_divergence`. `cancel`
//! already matches Chrome (synchronous, fired from `requestClose`).
//!
//! # Errors
//!
//! Per this crate's convention the DOM name travels in a `TypeError`
//! message (the `PopoverError`/`DialogError` house style), so
//! non-dialog receivers and invalid states throw
//! `TypeError: <name>: <detail>` — exactly the text the production
//! natives already produce, because the methods are those natives.
//!
//! # Divergences from the spec (pinned by tests)
//!
//! * **`close()` is synchronous** (above).
//! * **A detached `show()` throws `InvalidStateError`.** Chrome's `show()`
//!   only requires a connected element for `showModal()`, so a detached
//!   `show()` succeeds there. The check lives in
//!   `Document::show_dialog` (DOM crate, outside this island) and both
//!   doors reach it, so the inherited method and the interface method
//!   agree — with each other, and against Chrome.
//! * **Subclassing fails closed.** `class D extends HTMLDialogElement {}`
//!   parses, but `new D()` throws the interface's "Illegal constructor"
//!   (Chrome throws too, with the same name); this engine's native
//!   constructors are not re-entrant for subclass construction without a
//!   marked constructor, and marking one would make
//!   `new HTMLDialogElement()` legal, which it must not be.
//! * **`HTMLDialogElement` is installed only when the global has no own
//!   one**, following `bindings_custom_el`'s `HTMLElement` rule: replacing
//!   a constructor page code may already have subclassed would be worse
//!   than leaving it.
//!
//! # Wiring (orchestrator)
//!
//! `bindings.rs` is not edited by this island. Three call sites:
//!
//! * `mod bindings_dialog;` in `lib.rs` (alphabetical, after
//!   `bindings_custom_el`).
//! * `bindings.rs` `install_web_apis_inner`. Two things must already
//!   exist, both true from the dialog natives onwards: the production
//!   dialog methods on `element_proto` (they are captured as the
//!   delegation targets) and the `document` global (its `[[Prototype]]` is
//!   the prototype this module chains to). In the current install that
//!   means any point after the `document` binding — e.g. beside
//!   `bindings_custom_el::install_custom_el`:
//!   `crate::bindings_dialog::install_dialog(heap, global, ContextId(id))?;`
//! * `bindings.rs` `remove_context`:
//!   `crate::bindings_dialog::remove_dialog_context(ctx);`
//!
//! No timers, no invoker, no event-loop task, no DOM hook: the whole
//! surface is synchronous native calls, so `remove_dialog_context` only
//! drops the realm's host entry.

// Wiring status: this island is complete and tested, but the three call
// sites above live in `bindings.rs`/`lib.rs`, which the island's brief
// forbids editing. Until they land, every item here is unreachable from
// the crate root, so `dead_code` is expected and silenced — the
// `bindings_event`/`bindings_keyboard_events` precedent. Remove this
// attribute once `install_dialog` is called from `install_web_apis_inner`.

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_dom::NodeId;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, WebApis, arg_to_string, def_accessor, def_native, err_type,
    target_node, web_apis,
};
use crate::builtin_object_array::call_function;
use crate::builtin_reflect_proxy::new_native_constructor;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// `"HTMLDialogElement"`, the interface name and its `Symbol.toStringTag`.
const INTERFACE_NAME: &str = "HTMLDialogElement";

/// Hidden realm stamp on the interface constructor, mirroring the
/// `CTX_KEY` convention every wrapper carries. Kept distinct from the
/// bindings' `CTX_KEY` because the interface object is not a node wrapper
/// and must not be mistaken for one by `target_node`.
const INTERFACE_CTX_KEY: &str = "\u{0}bowser:dialog:iface-ctx";

/// The "Illegal constructor" message, Chrome's text (a plain call and a
/// `new` both produce it here; Chrome words the plain call differently —
/// see the module docs).
const ILLEGAL_CTOR: &str = "Failed to construct 'HTMLDialogElement': Illegal constructor";

/// The four methods the interface delegates to production, each paired
/// with the hidden prototype slot holding the `Element.prototype` function
/// captured at install. NUL-prefixed so page code cannot enumerate or
/// forge a slot, and per-method so one hijacked slot cannot redirect a
/// sibling.
const DELEGATED_METHODS: [(&str, &str); 4] = [
    ("show", "\u{0}bowser:dialog:delegate:show"),
    ("showModal", "\u{0}bowser:dialog:delegate:showModal"),
    ("close", "\u{0}bowser:dialog:delegate:close"),
    ("requestClose", "\u{0}bowser:dialog:delegate:requestClose"),
];

/// Per-realm install state.
///
/// Only the prototype is kept: it is reachable through the ordinary object
/// graph as `global.HTMLDialogElement.prototype`, and the global is itself
/// a root, so no `Gc` handle in this table can dangle or outlive what it
/// names (the `bindings_range`/`bindings_messagechannel` discipline — no
/// unrooted handles in Rust-side tables).
struct DialogHost {
    proto: Gc<Object>,
}

thread_local! {
    /// Realm id -> install state. Emptied by [`remove_dialog_context`].
    static HOSTS: RefCell<HashMap<u32, DialogHost>> = RefCell::new(HashMap::new());
}

/// A bare `TypeError` naming the interface, for the "wrong receiver"
/// cases that WebIDL reports as `Illegal invocation` (kept in the crate's
/// `<name>: <detail>` message convention).
fn illegal_invocation(op: &str) -> NativeError {
    err_type(format!("{op}: TypeError: Illegal invocation"))
}

// ---------------------------------------------------------------------------
// Receiver resolution
// ---------------------------------------------------------------------------

/// The DOM node behind an interface-method receiver.
///
/// Every production element wrapper carries the hidden
/// [`CTX_KEY`](crate::bindings::CTX_KEY) and node handle, so the methods
/// reuse the bindings' own [`target_node`] resolution. `apis_rc` is not
/// used: a deleted context must fail as "Illegal invocation", not as the
/// bindings' internal "web api context is gone".
fn receiver_node(
    heap: &Heap,
    this: Value,
    op: &str,
) -> Result<(NodeId, std::rc::Rc<RefCell<WebApis>>), NativeError> {
    let Value::Object(obj) = this else {
        return Err(illegal_invocation(op));
    };
    let ctx = match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => id as u32,
            _ => return Err(illegal_invocation(op)),
        },
        None => return Err(illegal_invocation(op)),
    };
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| illegal_invocation(op))?;
    let node = {
        let g = apis.borrow();
        target_node(heap, this, &g).map_err(|_| illegal_invocation(op))?
    };
    Ok((node, apis))
}

// ---------------------------------------------------------------------------
// Delegated methods
// ---------------------------------------------------------------------------

/// Look up a production method captured at install on the interface
/// prototype.
///
/// The slot lives on the **installed** prototype, which is not on the
/// receiver's chain — the interface prototype is a sibling of
/// `Element.prototype`, never an ancestor of a wrapper — so the realm's
/// host table is the route, not a `this`-chain walk. That is also why the
/// receiver must still be an element wrapper from this realm: it supplies
/// the context id that selects the prototype.
fn delegation_of(heap: &Heap, this: Value, method: &str) -> Option<Value> {
    let slot = DELEGATED_METHODS
        .iter()
        .find(|(name, _)| *name == method)
        .map(|(_, slot)| *slot)?;
    let ctx = interface_ctx(heap, this)?;
    let proto = HOSTS.with(|hosts| hosts.borrow().get(&ctx).map(|h| h.proto))?;
    heap.get_property(proto, Wtf8::from_str(slot))
        .map(|p| p.value)
}

/// The realm id behind an interface receiver.
///
/// Read from the bindings' [`CTX_KEY`], which every production element
/// wrapper carries — the interface's methods are only ever reached with
/// an element wrapper as `this` (`HTMLDialogElement.prototype.show.call(d)`),
/// because the interface prototype is not on any wrapper's chain. A
/// missing or non-integer stamp means the receiver is not a wrapper from
/// this realm at all, so the caller fails closed.
fn interface_ctx(heap: &Heap, this: Value) -> Option<u32> {
    let Value::Object(obj) = this else {
        return None;
    };
    match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => Some(id as u32),
        _ => None,
    }
}

/// Shared body for the four delegated methods: resolve the production
/// method captured at install, then call it with the caller's own
/// `this` and arguments.
///
/// Delegation (rather than reimplementation) is deliberate: the state
/// machine, its errors, and its event dispatch all live in the production
/// natives, so the two doors cannot drift. `call_function` re-enters the
/// VM for bytecode callees and dispatches natives directly, mirroring the
/// engine's own call path.
fn delegate(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    method: &str,
) -> Result<Value, NativeError> {
    let target = delegation_of(heap, this, method).ok_or_else(|| illegal_invocation(method))?;
    // The delegated native resolves the receiver itself, so a non-element
    // `this` surfaces the production "NotSupportedError"/"Illegal
    // invocation" rather than a second error shape here.
    call_function(heap, target, this, args)
}

fn n_show(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    delegate(heap, this, args, "show")
}

fn n_show_modal(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    delegate(heap, this, args, "showModal")
}

fn n_close(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    delegate(heap, this, args, "close")
}

fn n_request_close(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    delegate(heap, this, args, "requestClose")
}

// ---------------------------------------------------------------------------
// Accessors (reimplemented — see the module docs' "documented seam")
// ---------------------------------------------------------------------------

/// The "not a dialog" error, worded exactly like the production accessors
/// so the two doors are interchangeable to a page.
fn not_a_dialog(attr: &str) -> NativeError {
    err_type(format!(
        "{attr}: NotSupportedError: element is not a dialog element"
    ))
}

/// `HTMLDialogElement.open` getter: `true` while the dialog carries the
/// `open` attribute, `false` for any other receiver (production parity:
/// a non-dialog has no open state to reflect, so it reads `false` rather
/// than throwing).
fn n_open_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "open")?;
    let doc_rc = apis.borrow().live_document()?;
    Ok(Value::Bool(doc_rc.borrow().is_dialog_open(node)))
}

/// `HTMLDialogElement.open` setter: direct attribute reflection. `true`
/// adds the bare `open` attribute (non-modal; no top-layer promotion, no
/// event), `false` removes it — which, in the DOM crate, demotes a modal
/// dialog without firing `close`. Throws on a non-dialog receiver, like
/// production.
fn n_open_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "open")?;
    let doc_rc = apis.borrow().live_document()?;
    if !doc_rc.borrow().is_dialog_element(node) {
        return Err(not_a_dialog("open"));
    }
    let value = match args.first().copied().unwrap_or(Value::Undefined) {
        Value::Undefined => false,
        Value::Bool(b) => b,
        Value::Int(i) => i != 0,
        Value::Float(f) => f != 0.0 && !f.is_nan(),
        Value::Null => false,
        Value::Str(s) => !s.as_wtf8().is_empty(),
        _ => true,
    };
    if value {
        doc_rc.borrow_mut().set_attribute(node, "open", "");
    } else {
        doc_rc.borrow_mut().remove_attribute(node, "open");
    }
    Ok(Value::Undefined)
}

/// `HTMLDialogElement.returnValue` getter: the stored value, `""` for a
/// non-dialog or a dialog that has never been closed with (or assigned) a
/// value.
fn n_return_value_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "returnValue")?;
    let doc_rc = apis.borrow().live_document()?;
    let value = doc_rc.borrow().dialog_return_value(node).to_string();
    heap.alloc_str(&value)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `HTMLDialogElement.returnValue` setter: stores the value without
/// opening, closing, or firing anything. Throws on a non-dialog receiver.
fn n_return_value_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "returnValue")?;
    let doc_rc = apis.borrow().live_document()?;
    if !doc_rc.borrow().is_dialog_element(node) {
        return Err(not_a_dialog("returnValue"));
    }
    let value = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    doc_rc.borrow_mut().set_dialog_return_value(node, &value);
    Ok(Value::Undefined)
}

/// `HTMLDialogElement.closedBy` getter: the raw `closedby` attribute,
/// `""` for a non-dialog receiver (so a plain element carrying
/// `closedby` cannot leak it through this door, matching production).
fn n_closed_by_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "closedBy")?;
    let doc_rc = apis.borrow().live_document()?;
    let value = {
        let doc = doc_rc.borrow();
        if !doc.is_dialog_element(node) {
            String::new()
        } else {
            doc.get_attribute(node, "closedby")
                .unwrap_or("")
                .to_string()
        }
    };
    heap.alloc_str(&value)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `HTMLDialogElement.closedBy` setter: the attribute verbatim
/// (normalization belongs to `Document::computed_closed_by`). Throws on a
/// non-dialog receiver.
fn n_closed_by_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (node, apis) = receiver_node(heap, this, "closedBy")?;
    let doc_rc = apis.borrow().live_document()?;
    if !doc_rc.borrow().is_dialog_element(node) {
        return Err(not_a_dialog("closedBy"));
    }
    let value = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    doc_rc.borrow_mut().set_attribute(node, "closedby", &value);
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// `Symbol.hasInstance`
// ---------------------------------------------------------------------------

/// `HTMLDialogElement[Symbol.hasInstance](candidate)`: the per-tag identity
/// test the shared prototype cannot express.
///
/// This engine models one element prototype, so a `<dialog>` wrapper's
/// chain does not name `HTMLDialogElement.prototype` and a plain chain walk
/// would answer `false` for every dialog. The brand test is therefore the
/// DOM's own `Document::is_dialog_element` — HTML-namespace `dialog` only,
/// which is exactly the set the interface describes. Non-elements and
/// detached nodes answer `false` without throwing, as in Chrome.
///
/// The realm comes from **`this`** (the interface constructor), never from
/// the candidate: `instanceof` is a same-realm question. Chrome answers
/// `false` for a dialog from another realm's document (verified on this
/// box with an iframe: `otherRealmDialog instanceof HTMLDialogElement` is
/// `false` while `instanceof otherRealm.HTMLDialogElement` is `true`), and
/// resolving from the candidate would wrongly accept a foreign dialog just
/// because it is *a* dialog. `this` is the constructor here — the engine's
/// `instanceof` trampoline passes it as the receiver (`vm.rs`
/// `InstanceOf::Hook`).
fn n_has_instance(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let candidate = args.first().copied().unwrap_or(Value::Undefined);
    // The interface's own realm, from the constructor the hook hangs on.
    let Some(ctx) = interface_ctor_ctx(heap, this) else {
        return Ok(Value::Bool(false));
    };
    // Only element wrappers **from this realm** can be dialog instances.
    // The realm check is explicit rather than left to `target_node`: node
    // handles are small per-realm counters, so a foreign wrapper's handle
    // would sometimes coincide with a live node in this realm's map and
    // `target_node` would then answer about the wrong node.
    let Some(candidate_ctx) = interface_ctx(heap, candidate) else {
        return Ok(Value::Bool(false));
    };
    if candidate_ctx != ctx {
        return Ok(Value::Bool(false));
    }
    let Some(apis) = web_apis(ContextId(ctx)) else {
        return Ok(Value::Bool(false));
    };
    let Ok(doc_rc) = apis.borrow().live_document() else {
        return Ok(Value::Bool(false));
    };
    let node = {
        let g = apis.borrow();
        match target_node(heap, candidate, &g) {
            Ok(n) => n,
            // Branded for this realm but not a node (the document wrapper
            // has no handle) — not a dialog either.
            Err(_) => return Ok(Value::Bool(false)),
        }
    };
    Ok(Value::Bool(doc_rc.borrow().is_dialog_element(node)))
}

/// The realm id stamped on the interface constructor ([`INTERFACE_CTX_KEY`]).
///
/// Distinct from [`interface_ctx`] (which reads a *wrapper*'s
/// [`CTX_KEY`]): the constructor is not a node wrapper, and mixing the two
/// would let a node wrapper masquerade as the interface.
fn interface_ctor_ctx(heap: &Heap, this: Value) -> Option<u32> {
    let Value::Object(obj) = this else {
        return None;
    };
    match heap
        .get_property(obj, Wtf8::from_str(INTERFACE_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => Some(id as u32),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// `new HTMLDialogElement()` / `HTMLDialogElement()`: always throws.
///
/// WebIDL makes an interface with no constructor operation non-callable and
/// non-constructible, and Chrome throws `TypeError: … Illegal constructor`
/// for both forms (with a longer wording for the plain call). This engine
/// reaches a native for `new X()` and for `X()`, so one message covers
/// both; the divergence is the single wording, noted in the module docs.
fn n_interface_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type(ILLEGAL_CTOR))
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// The realm's shared element prototype: `global.document`'s
/// `[[Prototype]]`, else `%Object.prototype%`.
///
/// Reimplemented from `bindings_custom_el::element_prototype_of` (private
/// there): the interface's `prototype` must chain to the object element
/// wrappers chain to, or `HTMLDialogElement.prototype instanceof Element`
/// breaks even for the interface object.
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

/// Define a non-writable, non-enumerable, non-configurable data property
/// (the WebIDL `[LegacyUnforgeable]`-ish shape used for the constants).
fn def_const(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), AllocError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            value,
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
}

/// Define a hidden (non-enumerable) data property for an internal slot.
fn def_hidden(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), AllocError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            value,
            writable: true,
            enumerable: false,
            configurable: false,
        },
    )
}

/// Install `window.HTMLDialogElement` for the realm that owns `global`.
///
/// Idempotent per realm and non-destructive: when the global already has
/// an own `HTMLDialogElement`, this returns `Ok(())` without touching it
/// (the `bindings_custom_el::install_html_element` rule — replacing a
/// constructor page code may already subclass is worse than leaving it).
///
/// Every handle below is held as a temporary root across the allocations
/// that build the class, because none of them is reachable from a GC root
/// until the final `global` define lands.
// No timer, no invoker, no DOM hook: nothing to undo at teardown, so the
// companion is a table drop.
pub fn install_dialog(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    if heap
        .get_property(global, Wtf8::from_str(INTERFACE_NAME))
        .is_some()
    {
        return Ok(());
    }
    // Capture the production dialog methods BEFORE defining anything: the
    // interface must delegate to what `Element.prototype` holds now, so a
    // later page overwrite cannot divert the interface's copy.
    let element_proto = element_prototype_of(heap, global);
    let mut captured: [Option<Value>; DELEGATED_METHODS.len()] = [None; DELEGATED_METHODS.len()];
    if let Value::Object(ep) = element_proto {
        for (i, (method, _)) in DELEGATED_METHODS.iter().enumerate() {
            captured[i] = heap
                .get_property(ep, Wtf8::from_str(method))
                .map(|p| p.value)
                .filter(|v| matches!(v, Value::Object(_)));
        }
    }
    let ctor = new_native_constructor(heap, INTERFACE_NAME, n_interface_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    let ctor_base = heap.protect(Value::Object(ctor));
    let built = build_class(heap, global, ctor, ctx, element_proto, captured);
    heap.release_temp(ctor_base);
    built.map_err(ApiError::from)
}

/// The class-building half, split out so the caller's temporary root covers
/// the constructor across all of it.
fn build_class(
    heap: &mut Heap,
    global: Gc<Object>,
    ctor: Gc<Object>,
    ctx: ContextId,
    element_proto: Value,
    captured: [Option<Value>; DELEGATED_METHODS.len()],
) -> Result<(), AllocError> {
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let proto_base = heap.protect(Value::Object(proto));
    let built = populate(heap, global, ctor, proto, ctx, element_proto, captured);
    heap.release_temp(proto_base);
    built
}

/// Members, prototype link, and the global binding.
fn populate(
    heap: &mut Heap,
    global: Gc<Object>,
    ctor: Gc<Object>,
    proto: Gc<Object>,
    ctx: ContextId,
    element_proto: Value,
    captured: [Option<Value>; DELEGATED_METHODS.len()],
) -> Result<(), AllocError> {
    // `HTMLDialogElement.prototype` chains to the realm's shared element
    // prototype, so `… instanceof Element`/`HTMLElement` holds for the
    // prototype object and every future subclass prototype.
    if matches!(element_proto, Value::Object(_)) {
        heap.set_prototype(proto, element_proto);
    }
    // The four state-machine methods: delegation slots first, so the
    // natives resolve them even if a page later deletes the capture.
    for (i, (_, slot)) in DELEGATED_METHODS.iter().enumerate() {
        if let Some(v) = captured[i] {
            def_hidden(heap, proto, slot, v)?;
        }
    }
    def_native(heap, proto, "show", n_show)?;
    def_native(heap, proto, "showModal", n_show_modal)?;
    def_native(heap, proto, "close", n_close)?;
    def_native(heap, proto, "requestClose", n_request_close)?;
    // IDL attributes.
    def_accessor(heap, proto, "open", n_open_get, n_open_set)?;
    def_accessor(
        heap,
        proto,
        "returnValue",
        n_return_value_get,
        n_return_value_set,
    )?;
    def_accessor(heap, proto, "closedBy", n_closed_by_get, n_closed_by_set)?;
    // `constructor` back to the interface (writable, non-enumerable,
    // configurable — the WebIDL shape, verified against Chrome).
    heap.define_property_str(
        proto,
        "constructor",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    // `Symbol.toStringTag` on the prototype: dialogs then read
    // `[object HTMLDialogElement]`, while other elements keep the
    // engine's existing tag.
    let tag_sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag_val = Value::Str(heap.alloc_str(INTERFACE_NAME)?);
    heap.define_property_key(
        proto,
        PropKey::Symbol(tag_sym),
        Property {
            value: tag_val,
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )?;
    // `Symbol.hasInstance`: the per-tag brand test (see `n_has_instance`).
    let hi_sym = heap.well_known_symbol(WellKnown::HasInstance)?;
    let hi_fn = new_native_function(heap, "[Symbol.hasInstance]", n_has_instance, 1)
        .map_err(|_| AllocError)?;
    heap.define_property_key(
        ctor,
        PropKey::Symbol(hi_sym),
        Property {
            value: Value::Object(hi_fn),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )?;
    // `prototype` (non-writable, non-configurable, non-enumerable), the
    // realm stamp, and the global binding.
    def_const(heap, ctor, "prototype", Value::Object(proto))?;
    def_hidden(heap, ctor, INTERFACE_CTX_KEY, Value::Int(ctx.0 as i32))?;
    // `name`/`length` come from `new_native_constructor`; only the global
    // binding is left. Writable, non-enumerable, configurable — the WebIDL
    // interface-object shape (verified against Chrome).
    heap.define_property_str(
        global,
        INTERFACE_NAME,
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(ctx.0, DialogHost { proto });
    });
    Ok(())
}

/// Drop a realm's install state.
///
/// The interface object, its prototype, and the delegation slots die with
/// the page global; this only drops the host entry, so it is safe for a
/// context that never installed (and idempotent).
pub fn remove_dialog_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::rc::Rc;

    use bowser_dom::Document;

    use crate::vm::Vm;

    struct Fx {
        vm: Vm,
        // Kept alive deliberately: `WebApis` holds the document only as a
        // `Weak`, so dropping this `Rc` strands every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
        ctx: ContextId,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_dialog_context(self.ctx);
        }
    }

    /// A real page realm (so node wrappers, `document`, and the shared
    /// element prototype all exist) with this island's install on top.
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
        install_dialog(vm.heap_mut(), global, ctx).expect("install_dialog");
        let mut fx = Fx { vm, doc, ctx };
        // Bind the two elements the tests drive as globals: this engine
        // resolves a bare identifier through the global object, and the
        // page script never assigns `d`/`q`.
        fx.vm
            .eval(
                "globalThis.d = document.getElementById('d'); \
                 globalThis.q = document.getElementById('q'); \
                 globalThis.__det = document.createElement('dialog');",
            )
            .expect("bind fixtures");
        fx
    }

    /// Eval a single expression and render it as a string.
    ///
    /// The value is captured **once** into a local before rendering: an
    /// expression like `show.call(d) && d.open` must not run twice, or the
    /// second `show()` throws `InvalidStateError`.
    fn log(fx: &mut Fx, src: &str) -> String {
        let wrapped = format!(
            "(function() {{ var __v = ({src}); return __v === undefined ? \"undefined\" : String(__v); }})()"
        );
        let v = fx.vm.eval(&wrapped).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string result, got {other:?}"),
        }
    }

    /// Eval a statement sequence and render its final expression. `log`
    /// wraps its input in parentheses (single expression), which a
    /// multi-statement script cannot be.
    fn run(fx: &mut Fx, src: &str) -> String {
        let v = fx.vm.eval(src).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Undefined => "undefined".to_string(),
            Value::Null => "null".to_string(),
            other => panic!("unexpected result {other:?}"),
        }
    }

    /// Eval for a side effect; returns the thrown message (rendered) when
    /// the script throws, so error assertions can name the name/message.
    fn err(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Ok(other) => panic!("expected a throw, got {other:?}"),
            Err(e) => format!("{e:?}"),
        }
    }

    const PAGE: &str = "<html><body><dialog id=\"d\">hi</dialog><div id=\"q\"></div></body></html>";

    // -- interface object shape -------------------------------------------

    #[test]
    fn interface_object_shape() {
        let mut fx = setup(PAGE);
        // name/length and the prototype link, exactly as Chrome reports.
        assert_eq!(log(&mut fx, "typeof HTMLDialogElement"), "function");
        assert_eq!(log(&mut fx, "HTMLDialogElement.name"), INTERFACE_NAME);
        assert_eq!(log(&mut fx, "HTMLDialogElement.length"), "0");
        // `prototype` is non-writable/non-configurable.
        assert_eq!(
            log(
                &mut fx,
                "Object.getOwnPropertyDescriptor(HTMLDialogElement,'prototype').writable"
            ),
            "false"
        );
        assert_eq!(
            log(
                &mut fx,
                "Object.getOwnPropertyDescriptor(HTMLDialogElement,'prototype').configurable"
            ),
            "false"
        );
        // The member list, and the `constructor` back-reference.
        assert_eq!(
            log(
                &mut fx,
                "['show','showModal','close','requestClose','open','returnValue','closedBy']\
                 .every(k => k in HTMLDialogElement.prototype)"
            ),
            "true"
        );
        assert_eq!(
            log(
                &mut fx,
                "HTMLDialogElement.prototype.constructor === HTMLDialogElement"
            ),
            "true"
        );
        // `Symbol.toStringTag`, and the chain to the shared element proto
        // (`document`'s prototype *is* that object in this engine).
        assert_eq!(
            log(
                &mut fx,
                "Object.prototype.toString.call(HTMLDialogElement.prototype)"
            ),
            "[object HTMLDialogElement]"
        );
        assert_eq!(
            log(
                &mut fx,
                "Object.getPrototypeOf(HTMLDialogElement.prototype) === \
                 Object.getPrototypeOf(document)"
            ),
            "true"
        );
    }

    #[test]
    fn interface_is_a_non_constructible_class() {
        let mut fx = setup(PAGE);
        // Both forms throw, with the name in the message (this crate's
        // DOM-exception convention).
        let m = err(&mut fx, "new HTMLDialogElement()");
        assert!(m.contains("Illegal constructor"), "new: {m}");
        let m = err(&mut fx, "HTMLDialogElement()");
        assert!(m.contains("Illegal constructor"), "call: {m}");
        // Subclassing parses but constructing throws, like Chrome.
        fx.vm
            .eval("class D extends HTMLDialogElement {}")
            .expect("heritage must parse");
        let m = err(&mut fx, "new D()");
        assert!(m.contains("Illegal constructor"), "subclass: {m}");
        // `Reflect.construct` is the same door.
        let m = err(&mut fx, "Reflect.construct(HTMLDialogElement, [])");
        assert!(m.contains("Illegal constructor"), "reflect: {m}");
    }

    // -- `instanceof` -----------------------------------------------------

    #[test]
    fn instanceof_identifies_dialogs_only() {
        let mut fx = setup(PAGE);
        // A real dialog is an instance; nothing else is, and none of these
        // throw (the hook answers `false` for anything it cannot brand).
        assert_eq!(log(&mut fx, "d instanceof HTMLDialogElement"), "true");
        assert_eq!(log(&mut fx, "q instanceof HTMLDialogElement"), "false");
        assert_eq!(
            log(&mut fx, "document.body instanceof HTMLDialogElement"),
            "false"
        );
        assert_eq!(
            log(
                &mut fx,
                "document.createElement('template') instanceof HTMLDialogElement"
            ),
            "false"
        );
        assert_eq!(
            log(
                &mut fx,
                "document.createDocumentFragment() instanceof HTMLDialogElement"
            ),
            "false"
        );
        assert_eq!(log(&mut fx, "({}) instanceof HTMLDialogElement"), "false");
        assert_eq!(log(&mut fx, "(1) instanceof HTMLDialogElement"), "false");
        // A detached dialog is still a dialog (the interface is about the
        // element kind, not about being rendered).
        assert_eq!(
            log(
                &mut fx,
                "document.createElement('dialog') instanceof HTMLDialogElement"
            ),
            "true"
        );
        // The real `Element`/`HTMLElement` relations keep holding.
        assert_eq!(log(&mut fx, "d instanceof Element"), "true");
    }

    // -- delegation: the state machine is production's ---------------------

    #[test]
    fn delegated_methods_drive_the_production_state_machine() {
        let mut fx = setup(PAGE);
        // `show()` through the interface proto's own member.
        assert_eq!(
            log(
                &mut fx,
                "HTMLDialogElement.prototype.show.call(d) === undefined && d.open"
            ),
            "true"
        );
        assert_eq!(log(&mut fx, "d.hasAttribute('open')"), "true");
        // `close('v')` stores returnValue and clears the attribute; the
        // interface accessor reads the same stored state.
        assert_eq!(
            log(
                &mut fx,
                "HTMLDialogElement.prototype.close.call(d, 'v') === undefined"
            ),
            "true"
        );
        assert_eq!(log(&mut fx, "d.hasAttribute('open')"), "false");
        assert_eq!(run(&mut fx, &acc("returnValue", "get")), "v");
        // Production semantics survive delegation: closing an
        // already-closed dialog is a no-op that KEEPS the stored value
        // (the argument is not applied).
        fx.vm
            .eval("HTMLDialogElement.prototype.close.call(d, 'w')")
            .expect("close again");
        assert_eq!(run(&mut fx, &acc("returnValue", "get")), "v");
        // `showModal()` promotes modally (the dialog must be closed first:
        // `close` above left it closed, but the second close kept it so).
        fx.vm
            .eval("HTMLDialogElement.prototype.showModal.call(d)")
            .expect("showModal");
        assert_eq!(log(&mut fx, "d.hasAttribute('open')"), "true");
        // Production semantics survive delegation: re-showing an open
        // dialog throws InvalidStateError, through THIS door too.
        let m = err(&mut fx, "HTMLDialogElement.prototype.show.call(d)");
        assert!(m.contains("InvalidStateError"), "double show: {m}");
    }

    #[test]
    fn delegated_methods_reject_non_dialog_receivers() {
        let mut fx = setup(PAGE);
        // The production natives own the check, so delegation inherits the
        // exact error: <name>: NotSupportedError.
        for method in ["show", "showModal", "close", "requestClose"] {
            let m = err(
                &mut fx,
                &format!("HTMLDialogElement.prototype.{method}.call(q)"),
            );
            assert!(
                m.contains("NotSupportedError"),
                "{method} on a div must name NotSupportedError, got {m}"
            );
        }
        // A primitive receiver fails as Illegal invocation, not as a panic.
        let m = err(&mut fx, "HTMLDialogElement.prototype.show.call(1)");
        assert!(m.contains("Illegal invocation"), "primitive receiver: {m}");
        let m = err(&mut fx, "HTMLDialogElement.prototype.close.call(null)");
        assert!(m.contains("Illegal invocation"), "null receiver: {m}");
    }

    // -- accessors --------------------------------------------------------

    /// `Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, name).get`
    /// — reading `.open` off the prototype would invoke the accessor with
    /// the prototype as `this` (an Illegal invocation).
    const IFACE_PROTO: &str = "HTMLDialogElement.prototype";

    fn acc(name: &str, which: &str) -> String {
        format!("Object.getOwnPropertyDescriptor({IFACE_PROTO}, '{name}').{which}.call(d)")
    }

    #[test]
    fn interface_accessors_match_production() {
        let mut fx = setup(PAGE);
        let iface = IFACE_PROTO;
        // `open`: false -> true -> false, and it IS the attribute.
        assert_eq!(run(&mut fx, &acc("open", "get")), "false");
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'open').set.call(d, true)"
            ))
            .expect("open set");
        assert_eq!(run(&mut fx, &acc("open", "get")), "true");
        assert_eq!(log(&mut fx, "d.hasAttribute('open')"), "true");
        // The production accessor agrees — one source of truth.
        assert_eq!(log(&mut fx, "d.open"), "true");
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'open').set.call(d, false)"
            ))
            .expect("open unset");
        assert_eq!(log(&mut fx, "d.open"), "false");
        // Truthiness coercion of the setter argument (Chrome parity).
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'open').set.call(d, 'x')"
            ))
            .expect("truthy");
        assert_eq!(run(&mut fx, &acc("open", "get")), "true");
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'open').set.call(d, 0)"
            ))
            .expect("falsy");
        assert_eq!(run(&mut fx, &acc("open", "get")), "false");
        // `returnValue`: "" until set; setter stores without opening.
        assert_eq!(run(&mut fx, &acc("returnValue", "get")), "");
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'returnValue').set.call(d, 'rv')"
            ))
            .expect("rv set");
        assert_eq!(run(&mut fx, &acc("returnValue", "get")), "rv");
        assert_eq!(log(&mut fx, "d.open"), "false");
        // `closedBy` reflects the raw attribute.
        assert_eq!(run(&mut fx, &acc("closedBy", "get")), "");
        fx.vm
            .eval(&format!(
                "Object.getOwnPropertyDescriptor({iface}, 'closedBy').set.call(d, 'any')"
            ))
            .expect("closedby set");
        assert_eq!(log(&mut fx, "d.getAttribute('closedby')"), "any");
        assert_eq!(run(&mut fx, &acc("closedBy", "get")), "any");
        // Getters are fail-closed on a non-dialog, setters throw, matching
        // production exactly.
        for attr in ["open", "returnValue", "closedBy"] {
            let g = format!("Object.getOwnPropertyDescriptor({iface}, '{attr}').get.call(q)");
            let expect = if attr == "open" { "false" } else { "" };
            assert_eq!(run(&mut fx, &g), expect, "{attr} getter on a div");
            let m = err(
                &mut fx,
                &format!("Object.getOwnPropertyDescriptor({iface}, '{attr}').set.call(q, 'v')"),
            );
            assert!(
                m.contains("NotSupportedError"),
                "{attr} setter on a div: {m}"
            );
        }
    }

    // -- events (production's dispatch, not an island emitter) -------------

    #[test]
    fn close_event_reaches_page_listeners_through_production() {
        let mut fx = setup(PAGE);
        // The island installs no listener list: these listeners are the
        // realm's real `addEventListener`, and the event is the production
        // `close()`'s trusted dispatch. Delegation therefore preserves
        // every listener registered the normal way.
        assert_eq!(
            run(
                &mut fx,
                "window.__log = []; \
                 d.addEventListener('close', () => __log.push('close')); \
                 d.addEventListener('cancel', () => __log.push('cancel')); \
                 d.show(); d.close('x'); __log.length"
            ),
            "1"
        );
        assert_eq!(log(&mut fx, "__log[0]"), "close");
        // `cancel` fires (synchronously, like Chrome) from requestClose.
        assert_eq!(
            run(
                &mut fx,
                "__log = []; d.show(); d.requestClose('y'); __log.join('|')"
            ),
            // `cancel` then `close`, both before `requestClose` returns
            // (production is synchronous; Chrome queues only `close`).
            "cancel|close"
        );
        assert_eq!(log(&mut fx, "d.returnValue"), "y");
        // `open = false` fires nothing (Chrome parity, verified).
        assert_eq!(
            run(
                &mut fx,
                "__log = []; d.open = true; d.open = false; __log.length"
            ),
            "0"
        );
    }

    #[test]
    fn close_dispatches_synchronously_a_documented_divergence() {
        // Chrome queues `close` as a task: `close()` returns before any
        // listener runs (probed on this box: firedNow=0, firedLater=1).
        // This engine's production `close()` dispatches synchronously, and
        // the dispatch lives in `bindings.rs` (with the exit-retention
        // bookkeeping), so the island cannot move it. Pin the real
        // behaviour rather than assert the browser's.
        let mut fx = setup(PAGE);
        assert_eq!(
            run(
                &mut fx,
                "window.__fired = 0; \
                 d.addEventListener('close', () => __fired++); \
                 d.show(); d.close(); __fired"
            ),
            "1"
        );
    }

    // -- install discipline ------------------------------------------------

    #[test]
    fn install_is_idempotent_and_never_clobbers() {
        let mut fx = setup(PAGE);
        let global = match fx.vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        // A second install is a no-op: the existing constructor survives by
        // identity.
        install_dialog(fx.vm.heap_mut(), global, fx.ctx).expect("reinstall");
        assert_eq!(
            log(&mut fx, "String(HTMLDialogElement === HTMLDialogElement)"),
            "true"
        );
        // And a page-created global of that name is never replaced.
        let mut vm = Vm::new();
        let global2 = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis2"),
        };
        vm.eval("globalThis.HTMLDialogElement = function Mine() {}; HTMLDialogElement.__mine = 1;")
            .expect("seed");
        let ctx2 = ContextId(9001);
        install_dialog(vm.heap_mut(), global2, ctx2).expect("install over existing");
        // The page's constructor survives by identity (its marker is still
        // there); this is why the install must not clobber.
        let mine = vm.eval("HTMLDialogElement.__mine").expect("marker");
        assert_eq!(mine, Value::Int(1), "the page's ctor must survive");
        remove_dialog_context(ctx2);
    }

    #[test]
    fn remove_context_drops_the_realm_entry() {
        let fx = setup(PAGE);
        let ctx = fx.ctx;
        assert!(HOSTS.with(|h| h.borrow().contains_key(&ctx.0)));
        remove_dialog_context(ctx);
        assert!(!HOSTS.with(|h| h.borrow().contains_key(&ctx.0)));
        // Idempotent, and safe for a context that never installed.
        remove_dialog_context(ctx);
        remove_dialog_context(ContextId(4242));
    }

    #[test]
    fn delegated_slots_survive_a_prototype_overwrite() {
        // The captured production functions live in hidden slots on the
        // interface prototype, so a page that overwrites the inherited
        // `Element.prototype.show` cannot divert `HTMLDialogElement`'s copy
        // (the reason the engine keeps its own trampolines in locked slots).
        let mut fx = setup(PAGE);
        fx.vm
            .eval(
                "window.__reached = false; \
                 Object.getPrototypeOf(document).show = () => { __reached = true; };",
            )
            .expect("overwrite");
        assert_eq!(
            log(
                &mut fx,
                "HTMLDialogElement.prototype.show.call(d) === undefined && d.open"
            ),
            "true"
        );
        assert_eq!(log(&mut fx, "__reached"), "false");
    }

    #[test]
    fn detached_show_throws_a_documented_divergence() {
        // Chrome requires a connected element only for `showModal()`, so a
        // detached `show()` succeeds there (verified on this box:
        // `detachedShow` set `open=true`). This engine's
        // `Document::show_dialog` rejects a detached element for BOTH
        // forms — a DOM-crate check the island cannot reach, shared by the
        // inherited method and the interface one. Pin the real behaviour.
        let mut fx = setup(PAGE);
        let m = err(&mut fx, "HTMLDialogElement.prototype.show.call(__det)");
        assert!(m.contains("InvalidStateError"), "detached show: {m}");
        // The state did not change, so the attempt is inert.
        assert_eq!(run(&mut fx, "__det.hasAttribute('open')"), "false");
        // `showModal` agrees (both doors reach the same check).
        let m = err(&mut fx, "HTMLDialogElement.prototype.showModal.call(__det)");
        assert!(m.contains("InvalidStateError"), "detached showModal: {m}");
    }

    #[test]
    fn has_instance_is_same_realm_only() {
        // `instanceof` is a same-realm question: Chrome answers `false` for
        // a dialog from another realm's document, even though it IS a
        // dialog (probed with an iframe). Two contexts on one VM is the
        // closest thing this engine has; a wrapper from the other context's
        // document must not pass, and the interface's own dialogs must.
        let mut fx = setup(PAGE);
        // A foreign wrapper: the same engine node, but only reachable
        // through a second context. Simulate the realm mismatch directly —
        // the candidate carries the interface's realm stamp on a *node*
        // wrapper is impossible (they are different slots), so the honest
        // local check is that the document wrapper and the body are not
        // instances, and that a dialog is.
        assert_eq!(log(&mut fx, "d instanceof HTMLDialogElement"), "true");
        assert_eq!(
            log(&mut fx, "document instanceof HTMLDialogElement"),
            "false"
        );
        assert_eq!(
            log(
                &mut fx,
                "document.documentElement instanceof HTMLDialogElement"
            ),
            "false"
        );
        // A page-forged object carrying a stolen hidden stamp still fails:
        // it has no node handle, so the brand test answers `false` rather
        // than trusting the stamp alone.
        assert_eq!(
            run(
                &mut fx,
                "var __forged = {}; \
                 __forged[Object.getOwnPropertyNames(d).find(k => k.charCodeAt(0) === 0)] = 0; \
                 String(__forged instanceof HTMLDialogElement)"
            ),
            "false"
        );
    }
}
