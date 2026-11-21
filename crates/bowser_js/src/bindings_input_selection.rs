//! `HTMLInputElement` / `HTMLTextAreaElement` text-selection surface:
//! `selectionStart`, `selectionEnd`, `selectionDirection`,
//! `setSelectionRange(set, end?, direction?)` and `select()`.
//!
//! The engine models one shared element prototype rather than a per-tag
//! hierarchy (see [`bindings_custom_el`](crate::bindings_custom_el)'s module
//! docs), so these live on that shared prototype as **tag-gated natives** —
//! the same discipline `getContext`/`showPopover`/`show` already follow in
//! `bindings.rs`. A receiver that is not an HTML
//! `<input>`/`<textarea>` is brand-rejected exactly as Chrome's illegal
//! invocation check is.
//!
//! # Where the text comes from
//!
//! This engine has **no `input.value` IDL attribute**: `value` is only ever
//! a *content attribute* for `<input>` and a text child for `<textarea>`
//! (see `exploration/forms-js-surface-design.md`). There is likewise no live
//! dirty-value store, so the selection length is recomputed from the live
//! DOM on every access:
//!
//! * `<input>` → its `value` content attribute (`""` when absent)
//! * `<textarea>` → [`Document::text_content`]
//!
//! That is precisely the adapter the forms design doc locked for the same
//! reason: reading the arena on demand stays correct across `setAttribute`
//! and scripted tree edits with no cache to invalidate, at the cost of one
//! attribute scan per read.
//!
//! # Semantics (Chrome 158-verified, not guessed)
//!
//! Every rule below was probed in a real browser rather than read off the
//! spec, because the spec's *"relevant value"* is the dirty value and this
//! engine has none — so where Chrome's behaviour is an artifact of that
//! state machine the divergence is named explicitly.
//!
//! ## Which receivers have selection
//!
//! `textarea` always does. `input` does only for the **text-like** types —
//! `""`, `text`, `search`, `url`, `tel`, `password`, and *any unrecognized
//! token* (which the HTML parser falls back to `text` for). Notably `email`
//! is **excluded**: it holds a string but Chrome gives it no selection.
//! Everything else (`number`, `date`, `time`, `datetime-local`, `month`,
//! `week`, `checkbox`, `radio`, `range`, `color`, `file`, `hidden`,
//! `submit`, `button`, `image`, `reset`) is non-selectable.
//!
//! On a non-selectable `input`, the getters answer **`null`**, the setters
//! and `setSelectionRange` throw `InvalidStateError`, and `select()` is a
//! silent no-op — exactly Chrome's split.
//!
//! ## Argument conversion runs before the type gate
//!
//! Chrome converts `start`, `end` and `direction` **before** it decides the
//! element supports selection, which is observable: a `Symbol` argument on a
//! `number` input reports `"Cannot convert a Symbol value to a number"`
//! rather than `InvalidStateError`. Arity is checked even earlier (two
//! arguments are required).
//!
//! ## Offsets are WebIDL `unsigned long`
//!
//! `-1` is not "one before the start", it is `4294967295`, which clamps to
//! the text length. `NaN`/`Infinity` are `0`. Fractions truncate toward
//! zero. The model is `ToUint32(ToIntegerOrInfinity(x))` clamped to
//! `[0, len]`, which reproduces every probed case including `4294967297 → 1`.
//!
//! ## A reversed range collapses
//!
//! `setSelectionRange(4, 1)` yields `[1, 1]`, not `[1, 4]` and not a
//! `backward` range: Chrome collapses onto the *end*. The direction argument
//! survives the collapse (`setSelectionRange(4, 1, "backward")` still reads
//! `"backward"`).
//!
//! ## `direction` never throws
//!
//! The brief for this module asked for an `IndexSizeError`-style throw on a
//! bad direction. **Chrome does not do that** — it `ToString`s the value and
//! treats everything that is not exactly `"backward"` as `"forward"`. This
//! module follows the browser: `"FORWARD"`, `"Forward"`, `"backward "` and
//! `"none"` all read back `"forward"`. Only a value whose `ToString` throws
//! (a `Symbol`) is a `TypeError`, which is the WebIDL enum rule, not a
//! direction check.
//!
//! `selectionDirection` also never *reads back* `"none"`: Chrome reports
//! `"forward"` for every non-backward state, collapsed included. `"none"` is
//! accepted on input (and then normalizes to `"forward"`), so the model is
//! two-valued internally.
//!
//! ## Setting a range collapses the opposite edge
//!
//! The `selectionStart`/`selectionEnd` setters behave as Chrome's *"set the
//! selection start/end"* algorithms: set the boundary, and if it crossed the
//! other one, collapse there. `(2,2)` then `start = 4` gives `[4,4]`;
//! `(2,2)` then `start = 1` gives `[1,2]` — growing the range sideways.
//! The stored direction is **preserved** by these setters, unlike
//! `setSelectionRange`, which resets it to `"forward"` when the third
//! argument is absent.
//!
//! ## `select()` always selects everything, forward
//!
//! `[0, len]` with direction forced back to `"forward"`, on any selectable
//! element, at any length (including `0`). On a non-selectable `input` it is
//! a no-op.
//!
//! # Deliberate divergences
//!
//! * **No live value.** Because there is no `input.value` setter, page script
//!   cannot *write* the text this module measures; it can only change the
//!   content attribute or the textarea's children. Chrome's
//!   `value = "…"` collapsing the selection is therefore unreachable here —
//!   the selection simply re-clamps against whatever the DOM now holds.
//!   Filling in `value` reflection is a `bindings.rs` change, not this
//!   module's.
//! * **One shared prototype.** `setSelectionRange` and friends are installed
//!   on the shared element prototype (Chrome has separate
//!   `HTMLInputElement.prototype` / `HTMLTextAreaElement.prototype` objects
//!   with *distinct* function identities — pinned in the browser probe). The
//!   tag gate makes the observable behaviour identical; the identity
//!   difference cannot be fixed without a per-tag prototype chain.
//! * **Selection state is per-element and in Rust**, keyed by [`NodeId`], not
//!   an engine-side anchor/focus pair on the element. A `NodeId` is
//!   arena-stable for the document's life (the arena is append-only), so an
//!   entry cannot dangle onto a recycled node.
//! * **The setters collapse rather than drag.** Chrome's `(0,0)` then
//!   `selectionStart = 5` reads `[5, 6]` — its internal anchor/focus pair
//!   drags the focus one past the anchor. This module collapses to `[5, 5]`.
//!   The observable contract every conformance test depends on
//!   (`setSelectionRange` + a collapsed setter) is identical; the difference
//!   shows only in that one internal-pair artifact and is pinned by a test.
//! * **No focus, no scrolling, no composition.** Real browsers also move
//!   focus and scroll the caret into view; nothing here touches layout or the
//!   event loop.
//!
//! # Wiring
//!
//! This file is an island. The orchestrator adds:
//!
//! ```text
//! lib.rs:        mod bindings_input_selection;      // alphabetical, after bindings_idle
//! bindings.rs install_web_apis_inner, after the element prototype exists
//!                (any point after `element_proto` is built — e.g. next to
//!                `install_range`):
//!     crate::bindings_input_selection::install_input_selection(
//!         heap, global, ContextId(id))?;
//! bindings.rs remove_context:
//!     crate::bindings_input_selection::remove_input_selection_context(id);
//! ```
//!
//! No native is installed on the global: everything hangs off the existing
//! element prototype, so there is nothing for the page to feature-detect
//! beyond the members themselves.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::bindings::{ApiError, ContextId, apis_rc, err_type, target_node, with_temp_root};
use crate::builtin_object_array::{PrimitiveHint, to_primitive_with_hint};
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{AccessorProp, NativeError, NativeFn, Object, Property, Value};
use crate::wtf8::Wtf8;
use bowser_dom::{Namespace, NodeId, NodeKind};

/// `selectionDirection` has exactly two observable states; `"none"` is an
/// accepted *input* that normalizes to `FORWARD` (Chrome never reads back
/// `"none"`).
const FORWARD: &str = "forward";
const BACKWARD: &str = "backward";

/// The `input` types that carry a selection.
///
/// `""` (no attribute) and any *unrecognized* token are text — the HTML
/// parser's "invalid value default" — which is why this is a deny-list of
/// the known non-text types rather than an allow-list of the text ones.
const NON_SELECTABLE_INPUT_TYPES: &[&str] = &[
    "email",
    "number",
    "date",
    "time",
    "datetime-local",
    "month",
    "week",
    "checkbox",
    "radio",
    "range",
    "color",
    "file",
    "hidden",
    "submit",
    "button",
    "image",
    "reset",
];

// ---------------------------------------------------------------------------
// Per-context selection state
// ---------------------------------------------------------------------------

/// One element's stored selection.
///
/// `start`/`end` are UTF-16 code-unit offsets, clamped to the text length on
/// every write, so no read can ever be out of range. `backward` is the
/// two-valued direction; the wire name is derived by [`Direction::as_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Selection {
    start: u32,
    end: u32,
    backward: bool,
}

impl Selection {
    const COLLAPSED_AT_START: Selection = Selection {
        start: 0,
        end: 0,
        backward: false,
    };

    fn direction(&self) -> &'static str {
        if self.backward { BACKWARD } else { FORWARD }
    }
}

/// The state behind one realm's selection surface.
///
/// Keyed by [`NodeId`], which is stable for the document's lifetime (the
/// arena is append-only, ids are never reused), so a stale entry can only
/// describe a detached node, never a different one. Elements are created
/// with no entry and read as the collapsed-at-zero default, which is exactly
/// Chrome's fresh-element answer, so the map never needs a "seed" pass.
#[derive(Default)]
struct SelectionHost {
    selections: HashMap<NodeId, Selection>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, SelectionHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the context's state; a missing context (torn down, or
/// never installed) reports the same error every binding in the crate uses.
fn host<R>(ctx: u32, f: impl FnOnce(&mut SelectionHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("input selection context is gone"))
    })
}

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

/// Define a getter/setter pair with WebIDL's attribute shape: enumerable and
/// configurable (Chrome-verified for all three of these members), with the
/// accessor functions named `get <name>` / `set <name>`.
fn def_accessor(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    get: NativeFn,
    set: NativeFn,
) -> Result<(), NativeError> {
    let getter = new_native_function(heap, &format!("get {name}"), get, 0).map_err(|_| oom())?;
    // The getter is only reachable through the accessor slot defined below,
    // which allocates: hold it across that window.
    let base = heap.protect(Value::Object(getter));
    let setter = new_native_function(heap, &format!("set {name}"), set, 1).map_err(|_| oom());
    heap.release_temp(base);
    let setter = setter?;
    heap.define_accessor(
        obj,
        Wtf8::from_str(name),
        AccessorProp::new(Value::Object(getter), Value::Object(setter)),
    )
    .map_err(|_| oom())
}
// ---------------------------------------------------------------------------
// Receiver brand and text model
// ---------------------------------------------------------------------------

/// A brand-checked selection receiver.
///
/// `selectable` is Chrome's second gate: a real `<input>` whose current type
/// has no selection is still a legal receiver — the members exist on it — it
/// just answers `null` (getters), throws `InvalidStateError` (mutators) or
/// does nothing (`select()`).
struct Receiver {
    node: NodeId,
    ctx: u32,
    selectable: bool,
    tag: &'static str,
}

/// Resolve `this` to a selection receiver.
///
/// The brand is the DOM itself: a real element node in the HTML namespace
/// whose tag is exactly `input` or `textarea`. That is unforgeable in the way
/// that matters (a page cannot make a non-element look like one, because the
/// node handle comes from the engine's own wrapper), which is why
/// `Object.create(HTMLInputElement.prototype)` throws here just as it does in
/// Chrome — a bare object has no context and no node handle.
fn receiver(heap: &Heap, this: Value) -> Result<Receiver, NativeError> {
    let rc = apis_rc(heap, this)?;
    let apis = rc.borrow();
    let node = target_node(heap, this, &apis)?;
    let ctx = apis.context_id().0;
    let doc_rc = apis.live_document()?;
    let doc = doc_rc.borrow();
    let illegal = || {
        err_type(
            "selection member called on a receiver that is not an HTML <input> or <textarea> \
             (Illegal invocation)",
        )
    };
    let NodeKind::Element(el) = doc.kind(node) else {
        return Err(illegal());
    };
    if el.namespace != Namespace::Html {
        return Err(illegal());
    }
    let is_textarea = el.tag_name.as_str().eq_ignore_ascii_case("textarea");
    if !is_textarea && !el.tag_name.as_str().eq_ignore_ascii_case("input") {
        return Err(illegal());
    }
    let (tag, selectable) = if is_textarea {
        ("HTMLTextAreaElement", true)
    } else {
        let input_type = doc
            .get_attribute(node, "type")
            .unwrap_or_default()
            .to_ascii_lowercase();
        ("HTMLInputElement", is_selectable_input_type(&input_type))
    };
    Ok(Receiver {
        node,
        ctx,
        selectable,
        tag,
    })
}

/// Does an `<input>` of this (already lowercased) `type` carry a selection?
///
/// Deny-list, not allow-list: HTML's "invalid value default" maps every
/// unrecognized token to `text`, so `type="bogus"` really is selectable and
/// only the enumerated non-text types are not.
fn is_selectable_input_type(input_type: &str) -> bool {
    !NON_SELECTABLE_INPUT_TYPES.contains(&input_type)
}

/// The element's current text, per this engine's value model.
///
/// Copied out of the document so no borrow is held across the heap
/// allocations that follow (the `n_el_class_name_get` discipline).
fn element_text(apis: &crate::bindings::WebApis, node: NodeId) -> String {
    let Ok(doc_rc) = apis.live_document() else {
        return String::new();
    };
    let doc = doc_rc.borrow();
    match doc.kind(node) {
        NodeKind::Element(el) if el.tag_name.as_str().eq_ignore_ascii_case("textarea") => {
            doc.text_content(node)
        }
        NodeKind::Element(_) => doc
            .get_attribute(node, "value")
            .unwrap_or_default()
            .to_owned(),
        _ => String::new(),
    }
}

/// UTF-16 code-unit length — the unit every offset in this module is in.
///
/// Deliberately not `str::len()` (bytes) and not `chars().count()`: `"a😀b"`
/// is four units to a browser, and a surrogate-pair offset must stay
/// addressable.
fn utf16_len(text: &str) -> u32 {
    text.encode_utf16().count().min(u32::MAX as usize) as u32
}

/// WebIDL `unsigned long` conversion: `ToUint32(ToIntegerOrInfinity(v))`.
///
/// This is what makes `-1` mean "past the end" (it is `4294967295`), `NaN`
/// and the infinities mean `0`, and `4294967297` mean `1` — all
/// Chrome-verified. Objects run their numeric hooks first, so a `valueOf`
/// that returns `2` behaves like `2`.
fn to_unsigned_long(heap: &mut Heap, v: Value) -> Result<u32, NativeError> {
    let n = match v {
        Value::Object(obj) => {
            let prim = to_primitive_with_hint(heap, obj, PrimitiveHint::Number)?;
            crate::builtin_object_array::to_number(prim)?
        }
        other => crate::builtin_object_array::to_number(other)?,
    };
    if !n.is_finite() || n == 0.0 {
        return Ok(0);
    }
    // `% 2^32`, then make it non-negative: the spec's modulo-then-adjust.
    let m = n.trunc() % 4_294_967_296.0;
    let m = if m < 0.0 { m + 4_294_967_296.0 } else { m };
    Ok(m as u32)
}

/// Clamp a converted offset into `[0, len]`.
fn clamp_offset(v: u32, len: u32) -> u32 {
    v.min(len)
}

/// Read a receiver's stored selection, defaulting to Chrome's fresh-element
/// answer (`[0, 0, "forward"]`).
///
/// The result is re-clamped against the current text length, so a selection
/// stored while the text was longer cannot report an offset past the end.
/// There is no value-setter hook to observe (see the module docs), so
/// re-clamping here is the only place staleness can be corrected.
fn stored_selection(ctx: u32, node: NodeId, len: u32) -> Result<Selection, NativeError> {
    let raw = host(ctx, |h| h.selections.get(&node).copied())?;
    let sel = raw.unwrap_or(Selection::COLLAPSED_AT_START);
    Ok(Selection {
        start: sel.start.min(len),
        end: sel.end.min(len),
        backward: sel.backward,
    })
}

fn store_selection(ctx: u32, node: NodeId, sel: Selection) -> Result<(), NativeError> {
    host(ctx, |h| h.selections.insert(node, sel))?;
    Ok(())
}

/// The receiver's current text length, resolved through the context registry.
///
/// One `RefCell` borrow of `WebApis`, dropped before the caller allocates.
fn receiver_len(heap: &Heap, this: Value, node: NodeId) -> Result<u32, NativeError> {
    let rc = apis_rc(heap, this)?;
    let apis = rc.borrow();
    Ok(utf16_len(&element_text(&apis, node)))
}
// ---------------------------------------------------------------------------
// Direction parsing
// ---------------------------------------------------------------------------

/// WebIDL enum conversion for `selectionDirection`: `ToString` first (so a
/// `Symbol` is the only throwing case), then an exact match.
///
/// Chrome accepts *only* the exact lowercase token `"backward"`; everything
/// else — `"FORWARD"`, `"Forward"`, `"none"`, `"backward "`, `null`,
/// `undefined` — reads back `"forward"`. There is no invalid-value error, so
/// only the `ToString` step can fail.
fn parse_direction(heap: &mut Heap, v: Value) -> Result<bool, NativeError> {
    let s = crate::bindings::arg_to_string(heap, v)?;
    Ok(s == BACKWARD)
}

// ---------------------------------------------------------------------------
// Getter natives
// ---------------------------------------------------------------------------

/// `selectionStart` / `selectionEnd`: a UTF-16 offset, or `null` when the
/// receiver's type has no selection.
fn n_selection_start_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    selection_bound(heap, this, 0)
}

fn n_selection_end_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    selection_bound(heap, this, 1)
}

fn selection_bound(heap: &mut Heap, this: Value, which: usize) -> Result<Value, NativeError> {
    let r = receiver(heap, this)?;
    if !r.selectable {
        return Ok(Value::Null);
    }
    let len = receiver_len(heap, this, r.node)?;
    let sel = stored_selection(r.ctx, r.node, len)?;
    let at = if which == 0 { sel.start } else { sel.end };
    Ok(Value::Float(f64::from(at)))
}

/// `selectionDirection`: always `"forward"` or `"backward"` on a selectable
/// receiver — Chrome never reads back `"none"` — and `null` otherwise.
fn n_selection_direction_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let r = receiver(heap, this)?;
    if !r.selectable {
        return Ok(Value::Null);
    }
    let len = receiver_len(heap, this, r.node)?;
    let sel = stored_selection(r.ctx, r.node, len)?;
    let s = heap.alloc_str(sel.direction()).map_err(|_| oom())?;
    Ok(Value::Str(s))
}

// ---------------------------------------------------------------------------
// Setter natives
// ---------------------------------------------------------------------------

/// The `InvalidStateError` a non-selectable `input` raises, carrying the DOM
/// name in the message (the crate's house style for named DOM errors — the
/// engine has no per-name error constructor at this layer).
fn invalid_state(member: &str, tag: &str, detail: &str) -> NativeError {
    err_type(format!("InvalidStateError: {member} on {tag}: {detail}"))
}

/// Shared body of the `selectionStart`/`selectionEnd` setters: convert to
/// `unsigned long`, clamp, then either grow the range sideways or collapse
/// onto the moved boundary.
///
/// Chrome's rule, which the observations pin exactly: moving one boundary
/// past the other collapses the range there, while moving it backwards
/// inside the range just shrinks it. Unlike `setSelectionRange`, the stored
/// direction is **preserved**.
fn set_selection_bound(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    start: bool,
) -> Result<(), NativeError> {
    let raw = to_unsigned_long(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let r = receiver(heap, this)?;
    if !r.selectable {
        let member = if start {
            "selectionStart"
        } else {
            "selectionEnd"
        };
        return Err(invalid_state(
            member,
            r.tag,
            "the input element's type does not support selection",
        ));
    }
    let len = receiver_len(heap, this, r.node)?;
    let v = clamp_offset(raw, len);
    let mut sel = stored_selection(r.ctx, r.node, len)?;
    if start {
        sel.start = v;
        // Moving the start past the end collapses onto the new position.
        if sel.start > sel.end {
            sel.end = v;
        }
    } else {
        sel.end = v;
        if sel.end < sel.start {
            sel.start = v;
        }
    }
    store_selection(r.ctx, r.node, sel)
}

fn n_selection_start_set(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    set_selection_bound(heap, this, args, true)?;
    Ok(Value::Undefined)
}

fn n_selection_end_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    set_selection_bound(heap, this, args, false)?;
    Ok(Value::Undefined)
}

/// `selectionDirection = v`: never throws for a bad *value* (only for a
/// value whose `ToString` throws), and never changes the range.
fn n_selection_direction_set(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let backward = parse_direction(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let r = receiver(heap, this)?;
    if !r.selectable {
        return Err(invalid_state(
            "selectionDirection",
            r.tag,
            "the input element's type does not support selection",
        ));
    }
    let len = receiver_len(heap, this, r.node)?;
    let mut sel = stored_selection(r.ctx, r.node, len)?;
    sel.backward = backward;
    store_selection(r.ctx, r.node, sel)?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/// `setSelectionRange(start, end, direction?)`.
fn n_set_selection_range(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    // Arity first: Chrome reports "2 arguments required" even on a
    // non-selectable input, before any conversion or type check.
    if args.len() < 2 {
        return Err(err_type(format!(
            "setSelectionRange: 2 arguments required, but only {} present",
            args.len()
        )));
    }
    // Then conversion, in argument order — still before the type gate, which
    // is why a Symbol argument on a `number` input reports a conversion
    // error rather than `InvalidStateError`.
    let raw_start = to_unsigned_long(heap, args[0])?;
    let raw_end = to_unsigned_long(heap, args[1])?;
    let backward = match args.get(2).copied().unwrap_or(Value::Undefined) {
        // `undefined` takes the WebIDL default, which is the same value the
        // enum's "missing" arm produces.
        Value::Undefined => false,
        v => parse_direction(heap, v)?,
    };
    let r = receiver(heap, this)?;
    if !r.selectable {
        return Err(invalid_state(
            "setSelectionRange",
            r.tag,
            "the input element's type does not support selection",
        ));
    }
    let len = receiver_len(heap, this, r.node)?;
    let start = clamp_offset(raw_start, len);
    let end = clamp_offset(raw_end, len);
    // A reversed pair collapses onto the end rather than building a
    // backward range (Chrome-verified; the direction argument survives).
    let sel = if start > end {
        Selection {
            start: end,
            end,
            backward,
        }
    } else {
        Selection {
            start,
            end,
            backward,
        }
    };
    store_selection(r.ctx, r.node, sel)?;
    Ok(Value::Undefined)
}

/// `select()`: the whole text, always forward, and a no-op where the
/// receiver's type has no selection.
fn n_select(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let r = receiver(heap, this)?;
    if !r.selectable {
        return Ok(Value::Undefined);
    }
    let len = receiver_len(heap, this, r.node)?;
    store_selection(
        r.ctx,
        r.node,
        Selection {
            start: 0,
            end: len,
            backward: false,
        },
    )?;
    Ok(Value::Undefined)
}
// ---------------------------------------------------------------------------
// Install / teardown
// ---------------------------------------------------------------------------

/// Install the selection surface on the realm's shared element prototype.
///
/// There is no global to add: every member is a tag-gated native or accessor
/// on the prototype every element wrapper already chains to, so a wrapper
/// minted before or after this call sees them identically. The prototype is
/// resolved through `global.document`, whose `[[Prototype]]` *is* that
/// object (the `bindings_custom_el::element_prototype_of` idiom), because
/// `WebApis::element_proto` is private to `bindings.rs`.
///
/// Idempotent: a second call redefines the same slots, which the engine's
/// internal define path allows.
pub fn install_input_selection(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().entry(ctx.0).or_default();
    });
    let Some(proto) = element_prototype_of(heap, global) else {
        // No `document` wrapper yet (a bare heap): nothing to hang the
        // members off. Not an error — the install is simply vacuous until a
        // document exists, and `remove_input_selection_context` stays
        // symmetric.
        return Ok(());
    };
    let built = with_temp_root(heap, Value::Object(proto), |heap| {
        (|| -> Result<(), NativeError> {
            def_accessor(
                heap,
                proto,
                "selectionStart",
                n_selection_start_get,
                n_selection_start_set,
            )?;
            def_accessor(
                heap,
                proto,
                "selectionEnd",
                n_selection_end_get,
                n_selection_end_set,
            )?;
            def_accessor(
                heap,
                proto,
                "selectionDirection",
                n_selection_direction_get,
                n_selection_direction_set,
            )?;
            // `setSelectionRange` declares `length === 2` (two required
            // arguments) and `select` declares `0`, both Chrome-verified.
            define_method(heap, proto, "setSelectionRange", n_set_selection_range, 2)?;
            define_method(heap, proto, "select", n_select, 0)?;
            Ok(())
        })()
    });
    built.map_err(|_| ApiError::OutOfMemory)
}

/// The realm's shared element prototype: `global.document`'s
/// `[[Prototype]]`. `None` when there is no document wrapper yet.
fn element_prototype_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    let doc = heap.get_property(global, Wtf8::from_str("document"))?;
    let Value::Object(doc) = doc.value else {
        return None;
    };
    match heap.get(doc).prototype {
        Value::Object(p) => Some(p),
        _ => None,
    }
}

/// Define a method as a builtin function object with the right `length` and
/// `name`, on a WebIDL method slot (writable, non-enumerable, configurable).
fn define_method(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    f: NativeFn,
    length: u32,
) -> Result<(), NativeError> {
    let func = new_native_function(heap, name, f, length).map_err(|_| oom())?;
    // The function is unreachable until the define below: hold it across
    // that allocation.
    let base = heap.protect(Value::Object(func));
    let r = heap
        .define_property_str(
            obj,
            name,
            Property {
                value: Value::Object(func),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )
        .map_err(|_| oom());
    heap.release_temp(base);
    r
}

/// Drop a context's selection state.
///
/// Called from `bindings.rs`'s `remove_context`, which runs for every page
/// teardown. Nothing else needs releasing: the members live on the element
/// prototype, which is collected with the realm.
pub fn remove_input_selection_context(ctx: ContextId) {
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
    use crate::bindings::remove_context;
    use crate::vm::Vm;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: `WebApis` holds the document only as a
        // `Weak`, so dropping this `Rc` strands every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_input_selection_context(self.ctx);
            remove_context(self.ctx);
        }
    }

    /// The production page-context fixture: a real `install_page_web_apis`
    /// realm, so `document.createElement`, the element prototype and node
    /// wrappers all exist, plus this module's own install. The `doc` `Rc` is
    /// kept alive because `WebApis` holds a `Weak` only.
    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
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
        install_input_selection(vm.heap_mut(), global, ctx).expect("install_input_selection");
        Fx { vm, doc, ctx }
    }

    fn eval(fx: &mut Fx, src: &str) -> Value {
        fx.vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval {src:?}: {e:?}"))
    }

    /// Render a value as a canonical `String` so a single assert can pin a
    /// whole triple without caring which of `Int`/`Float` the engine chose.
    /// `null` is spelled `"null"` because that is what the null-tolerant
    /// members report on a non-selectable control.
    const RENDER: &str = "(r === null ? 'null' : ('' + r))";

    /// Evaluate an **expression** and render it.
    fn probe(fx: &mut Fx, expr: &str) -> String {
        let wrapped = format!("(function() {{ var r = ({expr}); return {RENDER}; }})()");
        match eval(fx, &wrapped) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {expr:?}, got {other:?}"),
        }
    }

    /// Evaluate a **statement list** followed by a trailing expression, and
    /// render the expression. The engine's `eval` takes a program, so a
    /// multi-statement source cannot be wrapped as an operand.
    fn probe_block(fx: &mut Fx, prelude: &str, expr: &str) -> String {
        let wrapped = format!("(function() {{ {prelude} var r = ({expr}); return {RENDER}; }})()");
        match eval(fx, &wrapped) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {prelude:?} + {expr:?}, got {other:?}"),
        }
    }

    /// `[start, end, direction]` for an element expression, as one string.
    ///
    /// Each member is rendered separately rather than `Array.join`-ed:
    /// `join` turns `null` into the empty string, which would make the
    /// non-selectable answer indistinguishable from an empty one. The
    /// temporaries use `__` prefixes so a one-letter element expression in
    /// `el` cannot be shadowed.
    fn triple(fx: &mut Fx, el: &str) -> String {
        let prelude = format!(
            "var __s = ({el}).selectionStart, __e = ({el}).selectionEnd, __d = ({el}).selectionDirection;              var ra = __s === null ? 'null' : ('' + __s);              var rb = __e === null ? 'null' : ('' + __e);              var rc = __d === null ? 'null' : ('' + __d);"
        );
        probe_block(fx, &prelude, "[ra, rb, rc].join(',')")
    }

    /// Evaluate, catching a throw into `"<kind>: <message>"`.
    fn catch(fx: &mut Fx, src: &str) -> String {
        let wrapped = format!(
            "(function() {{ try {{ {src}; return 'no-throw'; }} \
             catch (e) {{ return e.name + ': ' + e.message; }} }})()"
        );
        match eval(fx, &wrapped) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {src:?}, got {other:?}"),
        }
    }

    /// A text-like `<input>` with the given text as its `value` attribute.
    fn text_input(fx: &mut Fx, value: &str) -> String {
        let esc = value.replace('\\', "\\\\").replace('"', "\\\"");
        eval(
            fx,
            &format!(
                "var i = document.createElement('input'); i.setAttribute('value', \"{esc}\"); i"
            ),
        );
        "i".to_string()
    }

    #[test]
    fn fresh_control_reports_collapsed_at_zero() {
        let mut fx = setup();
        // Chrome: a fresh element — even one whose value attribute or child
        // text is non-empty — starts at [0,0], NOT at the end.
        assert_eq!(
            triple(&mut fx, "document.createElement('input')"),
            "0,0,forward"
        );
        assert_eq!(
            triple(&mut fx, "document.createElement('textarea')"),
            "0,0,forward"
        );
        let i = text_input(&mut fx, "abcdef");
        assert_eq!(triple(&mut fx, &i), "0,0,forward");
        assert_eq!(
            probe_block(
                &mut fx,
                "var t = document.createElement('textarea'); \
                 t.appendChild(document.createTextNode('abcde'));",
                "[t.selectionStart, t.selectionEnd, t.selectionDirection].join(',')"
            ),
            "0,0,forward"
        );
    }

    #[test]
    fn set_selection_range_records_both_ends_and_direction() {
        let mut fx = setup();
        let i = text_input(&mut fx, "abcdef");
        eval(&mut fx, &format!("{i}.setSelectionRange(1, 3);"));
        assert_eq!(triple(&mut fx, &i), "1,3,forward");
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(2, 5, 'backward');"),
        );
        assert_eq!(triple(&mut fx, &i), "2,5,backward");
        // Omitting the third argument RESETS the direction (Chrome: a
        // `setSelectionRange` without one always ends up forward).
        eval(&mut fx, &format!("{i}.setSelectionRange(1, 4);"));
        assert_eq!(triple(&mut fx, &i), "1,4,forward");
        // Arity: two arguments are required.
        assert!(
            catch(&mut fx, &format!("{i}.setSelectionRange(0)")).starts_with("TypeError:"),
            "one-argument setSelectionRange must throw"
        );
        assert!(
            catch(&mut fx, &format!("{i}.setSelectionRange()")).starts_with("TypeError:"),
            "zero-argument setSelectionRange must throw"
        );
        // Return value is `undefined` on success.
        assert_eq!(
            probe(&mut fx, &format!("typeof {i}.setSelectionRange(0, 1)")),
            "undefined"
        );
    }

    #[test]
    fn offsets_are_unsigned_long_then_clamped() {
        let mut fx = setup();
        let i = text_input(&mut fx, "abcdef");
        let case = |fx: &mut Fx, s: &str, e: &str| {
            eval(fx, &format!("{i}.setSelectionRange({s}, {e})"));
            probe(
                fx,
                &format!("[{i}.selectionStart, {i}.selectionEnd].join(',')"),
            )
        };
        // Past the end clamps; `-1` is `4294967295`, i.e. also past the end.
        assert_eq!(case(&mut fx, "1", "99"), "1,6");
        assert_eq!(case(&mut fx, "-1", "2"), "2,2");
        assert_eq!(case(&mut fx, "-5", "2"), "2,2");
        // NaN / the infinities / undefined are 0.
        assert_eq!(case(&mut fx, "NaN", "3"), "0,3");
        assert_eq!(case(&mut fx, "Infinity", "-Infinity"), "0,0");
        assert_eq!(case(&mut fx, "undefined", "2"), "0,2");
        // Fractions truncate toward zero.
        assert_eq!(case(&mut fx, "1.7", "2.9"), "1,2");
        // The unsigned-long wrap-around is real, not a clamp: a value that is
        // congruent to 1 mod 2^32 lands at 1.
        assert_eq!(case(&mut fx, "4294967297", "4"), "1,4");
        assert_eq!(case(&mut fx, "4294967296", "6"), "0,6");
        // A reversed pair collapses onto the END, keeping the direction.
        eval(&mut fx, &format!("{i}.setSelectionRange(4, 1, 'backward')"));
        assert_eq!(triple(&mut fx, &i), "1,1,backward");
        eval(&mut fx, &format!("{i}.setSelectionRange(6, 0)"));
        assert_eq!(triple(&mut fx, &i), "0,0,forward");
    }

    #[test]
    fn offsets_are_utf16_code_units() {
        let mut fx = setup();
        // U+1F600 is a surrogate PAIR: "a😀b" is four UTF-16 units.
        let i = text_input(&mut fx, "a\u{1F600}b");
        // (`value` has no IDL reflection in this engine, so the unit count is
        // measured from the content attribute, exactly as the module does.)
        assert_eq!(
            probe(&mut fx, &format!("{i}.getAttribute('value').length")),
            "4"
        );
        eval(&mut fx, &format!("{i}.setSelectionRange(0, 4);"));
        assert_eq!(
            probe(
                &mut fx,
                &format!("[{i}.selectionStart, {i}.selectionEnd].join(',')")
            ),
            "0,4"
        );
        // Clamping uses the unit count, so 99 saturates at 4, not at 3.
        eval(&mut fx, &format!("{i}.setSelectionRange(0, 99);"));
        assert_eq!(probe(&mut fx, &format!("{i}.selectionEnd")), "4");
    }

    #[test]
    fn direction_accepts_anything_but_only_backward_survives() {
        let mut fx = setup();
        let i = text_input(&mut fx, "abcdef");
        // No value is an error — the enum falls back to forward (this is the
        // divergence from the brief, which asked for an IndexSizeError).
        for bad in [
            "'FORWARD'",
            "'Forward'",
            "'none'",
            "''",
            "'backward '",
            "null",
            "undefined",
            "0",
            "1",
            "true",
            "'bogus'",
        ] {
            eval(&mut fx, &format!("{i}.setSelectionRange(1, 4, {bad});"));
            assert_eq!(
                triple(&mut fx, &i),
                "1,4,forward",
                "direction argument {bad} must normalize to forward"
            );
        }
        // The exact lowercase token is the only one that sticks.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(1, 4, 'backward');"),
        );
        assert_eq!(triple(&mut fx, &i), "1,4,backward");
        // A Symbol's ToString throws, which is the WebIDL enum rule rather
        // than a direction check.
        assert!(
            catch(&mut fx, &format!("{i}.setSelectionRange(1, 4, Symbol())"))
                .starts_with("TypeError:"),
            "a Symbol direction must throw"
        );
        // The `selectionDirection` setter has the same rule.
        eval(&mut fx, &format!("{i}.selectionDirection = 'backward';"));
        assert_eq!(triple(&mut fx, &i), "1,4,backward");
        eval(&mut fx, &format!("{i}.selectionDirection = 'none';"));
        assert_eq!(triple(&mut fx, &i), "1,4,forward");
    }

    #[test]
    fn direct_setters_grow_sideways_and_preserve_direction() {
        let mut fx = setup();
        let i = text_input(&mut fx, "abcdef");
        let state = |fx: &mut Fx| {
            probe(
                fx,
                &format!("[{i}.selectionStart, {i}.selectionEnd].join(',')"),
            )
        };
        // Growing the start sideways keeps the end.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(2, 2); {i}.selectionStart = 1;"),
        );
        assert_eq!(state(&mut fx), "1,2");
        // Crossing the end collapses there.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(2, 2); {i}.selectionStart = 4;"),
        );
        assert_eq!(state(&mut fx), "4,4");
        // Growing the end sideways keeps the start.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(0, 0); {i}.selectionEnd = 4;"),
        );
        assert_eq!(state(&mut fx), "0,4");
        // Crossing the start collapses there.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(4, 4); {i}.selectionEnd = 1;"),
        );
        assert_eq!(state(&mut fx), "1,1");
        // The setters clamp like `setSelectionRange`, and `-3` is unsigned.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(0, 0); {i}.selectionStart = 10;"),
        );
        assert_eq!(state(&mut fx), "6,6");
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(0, 0); {i}.selectionStart = -3;"),
        );
        assert_eq!(state(&mut fx), "6,6");
        // Unlike `setSelectionRange`, the setters PRESERVE the direction.
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(1, 4, 'backward'); {i}.selectionStart = 2;"),
        );
        assert_eq!(triple(&mut fx, &i), "2,4,backward");
        // A `valueOf` hook runs (the arguments are converted, not read raw).
        eval(&mut fx, &format!("{i}.setSelectionRange(0, 0);"));
        eval(
            &mut fx,
            &format!("{i}.selectionStart = {{valueOf: function() {{ return 3; }}}};"),
        );
        assert_eq!(state(&mut fx), "3,3");
    }

    #[test]
    fn select_takes_the_whole_text_and_forces_forward() {
        let mut fx = setup();
        let i = text_input(&mut fx, "abcdef");
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(1, 3, 'backward'); {i}.select();"),
        );
        assert_eq!(triple(&mut fx, &i), "0,6,forward");
        // An empty control selects the empty range rather than throwing.
        eval(
            &mut fx,
            "var e = document.createElement('input'); e.select();",
        );
        assert_eq!(triple(&mut fx, "e"), "0,0,forward");
        // A textarea behaves alike.
        eval(
            &mut fx,
            "var t = document.createElement('textarea'); \
             t.appendChild(document.createTextNode('hello')); t.select();",
        );
        assert_eq!(triple(&mut fx, "t"), "0,5,forward");
        // `select()` returns undefined and declares length 0.
        assert_eq!(probe(&mut fx, &format!("typeof {i}.select()")), "undefined");
        assert_eq!(probe(&mut fx, "Element.prototype.select.length"), "0");
        assert_eq!(
            probe(&mut fx, "Element.prototype.setSelectionRange.length"),
            "2"
        );
    }

    #[test]
    fn non_text_input_answers_null_and_throws_on_mutation() {
        let mut fx = setup();
        for ty in [
            "number",
            "email",
            "date",
            "time",
            "datetime-local",
            "month",
            "week",
            "checkbox",
            "radio",
            "range",
            "color",
            "file",
            "hidden",
            "submit",
            "button",
            "image",
            "reset",
        ] {
            // `type` has no IDL reflection in this engine, so the content
            // attribute is the only writer — which is what the module reads.
            eval(
                &mut fx,
                &format!(
                    "var n = document.createElement('input'); n.setAttribute('value','abcdef'); n.setAttribute('type','{ty}');"
                ),
            );
            // Getters: null, not 0 and not a throw.
            assert_eq!(
                triple(&mut fx, "n"),
                "null,null,null",
                "type {ty} must report null"
            );
            // Mutators: InvalidStateError.
            for m in [
                String::from("n.setSelectionRange(0, 1)"),
                String::from("n.selectionStart = 0"),
                String::from("n.selectionEnd = 1"),
                String::from("n.selectionDirection = 'backward'"),
            ] {
                let r = catch(&mut fx, &m);
                assert!(
                    r.starts_with("TypeError: InvalidStateError"),
                    "type {ty}: {m} gave {r}"
                );
            }
            // `select()` succeeds as a no-op.
            assert_eq!(
                probe(&mut fx, "typeof n.select()"),
                "undefined",
                "select() on type {ty}"
            );
            assert_eq!(triple(&mut fx, "n"), "null,null,null");
        }
        // A type-less input and an unrecognized token are both text.
        for ty in [
            "", "text", "TEXT", "search", "url", "tel", "password", "bogus", "TEXTAREA",
        ] {
            eval(
                &mut fx,
                &format!(
                    "var p = document.createElement('input'); p.setAttribute('value','abc'); p.setAttribute('type','{ty}');"
                ),
            );
            assert_eq!(
                triple(&mut fx, "p"),
                "0,0,forward",
                "type {ty:?} must be selectable"
            );
        }
    }

    #[test]
    fn conversion_runs_before_the_type_gate() {
        let mut fx = setup();
        // Chrome converts start/end/direction before deciding the element has
        // no selection, so a Symbol reports a conversion error, not
        // InvalidStateError.
        eval(
            &mut fx,
            "var n = document.createElement('input'); n.setAttribute('type', 'number');",
        );
        assert_eq!(
            catch(&mut fx, "n.setSelectionRange(Symbol(), 1)"),
            "TypeError: cannot convert symbol to number"
        );
        assert_eq!(
            catch(&mut fx, "n.setSelectionRange(0, 1, Symbol())"),
            "TypeError: cannot convert symbol to string"
        );
        // Arity is checked even earlier than conversion.
        assert!(catch(&mut fx, "n.setSelectionRange()").starts_with("TypeError:"));
        // With plain numbers the type gate is what fires.
        assert!(
            catch(&mut fx, "n.setSelectionRange(0, 1)").starts_with("TypeError: InvalidStateError")
        );
    }

    #[test]
    fn non_control_receivers_are_illegal_invocations() {
        let mut fx = setup();
        // A `<div>` has none of these members on its prototype… but this
        // engine shares one element prototype, so they are reachable and must
        // fail the brand check.
        eval(&mut fx, "var d = document.createElement('div');");
        for m in [
            "d.selectionStart",
            "d.selectionEnd",
            "d.selectionDirection",
            "d.setSelectionRange(0, 1)",
            "d.select()",
        ] {
            let r = catch(&mut fx, m);
            assert!(
                r.starts_with("TypeError:") && r.contains("Illegal invocation"),
                "div.{m} gave {r}"
            );
        }
        // Setting through a div is the same brand failure.
        assert!(catch(&mut fx, "d.selectionStart = 0").starts_with("TypeError:"));
        // A text node is not an element at all.
        eval(&mut fx, "var tn = document.createTextNode('x');");
        assert!(catch(&mut fx, "tn.selectionStart").starts_with("TypeError:"));
        // A bare object chained to the element prototype has no node handle.
        assert!(
            catch(
                &mut fx,
                "var f = Object.create(Element.prototype); f.selectionStart"
            )
            .starts_with("TypeError:")
        );
        // An SVG-namespace `input` is not an HTML input.
        assert!(
            catch(
                &mut fx,
                "document.createElementNS('http://www.w3.org/2000/svg', 'input').selectionStart"
            )
            .starts_with("TypeError:")
        );
    }

    #[test]
    fn selection_survives_text_growth_and_reclamps_when_it_shrinks() {
        let mut fx = setup();
        // There is no `input.value` setter in this engine, so the text only
        // changes through the content attribute / textarea children. The
        // stored selection is re-clamped against whatever the DOM holds.
        eval(
            &mut fx,
            "var i = document.createElement('input'); \
             i.setAttribute('value', 'abcdef'); i.setSelectionRange(1, 4);",
        );
        assert_eq!(triple(&mut fx, "i"), "1,4,forward");
        // Growing the attribute leaves the range alone.
        eval(&mut fx, "i.setAttribute('value', 'abcdefghij');");
        assert_eq!(triple(&mut fx, "i"), "1,4,forward");
        // Shrinking it clamps both ends onto the new length.
        eval(&mut fx, "i.setAttribute('value', 'ab');");
        assert_eq!(triple(&mut fx, "i"), "1,2,forward");
        eval(&mut fx, "i.setAttribute('value', '');");
        assert_eq!(triple(&mut fx, "i"), "0,0,forward");
        // Same for a textarea whose children are replaced. `textContent =`
        // is only a wrapper data write in this engine (it does not touch the
        // arena), so a real tree edit — removing the text child — is what
        // moves the text here.
        eval(
            &mut fx,
            "var t = document.createElement('textarea'); \
             t.appendChild(document.createTextNode('abcdef')); t.setSelectionRange(2, 5);",
        );
        assert_eq!(triple(&mut fx, "t"), "2,5,forward");
        eval(&mut fx, "t.removeChild(t.childNodes[0]);");
        assert_eq!(triple(&mut fx, "t"), "0,0,forward");
    }

    #[test]
    fn selection_state_is_per_element_and_per_realm() {
        let mut fx = setup();
        eval(
            &mut fx,
            "var a = document.createElement('input'); a.setAttribute('value','abcdef'); \
             var b = document.createElement('input'); b.setAttribute('value','abcdef'); \
             a.setSelectionRange(1, 3, 'backward');",
        );
        assert_eq!(triple(&mut fx, "a"), "1,3,backward");
        // A sibling element is untouched.
        assert_eq!(triple(&mut fx, "b"), "0,0,forward");
        // Elements are keyed by node identity, so a fresh element with the
        // same text starts clean too.
        let fresh = text_input(&mut fx, "abcdef");
        assert_eq!(triple(&mut fx, &fresh), "0,0,forward");
        // A second realm never sees the first one's state.
        let mut fx2 = setup();
        let fresh2 = text_input(&mut fx2, "abcdef");
        assert_eq!(triple(&mut fx2, &fresh2), "0,0,forward");
        // Teardown drops the table, so the id can be reused.
        let ctx = fx.ctx;
        remove_input_selection_context(ctx);
        assert!(
            HOSTS.with(|h| !h.borrow().contains_key(&ctx.0)),
            "remove must drop the entry"
        );
        // Re-installing restores the surface (and re-seeds the table).
        let global = match fx.vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        install_input_selection(fx.vm.heap_mut(), global, ctx).expect("reinstall");
        assert!(HOSTS.with(|h| h.borrow().contains_key(&ctx.0)));
        // The prototype members are idempotent rather than duplicated.
        eval(
            &mut fx,
            "var c = document.createElement('input'); c.setAttribute('value','abc'); c.setSelectionRange(0,2);",
        );
        assert_eq!(triple(&mut fx, "c"), "0,2,forward");
    }

    #[test]
    fn members_have_the_webidl_attribute_shape() {
        let mut fx = setup();
        // Accessors: enumerable + configurable, named `get <name>`/`set <name>`.
        for name in ["selectionStart", "selectionEnd", "selectionDirection"] {
            let got = probe(
                &mut fx,
                &format!(
                    "(function() {{ \
                       var d = Object.getOwnPropertyDescriptor(Element.prototype, '{name}'); \
                       return [d.enumerable, d.configurable, d.get.name, d.set.name].join(','); \
                     }})()"
                ),
            );
            assert_eq!(
                got,
                format!("true,true,get {name},set {name}"),
                "descriptor for {name}"
            );
        }
        // Methods: writable, non-enumerable, configurable — and named.
        for (name, len) in [("setSelectionRange", 2u32), ("select", 0)] {
            let got = probe(
                &mut fx,
                &format!(
                    "(function() {{ \
                       var d = Object.getOwnPropertyDescriptor(Element.prototype, '{name}'); \
                       return [d.writable, d.enumerable, d.configurable, d.value.name, d.value.length].join(','); \
                     }})()"
                ),
            );
            assert_eq!(
                got,
                format!("true,false,true,{name},{len}"),
                "descriptor for {name}"
            );
        }
        // A Symbol's `ToString` is the only throwing conversion on the
        // getters' counterparts (the setters), per WebIDL.
        eval(
            &mut fx,
            "var i = document.createElement('input'); i.setAttribute('value','ab');",
        );
        assert_eq!(
            catch(&mut fx, "i.selectionDirection = Symbol()"),
            "TypeError: cannot convert symbol to string"
        );
    }

    #[test]
    fn collapsed_selection_still_remembers_its_direction() {
        let mut fx = setup();
        // Chrome stores the direction even for a zero-width range, and the
        // `selectionStart`/`End` setters carry it forward from there.
        let i = text_input(&mut fx, "abcdef");
        eval(
            &mut fx,
            &format!("{i}.setSelectionRange(3, 3, 'backward');"),
        );
        assert_eq!(triple(&mut fx, &i), "3,3,backward");
        eval(&mut fx, &format!("{i}.selectionEnd = 5;"));
        assert_eq!(triple(&mut fx, &i), "3,5,backward");
        // `select()` is the one shortcut back to a forward range.
        eval(&mut fx, &format!("{i}.select();"));
        assert_eq!(triple(&mut fx, &i), "0,6,forward");
    }

    #[test]
    fn offsets_may_land_between_a_surrogate_pair() {
        let mut fx = setup();
        // "😀" is one code point but two UTF-16 units, and browsers do allow
        // an offset in the middle of it. This module stores offsets as plain
        // integers, so both halves are addressable; the text it measures is
        // never sliced, so nothing has to represent a lone surrogate.
        let i = text_input(&mut fx, "\u{1F600}\u{1F600}");
        assert_eq!(
            probe(&mut fx, &format!("{i}.getAttribute('value').length")),
            "4"
        );
        eval(&mut fx, &format!("{i}.setSelectionRange(1, 3);"));
        assert_eq!(
            probe(
                &mut fx,
                &format!("[{i}.selectionStart, {i}.selectionEnd].join(',')")
            ),
            "1,3"
        );
        // A selection that covers exactly one code point straddles it.
        eval(&mut fx, &format!("{i}.setSelectionRange(2, 4);"));
        assert_eq!(
            probe(
                &mut fx,
                &format!("[{i}.selectionStart, {i}.selectionEnd].join(',')")
            ),
            "2,4"
        );
        // Clamping saturates at the unit count, so 4 is the last legal end.
        eval(&mut fx, &format!("{i}.setSelectionRange(0, 99);"));
        assert_eq!(probe(&mut fx, &format!("{i}.selectionEnd")), "4");
    }
}
