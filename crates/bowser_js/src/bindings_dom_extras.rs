//! Two `Element` methods the element prototype never grew:
//! `toggleAttribute(name, force?)` and `insertAdjacentHTML(position, html)`.
//!
//! Both live on the realm's *shared* element prototype — the object every
//! production node wrapper chains to, and the same object the document
//! wrapper uses as its `[[Prototype]]` (there is no per-tag prototype
//! hierarchy in this engine; see the `hasAttribute` / `insertAdjacentElement`
//! notes in `bindings.rs`). The natives here are tag-gated the way the
//! existing element methods are: they resolve the receiver with
//! [`target_node`] and reject anything that is not an element node.
//!
//! # `Element.toggleAttribute(name, force)`
//!
//! DOM §4.4.3: with no `force`, the attribute is added (with an empty
//! value) when absent and removed when present; with `force` the argument
//! is coerced with `ToBoolean` and the attribute is forced on (added, value
//! preserved when it was already there) or off. The return value is the new
//! presence state, as a `boolean`.
//!
//! Two details that are easy to get wrong and are pinned by tests against
//! Chromium 158 (probed on this machine):
//!
//! * **An explicit `undefined` `force` means "not passed".** WebIDL
//!   (§3.2.5: a non-required argument whose value is `undefined` is treated
//!   as absent) makes `el.toggleAttribute('k', undefined)` a *toggle*, not a
//!   force-to-false. Chrome agrees: on a `<div>` with no `k`,
//!   `toggleAttribute('k', undefined)` adds the attribute and returns
//!   `true`; with `k` present it removes it and returns `false`.
//! * **The attribute name is not validated as an XML `Name`.** Chrome's
//!   check rejects exactly the code units `U+0000`, tab, LF, FF, CR, space,
//!   `/`, `=`, `>`, and the empty string; everything else — `<`, `"`, `'`,
//!   `&`, `?`, `\`, digits at the start, `:`, `-`, U+007F, and every
//!   non-ASCII unit — is accepted. A 0x00..0xFF sweep of every code unit
//!   inside a name confirms that exact set. [`is_valid_attribute_name`]
//!   implements it, and the *stored* name still follows the DOM's own rule:
//!   `set_attribute` ASCII-lowercases names on HTML elements (so
//!   `toggleAttribute('MiXeD')` is visible as `mixed` and `MIXED`), while
//!   foreign (SVG/MathML) elements keep the case.
//!
//! # `Element.insertAdjacentHTML(position, html)`
//!
//! DOM §4.4.4: parse `html` with the receiver as the fragment-parsing
//! context element and insert the result at one of four positions
//! (`beforebegin`, `afterbegin`, `beforeend`, `afterend`, matched ASCII
//! case-insensitively). The parsing is the engine's own WHATWG
//! implementation, so table/select/p/entity behaviour is the parser's
//! (`<tr>` under a `<tbody>` stays in the table, `<p>one<p>two` splits,
//! `&amp;` decodes) — no hand-rolled mini-parser.
//!
//! The insert is one operation: the parsed nodes are moved into a fresh
//! [`DocumentFragment`](bowser_dom::NodeKind::DocumentFragment) and spliced
//! in with a single `insert_before`, so a `MutationObserver` watching the
//! parent sees one `childList` record carrying every added node, as in a
//! browser.
//!
//! ## How the fragment is parsed
//!
//! `bowser_dom` exposes fragment parsing only through
//! [`Document::set_inner_html`], which parses *into* an element (or into a
//! `<template>`'s contents). `bowser_html`'s sink API (`parse_fragment_into`
//! plus `DomSink`) is private to `bowser_dom`, and its owned-tree analogue
//! ([`bowser_html::parse_fragment`]) would need a full `Node` → arena
//! converter here — a second, competing implementation of the sink. So the
//! module reuses the supported path: [`Document::clone_node`]`(receiver,
//! false)` gives a detached shallow twin carrying the receiver's tag,
//! namespace and attributes (the three inputs the fragment algorithm takes
//! from its context element), `set_inner_html` on that twin parses the
//! fragment exactly as `innerHTML =` would, and the parsed children are
//! moved out. The twin (and, for a `<template>`, its contents fragment) stays
//! in the arena unreferenced — this engine's arena is append-only, so that is
//! a small, documented token cost rather than a leak of live state.
//!
//! # Divergences from Chromium 158 (all probed)
//!
//! * **Errors are `TypeError`/`SyntaxError` carrying the DOM name in the
//!   message**, not `DOMException` instances. Chrome throws
//!   `InvalidCharacterError` for a bad attribute name, `SyntaxError` for a
//!   bad position and `NoModificationAllowedError` for an outer position on
//!   a parentless receiver. The engine idiom for every other DOM name
//!   (`requestClose: NotSupportedError: …`, `createElementNS:
//!   InvalidCharacterError: …`, `atob: InvalidCharacterError: …`) travels
//!   in the message; the
//!   [`DOMException`](crate::bindings_dom_exception) constructor exists but
//!   has no cross-module constructor seam yet, so building a real instance
//!   here would mean editing that island. A position error *is* a real
//!   `SyntaxError` (the engine has that intrinsic), matching the sibling
//!   `insertAdjacentElement`.
//! * **Message wording is the engine's**, e.g.
//!   `toggleAttribute: InvalidCharacterError: '' is not a valid attribute
//!   name.` rather than `Failed to execute 'toggleAttribute' on 'Element': …`.
//! * **Text, comment and document receivers reach these methods.** The
//!   engine has one shared element prototype, so `createTextNode('x')
//!   .toggleAttribute` is a function here where Chrome has `undefined`; the
//!   native rejects with `TypeError` instead. `document.insertAdjacentHTML`
//!   likewise exists (and throws) where Chrome reports it missing; the
//!   document-wrapper build already shadows `hasAttribute` with an own
//!   `undefined` for exactly this reason, and the wiring notes below name the
//!   two extra lines that would do the same for these two methods.
//! * **`template.insertAdjacentHTML` inserts into the template contents.**
//!   Chrome instead drops the nodes into the template *element's* own child
//!   list, which its `innerHTML`/`content` never show (`childNodes.length
//!   === 1`, `content.childNodes.length === 0`, `innerHTML === ''`) — an
//!   internal inconsistency of Chrome's, and one that makes the API useless
//!   there. This crate models a template's children as its contents fragment
//!   (see `Document::set_inner_html`, which this module reuses), so the
//!   useful behaviour falls out and matches `tp.innerHTML = …`. Pinned by
//!   test.
//! * **`script` elements parsed this way never run.** Neither path executes
//!   scripts (the engine's fragment parsing has no executor), which is what
//!   the HTML spec requires — the check is "the parser's scripting flag is
//!   on, so the script is created but its 'prepare' step is skipped".
//!
//! # Wiring
//!
//! This file is an unwired island: `element_proto` is a local inside
//! `install_web_apis_inner`, so no sibling module can name it. Two wiring
//! sites, both in `crates/bowser_js/src/bindings.rs`:
//!
//! 1. `lib.rs`: add `mod bindings_dom_extras;` (alphabetically, after
//!    `bindings_dom_exception`).
//! 2. In `install_web_apis_inner`, inside the `with_temp_root(element_proto,
//!    …)` block that installs the element surface (right after the
//!    `insertAdjacentElement` pair, before `matches`):
//!
//!    ```ignore
//!    def_native(heap, element_proto, "toggleAttribute",
//!               crate::bindings_dom_extras::n_toggle_attribute)?;
//!    def_native(heap, element_proto, "insertAdjacentHTML",
//!               crate::bindings_dom_extras::n_insert_adjacent_html)?;
//!    ```
//!
//!    No `remove_context` hook: neither method keeps per-context state (no
//!    host table, no `Gc` handle in Rust), so [`remove_dom_extras_context`]
//!    is a documented no-op kept for the symmetric install/remove contract.
//!
//! [`install_dom_extras`] is the self-installing equivalent for embedders and
//! tests: it resolves the same prototype off the realm's `document` wrapper
//! (the `bindings_custom_el::element_prototype_of` trick) and defines both
//! natives. In a page realm it must run *after* `install_page_web_apis`, i.e.
//! once `global.document` exists.

// This is an unwired island until the two `def_native` lines above land, so
// the install/remove hooks have no callers yet. The attribute `def_native`
// references (`n_toggle_attribute`, `n_insert_adjacent_html`) are `pub(crate)`
// precisely so the wiring site can name them.

use std::cell::RefCell;
use std::rc::Rc;

use crate::bindings::{ApiError, ContextId, apis_rc, arg_to_string, target_node, with_temp_root};
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, Property, Value};
use crate::wtf8::Wtf8;
use bowser_dom::{Document, Namespace, NodeId, NodeKind};

// ---------------------------------------------------------------------------
// Attribute-name validation
// ---------------------------------------------------------------------------

/// The code units the DOM's "validate" step rejects in an attribute name
/// (DOM §1.5: an XML `Name` production, which Chrome's implementation
/// approximates by rejecting the ASCII separators and delimiters plus NUL).
///
/// Probed exhaustively against Chromium 158 by wrapping every code unit
/// `0x00..=0xFF` in `a<unit>b` and calling `toggleAttribute` — the reject
/// set is exactly NUL, tab, LF, FF, CR, space, `/`, `=`, `>` — and spot
/// checks above U+00FF (U+0085, U+00A0, U+2028, U+2029, U+3000, U+FEFF) are
/// all accepted. An empty name is rejected too.
///
/// The engine's own `setAttribute`/`hasAttribute` deliberately do not
/// validate (`bindings.rs` documents that as a known deviation shared with
/// the document API); this module does, because `toggleAttribute` is the one
/// place the spec's `InvalidCharacterError` is cheap to honour and a caller
/// can observe it.
pub(crate) fn is_valid_attribute_name(name: &str) -> bool {
    !name.is_empty()
        && !name.chars().any(|c| {
            matches!(
                c,
                '\u{0}' | '\t' | '\n' | '\u{c}' | '\r' | ' ' | '/' | '=' | '>'
            )
        })
}

fn invalid_name_error(name: &str) -> NativeError {
    // The engine has no throwable `DOMException` seam, so the DOM name
    // travels in a `TypeError` message — the same shape as
    // `createElementNS: InvalidCharacterError: …`.
    NativeError::TypeError(format!(
        "toggleAttribute: InvalidCharacterError: '{name}' is not a valid attribute name."
    ))
}

// ---------------------------------------------------------------------------
// Element.toggleAttribute(name, force)
// ---------------------------------------------------------------------------

/// `Element.toggleAttribute(name, force = undefined)`.
///
/// `force` is read as *absent* when the argument is missing or `undefined`
/// (WebIDL §3.2.5), which is the behaviour Chrome shows — tested both ways:
/// on an element without the attribute `toggleAttribute('k', undefined)`
/// returns `true` and adds it, and on an element with it returns `false` and
/// removes it.
///
/// Like the other element natives, one `WebApis` borrow is taken per step and
/// never held across `arg_to_string` (which runs page script for object
/// arguments).
pub(crate) fn n_toggle_attribute(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let rc = apis_rc(heap, this)?;
    let node = {
        let g = rc.borrow();
        target_node(heap, this, &g)?
    };
    let Some(name_arg) = args.first().copied() else {
        return Err(NativeError::TypeError(
            "toggleAttribute: 1 argument required, but only 0 present".to_owned(),
        ));
    };
    let name = arg_to_string(&mut *heap, name_arg)?;
    if !is_valid_attribute_name(&name) {
        return Err(invalid_name_error(&name));
    }
    // `force` present-but-undefined is absent, per WebIDL and Chrome.
    let force = match args.get(1).copied() {
        None | Some(Value::Undefined) => None,
        Some(v) => Some(v.is_truthy()),
    };
    let doc_rc = rc.borrow().live_document()?;
    let present = {
        let doc = doc_rc.borrow();
        if !matches!(doc.kind(node), NodeKind::Element(_)) {
            // The shared prototype means text/comment/document receivers reach
            // this native; a browser would report the member as missing. Reject
            // loudly instead of silently doing nothing.
            return Err(NativeError::TypeError(
                "toggleAttribute: receiver is not an element".to_owned(),
            ));
        }
        doc.has_attribute(node, &name)
    };
    // `Document::set_attribute` keeps an existing value (it replaces by
    // name), so the "already present, force true" case is a no-op that
    // leaves the value alone — Chrome stores `"v"` unchanged there.
    let result = match force {
        Some(true) => true,
        Some(false) => false,
        None => !present,
    };
    if !result && present {
        // Detach any cached Attr node for this name (DOM: removing an
        // attribute clears the Attr's ownerElement), mirroring
        // `n_remove_attribute`. Must run BEFORE the DOM pair is removed
        // so the hook freezes the LIVE value, not the mint-time slot.
        let key = crate::bindings::attr_cache_key(&doc_rc.borrow(), node, &name);
        crate::bindings::attr_on_attribute_removed(heap, this, &key);
    }
    if result != present {
        if result {
            doc_rc.borrow_mut().set_attribute(node, &name, "");
        } else {
            doc_rc.borrow_mut().remove_attribute(node, &name);
        }
    }
    Ok(Value::Bool(result))
}

// ---------------------------------------------------------------------------
// Element.insertAdjacentHTML(position, html)
// ---------------------------------------------------------------------------

/// The four `insertAdjacentHTML` positions, matched ASCII
/// case-insensitively (DOM §4.4.4). The sibling `insertAdjacentElement`
/// enum in `bindings.rs` is private, so the shape is restated rather than
/// imported.
enum AdjacentPosition {
    BeforeBegin,
    AfterBegin,
    BeforeEnd,
    AfterEnd,
}

fn parse_position(raw: &str) -> Result<AdjacentPosition, NativeError> {
    match raw.to_ascii_lowercase().as_str() {
        "beforebegin" => Ok(AdjacentPosition::BeforeBegin),
        "afterbegin" => Ok(AdjacentPosition::AfterBegin),
        "beforeend" => Ok(AdjacentPosition::BeforeEnd),
        "afterend" => Ok(AdjacentPosition::AfterEnd),
        _ => Err(NativeError::SyntaxError(format!(
            "insertAdjacentHTML: the value provided ('{raw}') is not one of \
             'beforeBegin', 'afterBegin', 'beforeEnd', or 'afterEnd'"
        ))),
    }
}

/// Is `node` an HTML `<template>`? The crate's template-contents convention
/// puts a template's children in a contents fragment, so both the parse target
/// and the insertion point have to know.
fn is_html_template(doc: &Document, node: NodeId) -> bool {
    matches!(
        doc.kind(node),
        NodeKind::Element(d)
            if d.namespace == Namespace::Html && d.tag_name.as_str() == "template"
    )
}

/// What [`insertion_point`] decided, split so the `Document` borrow can end
/// before the template-contents fragment is created (which needs a
/// `borrow_mut`).
enum Placement {
    /// Insert into `parent` before `before` (`None` appends).
    Direct {
        parent: NodeId,
        before: Option<NodeId>,
    },
    /// Insert into the receiver's template contents, before `before`.
    TemplateContents { before: Option<NodeId> },
}

/// Where the parsed nodes land, per DOM §4.4.4. One short `Document` borrow,
/// no mutation.
fn insertion_point(
    doc_rc: &Rc<RefCell<Document>>,
    node: NodeId,
    position: &AdjacentPosition,
) -> Result<Placement, NativeError> {
    let doc = doc_rc.borrow();
    if !matches!(doc.kind(node), NodeKind::Element(_)) {
        // The shared prototype means text/comment/document receivers reach
        // this native (module docs); reject loudly.
        return Err(NativeError::TypeError(
            "insertAdjacentHTML: receiver is not an element".to_owned(),
        ));
    }
    match position {
        AdjacentPosition::BeforeBegin | AdjacentPosition::AfterEnd => {
            let Some(parent) = doc.parent(node) else {
                return Err(no_parent_error());
            };
            // DOM §4.4.4: an outer position on an element whose parent is the
            // document itself is refused — that is why
            // `document.documentElement.insertAdjacentHTML('beforebegin', …)`
            // throws in a browser.
            if matches!(doc.kind(parent), NodeKind::Document) {
                return Err(no_parent_error());
            }
            let before = if matches!(position, AdjacentPosition::BeforeBegin) {
                Some(node)
            } else {
                doc.next_sibling(node)
            };
            Ok(Placement::Direct { parent, before })
        }
        AdjacentPosition::AfterBegin | AdjacentPosition::BeforeEnd => {
            let inner_before = |container: NodeId| {
                if matches!(position, AdjacentPosition::AfterBegin) {
                    doc.first_child(container)
                } else {
                    None
                }
            };
            if is_html_template(&doc, node) {
                // `<template>` children live in the contents fragment; when it
                // does not exist yet there is nothing to insert before.
                match doc.template_contents(node) {
                    Some(contents) => Ok(Placement::TemplateContents {
                        before: inner_before(contents),
                    }),
                    None => Ok(Placement::TemplateContents { before: None }),
                }
            } else {
                Ok(Placement::Direct {
                    parent: node,
                    before: inner_before(node),
                })
            }
        }
    }
}

/// `Element.insertAdjacentHTML(position, html)`.
///
/// Argument conversion follows WebIDL, and the order is observable: the arity
/// check comes first, then `position` and `html` are both converted with
/// `ToString` (so a throwing `toString` on either wins over a bad position
/// keyword), and only then is the position keyword validated. Chromium agrees
/// — `el.insertAdjacentHTML('bogus', Symbol())` throws the Symbol
/// `TypeError`, not the position `SyntaxError`.
///
/// The fragment is parsed once with the receiver as its context element and
/// inserted as a single [`DocumentFragment`](bowser_dom::NodeKind::DocumentFragment)
/// splice, so a `MutationObserver` watching the parent sees one `childList`
/// record carrying every added node, as in a browser.
pub(crate) fn n_insert_adjacent_html(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let rc = apis_rc(heap, this)?;
    let node = {
        let g = rc.borrow();
        target_node(heap, this, &g)?
    };
    if args.len() < 2 {
        return Err(NativeError::TypeError(format!(
            "insertAdjacentHTML: 2 arguments required, but only {} present",
            args.len()
        )));
    }
    // Both arguments convert before the position is validated (WebIDL).
    let raw_position = arg_to_string(&mut *heap, args[0])?;
    let html = arg_to_string(&mut *heap, args[1])?;
    let position = parse_position(&raw_position)?;

    let doc_rc = rc.borrow().live_document()?;
    let placement = insertion_point(&doc_rc, node, &position)?;
    let (insertion_parent, before) = match placement {
        Placement::Direct { parent, before } => (parent, before),
        Placement::TemplateContents { before } => {
            (template_contents_or_create(&doc_rc, node), before)
        }
    };

    // Parse into a detached shallow twin of the receiver: the fragment
    // algorithm takes its tag name, namespace and attributes from the context
    // element, and `clone_node(receiver, false)` is exactly that (children
    // dropped). `set_inner_html` is the engine's supported fragment-parsing
    // entry point, so this reuses the one WHATWG implementation —
    // table/select/p/entity/template rules all come along — instead of a
    // second, hand-rolled parser.
    let (fragment, moved) = {
        let mut doc = doc_rc.borrow_mut();
        let context = doc.clone_node(node, false);
        doc.set_inner_html(context, &html);
        // A `<template>` context parses into its contents fragment.
        let parsed_parent = doc.template_contents(context).unwrap_or(context);
        let parsed = doc.children(parsed_parent);
        let fragment = doc.create_document_fragment();
        for n in &parsed {
            doc.append_child(fragment, *n);
        }
        (fragment, parsed)
    };
    if moved.is_empty() {
        return Ok(Value::Undefined);
    }
    doc_rc
        .borrow_mut()
        .insert_before(insertion_parent, fragment, before);
    // The wrappers' cached `children`/`textContent` and the document wrapper's
    // `head`/`body` pointers all have to catch up.
    let mut touched = Vec::with_capacity(moved.len() + 1);
    touched.push(insertion_parent);
    touched.extend(moved.iter().copied());
    let mut g = rc.borrow_mut();
    crate::bindings::after_dom_mutation_all(heap, &mut g, &touched)?;
    Ok(Value::Undefined)
}

/// The `<template>`'s contents fragment, created when it has none yet.
///
/// The public API has no "create the contents fragment" call, but
/// `set_inner_html` creates it as a side effect of an empty parse (its template
/// branch calls the private `template_contents_fragment`), and the only
/// reachable case here is "no fragment exists", so nothing can be lost.
fn template_contents_or_create(doc_rc: &Rc<RefCell<Document>>, template: NodeId) -> NodeId {
    if let Some(f) = doc_rc.borrow().template_contents(template) {
        return f;
    }
    doc_rc.borrow_mut().set_inner_html(template, "");
    doc_rc
        .borrow()
        .template_contents(template)
        .unwrap_or(template)
}

fn no_parent_error() -> NativeError {
    // Chrome throws `NoModificationAllowedError`; the engine has no throwable
    // `DOMException` seam, so the name travels in the message.
    NativeError::TypeError(
        "insertAdjacentHTML: NoModificationAllowedError: the element has no parent".to_owned(),
    )
}

// ---------------------------------------------------------------------------
// Install / teardown
// ---------------------------------------------------------------------------

/// The two methods this module adds, with the `name`/`length` a browser
/// reports (Chromium 158: `toggleAttribute.length === 1`,
/// `insertAdjacentHTML.length === 2` — neither `insertAdjacentHTML` argument
/// is optional).
// Embedder/test entry points; the page realm installs the two natives
// directly in `bindings.rs`.
#[allow(dead_code)]
const METHODS: [(&str, crate::value::NativeFn, u32); 2] = [
    ("toggleAttribute", n_toggle_attribute, 1),
    ("insertAdjacentHTML", n_insert_adjacent_html, 2),
];

/// Define both methods on `proto`.
///
/// Built with [`new_native_function`](crate::builtin_string_number::new_native_function)
/// rather than `bindings::def_native` purely so `name` and `length` exist:
/// `def_native` leaves both at zero, which would make
/// `Element.prototype.toggleAttribute.length` read `0` where every browser
/// reports `1`, and feature-detection code that inspects those is not rare.
/// The property attributes are the browser's (`writable`, `enumerable`,
/// `configurable` all true — Chrome reports `true,true,true` for
/// `Element.prototype.toggleAttribute`).
#[allow(dead_code)]
fn install_methods(heap: &mut Heap, proto: Gc<Object>) -> Result<(), ApiError> {
    for (name, f, length) in METHODS {
        let func = crate::builtin_string_number::new_native_function(heap, name, f, length)
            .map_err(|_| ApiError::OutOfMemory)?;
        with_temp_root(heap, Value::Object(func), |heap| {
            heap.define_property_str(proto, name, Property::data(Value::Object(func)))
        })?;
    }
    Ok(())
}

/// The realm's shared element prototype: the `[[Prototype]]` of
/// `global.document`, which is the object every node wrapper chains to (the
/// `bindings_custom_el::element_prototype_of` trick — same reasoning, same
/// lookup). Reaching it this way is why no private handle to `element_proto`
/// is needed.
///
/// Returns `None` for a realm with no document wrapper, or one whose prototype
/// is not an object (a bare test heap): there is nothing meaningful to attach
/// an `Element` method to, and inventing a fresh prototype would be an object
/// no wrapper points at.
#[allow(dead_code)]
fn element_prototype_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    let Value::Object(doc) = heap
        .get_property(global, Wtf8::from_str("document"))
        .map(|p| p.value)?
    else {
        return None;
    };
    match heap.get(doc).prototype {
        Value::Object(proto) => Some(proto),
        _ => None,
    }
}

/// Install `Element.prototype.toggleAttribute` and
/// `Element.prototype.insertAdjacentHTML` on the realm's shared element
/// prototype.
///
/// Must run after the realm's document wrapper exists — in a page realm, after
/// `install_page_web_apis`; it answers `ApiError::MissingGlobal` otherwise.
/// Idempotent: re-defining a name overwrites it with an equivalent native, so
/// a double install leaves one own property per name.
#[allow(dead_code)]
pub fn install_dom_extras(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    let Some(proto) = element_prototype_of(heap, global) else {
        return Err(ApiError::MissingGlobal);
    };
    with_temp_root(heap, Value::Object(proto), |heap| {
        install_methods(heap, proto)
    })
}

/// Neither method keeps per-context state (no host table, no `Gc` handle in
/// Rust — the prototype itself is rooted through `global` → `document` →
/// `[[Prototype]]`), so there is nothing to drop. The hook exists so
/// `remove_context` stays symmetric with the other islands.
#[allow(dead_code)]
pub fn remove_dom_extras_context(_ctx: ContextId) {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// The production fixture: a real `Vm` with `install_page_web_apis`, so
    /// `document`, the element prototype and `createElement` are the ones a
    /// page actually gets. `install_page_web_apis` is what wires the DOM, so
    /// the document `Rc` has to be kept alive (`WebApis` holds a `Weak`).
    struct Fx {
        vm: crate::vm::Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
    }

    fn setup(html: &[u8]) -> Fx {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = Document::parse_html(html);
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "Test/1.0")
            .expect("install web apis");
        let Value::Object(global) = vm.eval("globalThis").expect("globalThis") else {
            panic!("globalThis is not an object");
        };
        install_dom_extras(vm.heap_mut(), global, ContextId(ctx)).expect("install dom extras");
        Fx { vm, doc }
    }

    /// A page realm with a `div#a`, `div#b`, `span#c`, `p#p`, `tbody#t` and
    /// an SVG `<svg>`.
    fn page() -> Fx {
        setup(
            b"<html><body>\
              <div id=\"a\"></div>\
              <div id=\"b\"><span id=\"c\">x</span></div>\
              <p id=\"p\"></p>\
              <table id=\"tbl\"><tbody id=\"t\"><tr><td>cell</td></tr></tbody></table>\
              <svg id=\"svg\"><g id=\"g\"></g></svg>\
              </body></html>",
        )
    }

    /// Evaluate and stringify through prefix-concatenation: the w46 harness
    /// pattern (booleans/numbers/strings all come back as a JS string).
    fn s(fx: &mut Fx, src: &str) -> String {
        let expr = format!("'' + ({src})");
        match fx.vm.eval(&expr) {
            Ok(Value::Str(v)) => v.as_wtf8().to_string(),
            Ok(other) => panic!("expected string for {src:?}, got {other:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e}"),
        }
    }

    fn boolean(fx: &mut Fx, src: &str) -> bool {
        match fx.vm.eval(src) {
            Ok(Value::Bool(b)) => b,
            Ok(other) => panic!("expected bool for {src:?}, got {other:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e}"),
        }
    }

    /// The thrown value rendered as `"<ErrorName>: <message>"`-ish text.
    fn throws(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Ok(v) => panic!("{src:?} must throw, returned {v:?}"),
            Err(e) => e.to_string(),
        }
    }

    #[allow(dead_code)]
    fn run(fx: &mut Fx, src: &str) {
        if let Err(e) = fx.vm.eval(src) {
            panic!("eval failed for {src:?}: {e}");
        }
    }

    // -- surface ------------------------------------------------------------

    #[test]
    fn both_methods_are_on_the_element_prototype_with_browser_shape() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "[typeof Element.prototype.toggleAttribute, \
                  typeof Element.prototype.insertAdjacentHTML, \
                  Element.prototype.toggleAttribute.length, \
                  Element.prototype.insertAdjacentHTML.length, \
                  Element.prototype.toggleAttribute.name, \
                  Element.prototype.insertAdjacentHTML.name].join(',')"
            ),
            // Chrome 158 reports exactly these names and lengths; the length
            // is `2` for `insertAdjacentHTML` because neither argument is
            // optional.
            "function,function,1,2,toggleAttribute,insertAdjacentHTML"
        );
        assert!(
            boolean(
                &mut fx,
                "document.getElementById('a').toggleAttribute === \
                 Element.prototype.toggleAttribute"
            ),
            "wrappers must see the prototype member, not an own copy"
        );
    }

    // -- toggleAttribute ----------------------------------------------------

    #[test]
    fn toggle_attribute_toggles_and_returns_boolean() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.getElementById('a'); \
                   var r1 = el.toggleAttribute('hidden'); \
                   var v1 = el.hasAttribute('hidden'); \
                   var raw1 = JSON.stringify(el.getAttribute('hidden')); \
                   var r2 = el.toggleAttribute('hidden'); \
                   var v2 = el.hasAttribute('hidden'); \
                   return [r1, v1, raw1, r2, v2, typeof r1].join(','); \
                 })()"
            ),
            // The added attribute carries the empty string, and both returns
            // are real booleans.
            "true,true,\"\",false,false,boolean"
        );
    }

    #[test]
    fn toggle_attribute_force_coerces_with_to_boolean() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   var out = []; \
                   var cases = [true, 1, 'x', {}, [], -1]; \
                   for (var i = 0; i < cases.length; i++) { \
                     out.push(el.toggleAttribute('k', cases[i]) + ':' + el.hasAttribute('k')); \
                   } \
                   var falsy = [false, 0, '', null, NaN]; \
                   for (var j = 0; j < falsy.length; j++) { \
                     out.push(el.toggleAttribute('k', falsy[j]) + ':' + el.hasAttribute('k')); \
                     el.setAttribute('k', ''); \
                   } \
                   return out.join(','); \
                 })()"
            ),
            "true:true,true:true,true:true,true:true,true:true,true:true,\
             false:false,false:false,false:false,false:false,false:false"
        );
    }

    #[test]
    fn explicit_undefined_force_is_the_toggling_overload() {
        // WebIDL §3.2.5: a supplied `undefined` is absent. Chrome agrees, and
        // this is the case a naive `args[1].is_truthy()` gets wrong.
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   var absent = el.toggleAttribute('k', undefined); \
                   var had = el.hasAttribute('k'); \
                   var again = el.toggleAttribute('k', undefined); \
                   var stillHad = el.hasAttribute('k'); \
                   return [absent, had, again, stillHad].join(','); \
                 })()"
            ),
            "true,true,false,false"
        );
    }

    #[test]
    fn force_true_keeps_a_preexisting_value_and_force_false_removes_it() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   el.setAttribute('k', 'v'); \
                   var r = el.toggleAttribute('k', true); \
                   var kept = JSON.stringify(el.getAttribute('k')); \
                   var r2 = el.toggleAttribute('k', false); \
                   return [r, kept, r2, el.hasAttribute('k')].join(','); \
                 })()"
            ),
            "true,\"v\",false,false"
        );
    }

    #[test]
    fn toggle_attribute_folds_case_on_html_elements_only() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var html = document.createElement('div'); \
                   html.toggleAttribute('MiXeD'); \
                   var svg = document.getElementById('svg'); \
                   svg.toggleAttribute('Mixed'); \
                   return [html.hasAttribute('mixed'), html.hasAttribute('MIXED'), \
                           svg.hasAttribute('Mixed'), svg.hasAttribute('mixed')].join(','); \
                 })()"
            ),
            // `set_attribute` lowercases on HTML elements and keeps the case
            // on foreign ones (the DOM rule the rest of the engine follows).
            "true,true,true,false"
        );
    }

    #[test]
    fn invalid_attribute_names_throw_and_valid_ones_do_not() {
        let mut fx = page();
        // The exact reject set: empty plus the nine separator/delimiter units
        // (module docs).
        let err = throws(
            &mut fx,
            "document.getElementById('a').toggleAttribute('a b')",
        );
        assert!(
            err.contains("InvalidCharacterError") && err.contains("'a b'"),
            "bad message: {err}"
        );
        assert!(
            throws(&mut fx, "document.getElementById('a').toggleAttribute('')")
                .contains("InvalidCharacterError")
        );
        for c in ["a\\tb", "a\\nb", "a\\rb", "a/b", "a=b", "a>b", "a\\u0000b"] {
            let src = format!("document.getElementById('a').toggleAttribute('{c}')");
            assert!(
                throws(&mut fx, &src).contains("InvalidCharacterError"),
                "expected a rejection for {c}"
            );
        }
        // Everything Chrome accepts must be accepted here too.
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   var ok = ['a<b', 'a\\u0022b', \"a'b\", 'a&b', 'a?b', 'a\\\\b', \
                             '1ab', ':ab', '-ab', 'a.b', 'a_b', 'a\\u007fb', 'a\\u00e9b']; \
                   var out = []; \
                   for (var i = 0; i < ok.length; i++) { \
                     out.push(el.toggleAttribute(ok[i])); \
                   } \
                   return out.join(','); \
                 })()"
            ),
            "true,true,true,true,true,true,true,true,true,true,true,true,true"
        );
    }

    #[test]
    fn missing_argument_and_symbol_throw() {
        let mut fx = page();
        assert!(
            throws(&mut fx, "document.getElementById('a').toggleAttribute()")
                .contains("1 argument required")
        );
        // A Symbol goes through the engine's `ToString`, which rejects it.
        assert!(
            throws(
                &mut fx,
                "document.getElementById('a').toggleAttribute(Symbol('s'))"
            )
            .to_lowercase()
            .contains("symbol")
        );
    }

    #[test]
    fn toggle_attribute_on_a_detached_element_and_on_svg() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var d = document.createElement('div'); \
                   var r = d.toggleAttribute('z'); \
                   var svg = document.getElementById('svg'); \
                   var has = typeof svg.toggleAttribute; \
                   var r2 = svg.toggleAttribute('data-x'); \
                   return [r, d.hasAttribute('z'), has, r2, svg.hasAttribute('data-x')].join(','); \
                 })()"
            ),
            "true,true,function,true,true"
        );
    }

    #[test]
    fn toggle_attribute_rejects_non_element_receivers() {
        let mut fx = page();
        // The engine has one element prototype, so text nodes reach the
        // method where Chrome has `undefined`; rejecting is the honest
        // failure (documented divergence).
        let err = throws(&mut fx, "document.createTextNode('x').toggleAttribute('k')");
        assert!(err.contains("not an element"), "bad message: {err}");
    }

    #[test]
    fn toggle_attribute_fires_an_attributes_mutation_record() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   var mo = new MutationObserver(function(){}); \
                   mo.observe(el, {attributes: true, attributeOldValue: true}); \
                   el.toggleAttribute('k'); \
                   el.toggleAttribute('k'); \
                   var rs = mo.takeRecords(); \
                   var out = []; \
                   for (var i = 0; i < rs.length; i++) { \
                     out.push(rs[i].type + ':' + rs[i].attributeName + ':' + String(rs[i].oldValue)); \
                   } \
                   return out.join(','); \
                 })()"
            ),
            // Add then remove: `oldValue` is null for the add (the attribute
            // did not exist) and the empty string for the removal. The DOM
            // bridge records both, so `toggleAttribute` is observable to a
            // MutationObserver exactly like `setAttribute`/`removeAttribute`.
            "attributes:k:null,attributes:k:"
        );
    }

    // -- insertAdjacentHTML -------------------------------------------------

    #[test]
    fn insert_adjacent_html_parses_and_places_at_all_four_positions() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   function box(){ \
                     var s = document.createElement('section'); \
                     var d = document.createElement('div'); \
                     s.appendChild(d); \
                     return [s, d]; \
                   } \
                   var out = []; \
                   var b = box(); b[1].insertAdjacentHTML('beforebegin', '<b>1</b>'); out.push(b[0].innerHTML); \
                   b = box(); b[1].insertAdjacentHTML('afterbegin', '<b>1</b>'); out.push(b[0].innerHTML); \
                   b = box(); b[1].insertAdjacentHTML('beforeend', '<b>1</b>'); out.push(b[0].innerHTML); \
                   b = box(); b[1].insertAdjacentHTML('afterend', '<b>1</b>'); out.push(b[0].innerHTML); \
                   return out.join(' | '); \
                 })()"
            ),
            "<b>1</b><div></div> | <div><b>1</b></div> | \
             <div><b>1</b></div> | <div></div><b>1</b>"
        );
    }

    #[test]
    fn insert_adjacent_html_position_is_case_insensitive() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   el.insertAdjacentHTML('AfterBegin', '<b>x</b>'); \
                   var a = el.innerHTML; \
                   var el2 = document.createElement('div'); \
                   el2.insertAdjacentHTML('BEFOREEND', '<i>y</i>'); \
                   return a + '|' + el2.innerHTML; \
                 })()"
            ),
            "<b>x</b>|<i>y</i>"
        );
    }

    #[test]
    fn insert_adjacent_html_uses_the_parser_not_a_mini_parser() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var out = []; \
                   var tb = document.createElement('tbody'); \
                   tb.insertAdjacentHTML('afterbegin', '<tr><td>q</td></tr>'); \
                   out.push(tb.childNodes.length + '/' + tb.innerHTML); \
                   var p = document.createElement('div'); \
                   p.insertAdjacentHTML('afterbegin', '<p>one<p>two'); \
                   out.push(p.innerHTML); \
                   var ent = document.createElement('div'); \
                   ent.insertAdjacentHTML('afterbegin', '&amp;&lt;'); \
                   out.push(ent.innerHTML); \
                   var cm = document.createElement('div'); \
                   cm.insertAdjacentHTML('afterbegin', '<!--c-->'); \
                   out.push(cm.innerHTML + '/' + cm.childNodes.length); \
                   return out.join(' | '); \
                 })()"
            ),
            // `<tr>` stays in the table (fragment context), the second `<p>`
            // closes the first, entities decode, and a comment counts as a
            // child node.
            "1/<tr><td>q</td></tr> | <p>one</p><p>two</p> | &amp;&lt; | <!--c-->/1"
        );
    }

    #[test]
    fn insert_adjacent_html_appends_text_and_keeps_existing_children_in_order() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   el.innerHTML = '<i>old</i>'; \
                   el.insertAdjacentHTML('afterbegin', '<b>new</b>text'); \
                   var begin = el.innerHTML; \
                   var el2 = document.createElement('div'); \
                   el2.innerHTML = '<i>old</i>'; \
                   el2.insertAdjacentHTML('beforeend', 'tail'); \
                   return begin + ' | ' + el2.innerHTML; \
                 })()"
            ),
            "<b>new</b>text<i>old</i> | <i>old</i>tail"
        );
    }

    #[test]
    fn insert_adjacent_html_parses_scripts_but_never_runs_them() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   globalThis.__hit = 0; \
                   var el = document.createElement('div'); \
                   el.insertAdjacentHTML('afterbegin', '<script>globalThis.__hit = 1<\\/script>'); \
                   return globalThis.__hit + '/' + el.innerHTML; \
                 })()"
            ),
            // The element is created and serialized; its "prepare" step never
            // runs, which is what the HTML spec requires here.
            "0/<script>globalThis.__hit = 1</script>"
        );
    }

    #[test]
    fn insert_adjacent_html_rejects_a_bad_position_naming_all_four() {
        let mut fx = page();
        let err = throws(
            &mut fx,
            "document.createElement('div').insertAdjacentHTML('bogus', 'x')",
        );
        assert!(err.contains("SyntaxError"), "not a SyntaxError: {err}");
        for name in ["beforeBegin", "afterBegin", "beforeEnd", "afterEnd"] {
            assert!(err.contains(name), "message omits {name}: {err}");
        }
        assert!(err.contains("'bogus'"), "message omits the value: {err}");
        // An empty position is just as invalid.
        assert!(
            throws(
                &mut fx,
                "document.createElement('div').insertAdjacentHTML('', 'x')"
            )
            .contains("SyntaxError")
        );
    }

    #[test]
    fn insert_adjacent_html_argument_conversion_order_matches_webidl() {
        let mut fx = page();
        // Arity first, then ToString on both arguments, and only then the
        // position keyword — so a Symbol `html` beats a bad position.
        assert!(
            throws(
                &mut fx,
                "document.createElement('div').insertAdjacentHTML('afterbegin')"
            )
            .contains("2 arguments required")
        );
        let err = throws(
            &mut fx,
            "document.createElement('div').insertAdjacentHTML('bogus', Symbol('s'))",
        );
        assert!(
            err.to_lowercase().contains("symbol"),
            "Symbol must win over the position: {err}"
        );
        // Non-string values convert with ToString rather than being rejected.
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var a = document.createElement('div'); \
                   a.insertAdjacentHTML('afterbegin', 5); \
                   var b = document.createElement('div'); \
                   b.insertAdjacentHTML('afterbegin', null); \
                   var c = document.createElement('div'); \
                   c.insertAdjacentHTML({toString: function(){ return 'afterbegin'; }}, '<i>i</i>'); \
                   return [a.innerHTML, b.innerHTML, String(c.innerHTML)].join('|'); \
                 })()"
            ),
            // `position` stringifies too, so an object yielding `afterbegin` is
            // a legal call, and `html` stringifies before it is parsed.
            "5|null|<i>i</i>"
        );
    }

    #[test]
    fn outer_positions_on_a_parentless_or_document_child_receiver_throw() {
        let mut fx = page();
        let err = throws(
            &mut fx,
            "document.createElement('div').insertAdjacentHTML('beforebegin', '<b>x</b>')",
        );
        assert!(
            err.contains("NoModificationAllowedError"),
            "bad message: {err}"
        );
        assert!(
            throws(
                &mut fx,
                "document.createElement('div').insertAdjacentHTML('afterend', '<b>x</b>')"
            )
            .contains("NoModificationAllowedError")
        );
        // A child of the document node is refused too (the `<html>` case).
        assert!(
            throws(
                &mut fx,
                "document.documentElement.insertAdjacentHTML('beforebegin', '<b>x</b>')"
            )
            .contains("NoModificationAllowedError")
        );
        // ...while an inner position on a parentless receiver works.
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   el.insertAdjacentHTML('afterbegin', '<b>ok</b>'); \
                   return el.innerHTML; \
                 })()"
            ),
            "<b>ok</b>"
        );
        // A DocumentFragment parent is fine (it is not the document node).
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var f = document.createDocumentFragment(); \
                   var el = document.createElement('div'); \
                   f.appendChild(el); \
                   el.insertAdjacentHTML('beforeend', '<b>x</b>'); \
                   el.insertAdjacentHTML('beforebegin', '<i>y</i>'); \
                   var k = f.childNodes; \
                   return [k.length, k[0].nodeName, el.innerHTML].join(':'); \
                 })()"
            ),
            // `beforebegin` put `<i>` into the fragment ahead of the div.
            "2:I:<b>x</b>"
        );
    }

    #[test]
    fn insert_adjacent_html_rejects_non_element_receivers() {
        let mut fx = page();
        let err = throws(
            &mut fx,
            "document.createTextNode('t').insertAdjacentHTML('afterbegin', 'x')",
        );
        assert!(err.contains("not an element"), "bad message: {err}");
    }

    #[test]
    fn insert_adjacent_html_into_a_template_lands_in_its_contents() {
        // A `<template>` receiver inserts into the template's contents
        // fragment (this crate's template-contents convention). Chrome instead
        // puts the nodes in the template element's own child list, which its
        // `innerHTML`/`content` never show — a divergence documented in the
        // module docs, because the crate's convention is the useful one and
        // the crate's `innerHTML` setter already behaves this way.
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var tp = document.createElement('template'); \
                   tp.insertAdjacentHTML('afterbegin', '<b>t</b>'); \
                   return [tp.innerHTML, tp.content.childNodes.length].join('/'); \
                 })()"
            ),
            "<b>t</b>/1"
        );
    }

    #[test]
    fn insert_adjacent_html_into_a_void_or_svg_context() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var br = document.createElement('br'); \
                   br.insertAdjacentHTML('afterbegin', '<i>x</i>'); \
                   var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); \
                   svg.insertAdjacentHTML('afterbegin', '<linearGradient></linearGradient>'); \
                   var g = document.getElementById('g'); \
                   g.insertAdjacentHTML('beforeend', '<rect></rect>'); \
                   return [br.childNodes.length, svg.innerHTML, g.innerHTML].join('|'); \
                 })()"
            ),
            // `<br>` accepts children in this engine (the arena does not model
            // void-element content restrictions on `insertBefore`), foreign tags
            // keep their case, and an SVG `<g>` child lands normally.
            "1|<linearGradient></linearGradient>|<rect></rect>"
        );
    }

    #[test]
    fn insert_adjacent_html_is_one_mutation_record() {
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var el = document.createElement('div'); \
                   var recs = []; \
                   var mo = new MutationObserver(function(rs){ \
                     for (var i = 0; i < rs.length; i++) { \
                       recs.push(rs[i].type + ':' + rs[i].addedNodes.length + ':' + rs[i].removedNodes.length); \
                     } \
                   }); \
                   mo.observe(el, {childList: true}); \
                   el.insertAdjacentHTML('afterbegin', '<b>x</b>y'); \
                   var rs = mo.takeRecords(); \
                   for (var i = 0; i < rs.length; i++) { \
                     recs.push(rs[i].type + ':' + rs[i].addedNodes.length + ':' + rs[i].removedNodes.length); \
                   } \
                   return recs.join(','); \
                 })()"
            ),
            // One record carrying both parsed nodes, as a browser reports it.
            "childList:2:0"
        );
    }

    #[test]
    fn insert_adjacent_html_keeps_wrapper_children_and_text_content_live() {
        // The wrapper caches `children`/`textContent`, so a raw arena splice
        // shows through as stale values unless the natives re-sync. This pins
        // the resync on the insertion parent.
        let mut fx = page();
        assert_eq!(
            s(
                &mut fx,
                "(function(){ \
                   var p = document.getElementById('p'); \
                   p.insertAdjacentHTML('beforeend', '<em>a</em>b'); \
                   var k = p.childNodes; \
                   return [k.length, k[0].nodeName, k[1].nodeName, p.textContent].join(','); \
                 })()"
            ),
            // The resync is what makes these read the post-insert tree.
            // (`firstChild`/`lastChild` are parse-shim-only names in this
            // engine — never installed on the production prototype — so the
            // `childNodes` index is used instead. Likewise `children` is not
            // read: this engine's wrapper `children` lists every child node
            // rather than elements only, a pre-existing `sync_props`
            // divergence, not this module's to change.)
            "2,EM,#text,ab"
        );
    }

    #[test]
    fn install_is_idempotent_and_keeps_one_own_property_per_name() {
        let mut fx = page();
        let names = s(
            &mut fx,
            "Object.getOwnPropertyNames(Element.prototype).filter(function(n){ \
               return n === 'toggleAttribute' || n === 'insertAdjacentHTML'; \
             }).join(',')",
        );
        assert_eq!(names, "toggleAttribute,insertAdjacentHTML");
        // Re-install: the defines overwrite in place rather than appending.
        let Value::Object(global) = fx.vm.eval("globalThis").expect("globalThis") else {
            panic!("globalThis is not an object");
        };
        install_dom_extras(fx.vm.heap_mut(), global, ContextId(1)).expect("reinstall");
        assert_eq!(
            s(
                &mut fx,
                "Object.getOwnPropertyNames(Element.prototype).filter(function(n){ \
                   return n === 'toggleAttribute' || n === 'insertAdjacentHTML'; \
                 }).join(',')"
            ),
            "toggleAttribute,insertAdjacentHTML"
        );
        assert!(boolean(
            &mut fx,
            "document.createElement('div').toggleAttribute('still-works')"
        ));
    }

    #[test]
    fn install_without_a_document_wrapper_reports_missing_global() {
        // A bare heap with an empty global: there is no element prototype to
        // attach to, so the install fails loudly instead of minting a
        // prototype no wrapper points at.
        let mut heap = crate::gc::Heap::new();
        let global = heap
            .alloc_object(Object::new(crate::value::ObjectKind::Ordinary))
            .expect("alloc global");
        assert!(matches!(
            install_dom_extras(&mut heap, global, ContextId(1)),
            Err(ApiError::MissingGlobal)
        ));
    }

    #[test]
    fn remove_dom_extras_context_is_a_no_op_without_breaking_the_surface() {
        let mut fx = page();
        remove_dom_extras_context(ContextId(1));
        assert!(boolean(
            &mut fx,
            "document.createElement('div').toggleAttribute('after-teardown')"
        ));
    }
}
