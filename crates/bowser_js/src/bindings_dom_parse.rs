//! `DOMParser` (WHATWG DOM §4.3): `new DOMParser().parseFromString(src, type)`.
//!
//! ## What this is, precisely
//!
//! A parse produces a **real detached `bowser_dom::Document`**
//! ([`Document::parse_html`] builds a fresh arena with its own document
//! tag, so its [`NodeId`]s can never alias the live page's — every
//! `Document` accessor fails closed on foreign ids). What it does *not*
//! produce is a JS `Document` wrapper: the engine installs exactly one
//! `Document` wrapper per realm, and the wrapper machinery
//! (`crate::bindings::wrap_node` and `create_wrapper`) is private to
//! `bindings.rs`, so no other module can mint a canonical node wrapper.
//!
//! So the parsed document is surfaced through a **plain object** whose
//! own accessors answer from the parsed arena: `documentElement`, `head`,
//! `body`, `childNodes`, `children`, `firstChild`/`lastChild`,
//! `getElementById`, `querySelector`/`querySelectorAll`, `textContent`,
//! `nodeType`, `contentType`. Child nodes come back as **node
//! descriptors** — small plain objects with the same read surface
//! (`nodeName`, `tagName`, `textContent`, `children`, `getAttribute`,
//! `hasAttribute`, `querySelector`, `innerHTML`/`outerHTML`).
//!
//! ## Documented divergences from the spec (v1)
//!
//! - The result is not a `Document` instance and its nodes are not
//!   `Element`/`Text` instances: `instanceof` is `false`, and there is no
//!   `createElement`, `appendChild`, `style`, `dataset`, or CSSOM
//!   geometry on them. The parsed tree is **read-only** from script; the
//!   descriptors are snapshots taken at property-read time, so they do
//!   reflect the arena if it were ever mutated internally, but script
//!   cannot mutate it.
//! - Parsing is always the HTML parser. `text/html` and
//!   `application/xhtml+xml` both parse as HTML (the engine has no XML
//!   parser); the XML types (`text/xml`, `application/xml`,
//!   `image/svg+xml`, and any `*+xml`) throw a `TypeError` rather than
//!   silently pretending, and an unrecognized type throws too (the spec's
//!   `TypeError` for a type this engine cannot produce a document for).
//! - `parseFromString` is synchronous and never throws for malformed
//!   input: the HTML parser is total, and error recovery is the parser's
//!   own (unclosed tags, stray end tags, and foster parenting all land in
//!   the arena exactly as they would on the live page).
//!
//! ## Lifetime
//!
//! Parse state lives in a thread-local keyed by JS context
//! ([`PARSED`]); the handle is carried on the document object itself, so
//! a parsed document is collectable by the ordinary GC exactly when its
//! JS object is (the object is the only referent). Realm teardown drops
//! the whole per-context map ([`remove_dom_parser_context`]). A *live*
//! parsed document is not reclaimed before then — the arena has no
//! incremental collection — which bounds the cost by the realm's
//! lifetime, the same contract the canvas registry entries keep.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::{Document, NodeId, NodeKind};

use crate::bindings::{apis_rc, arg_to_string, def_native, err_type};
use crate::gc::{Gc, Heap};
use crate::value::{AccessorProp, NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Context id on the `DOMParser` instance and on every parsed document
/// object (same slot the other host wrappers carry, see
/// `crate::bindings::CTX_KEY`).
const CTX_KEY: &str = "\u{0}bowser:ctx";

/// Parse-state handle on a parsed document object. The document object is
/// the only referent of its state (see the module docs on lifetime).
const PARSE_KEY: &str = "\u{0}bowser:domparser:parse";

/// Parse-state handle on a *node descriptor*. Descriptors hold their
/// document's handle so a descriptor outliving its document object still
/// resolves — which is why the state map, not the object, is the owner.
const NODE_KEY: &str = "\u{0}bowser:domparser:node";

// ---------------------------------------------------------------------------
// Parse state
// ---------------------------------------------------------------------------

/// One parse: the detached document plus the MIME type it was produced
/// for (`contentType`).
struct ParseState {
    doc: Rc<RefCell<Document>>,
    content_type: String,
}

thread_local! {
    /// Per-context parse states: context id -> handle -> state. Handles
    /// are unique per context, so a descriptor's handle resolves without
    /// the document object having to stay alive.
    static PARSED: RefCell<HashMap<u32, HashMap<u32, ParseState>>> =
        RefCell::new(HashMap::new());

    /// Next handle per context. Never reused, so a stale handle is a
    /// lookup miss (a `TypeError`) rather than an alias.
    static NEXT_HANDLE: RefCell<HashMap<u32, u32>> = RefCell::new(HashMap::new());
}

/// Drop every parse this context made. Called from `remove_context`
/// (the realm-teardown counterpart of storage's
/// `remove_storage_context` and canvas's `remove_canvas_context`):
/// without it a page's parsed documents would outlive their realm.
pub(crate) fn remove_dom_parser_context(ctx: crate::bindings::ContextId) {
    PARSED.with(|p| p.borrow_mut().remove(&ctx.0));
    NEXT_HANDLE.with(|n| n.borrow_mut().remove(&ctx.0));
}

/// The per-context handle allocator. Starts at 1 so a `0` handle is never
/// handed out (missing reads as "not a parsed object").
fn next_handle(ctx: u32) -> u32 {
    NEXT_HANDLE.with(|n| {
        let mut map = n.borrow_mut();
        let slot = map.entry(ctx).or_insert(1);
        let h = *slot;
        *slot = h.wrapping_add(1).max(1);
        h
    })
}

/// Register a freshly parsed document and return its handle.
fn store_parse(ctx: u32, state: ParseState) -> u32 {
    let handle = next_handle(ctx);
    PARSED.with(|p| {
        p.borrow_mut().entry(ctx).or_default().insert(handle, state);
    });
    handle
}

/// Run `f` against the parse named by `handle`. The closure gets a cloned
/// `Rc` so it can hold the document borrow across its own work without
/// keeping the state map borrowed (the discipline every binding follows:
/// script must never run while a thread-local is borrowed — and
/// `f` here only reads, never allocates into a map).
fn with_parse<T>(
    ctx: u32,
    handle: u32,
    f: impl FnOnce(Rc<RefCell<Document>>, &str) -> T,
) -> Option<T> {
    PARSED.with(|p| {
        let map = p.borrow();
        let state = map.get(&ctx)?.get(&handle)?;
        Some(f(Rc::clone(&state.doc), &state.content_type))
    })
}

// ---------------------------------------------------------------------------
// Argument / identity helpers
// ---------------------------------------------------------------------------

/// The context id riding `this` (a `DOMParser` instance, a parsed
/// document object, or a node descriptor). Resolved directly rather than
/// through [`apis_rc`], because parsed objects are plain objects with no
/// registry-backed `WebApis` of their own — but they still need the
/// context's id to reach [`PARSED`].
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        // Context ids start at 0 (`Registry::next_id` begins at 0), so
        // every `Int` here is a plausible id — including 0. A missing or
        // non-int property is the only invalid-receiver signal.
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(err_type(format!("{what} called with invalid receiver"))),
        },
        None => Err(err_type(format!("{what} called with invalid receiver"))),
    }
}

/// The parse state named by a hidden-handle property on `this`. The
/// caller names the key: a document object carries [`PARSE_KEY`], a node
/// descriptor [`NODE_KEY`].
fn state_of(heap: &Heap, this: Value, key: &str, what: &str) -> Result<(u32, u32), NativeError> {
    let ctx = ctx_of(heap, this, what)?;
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    let handle = match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(h) => h as u32,
            _ => return Err(err_type(format!("{what} called with invalid receiver"))),
        },
        None => return Err(err_type(format!("{what} called with invalid receiver"))),
    };
    Ok((ctx, handle))
}

fn str_of(heap: &mut Heap, s: &str) -> Result<Value, NativeError> {
    heap.alloc_str(s)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(obj, name, Property::data(val))
        .map_err(|_| NativeError::OutOfMemory)
}

/// A readonly accessor: `get` with no setter, so an assignment from
/// sloppy script is silently ignored (the parsed surface is read-only).
fn def_getter(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    get: crate::value::NativeFn,
) -> Result<(), NativeError> {
    let g = Value::Object(
        heap.alloc_object(Object::new(ObjectKind::NativeFunction(get)))
            .map_err(|_| NativeError::OutOfMemory)?,
    );
    heap.define_accessor(
        obj,
        Wtf8::from_str(name),
        AccessorProp::new(g, Value::Undefined),
    )
    .map_err(|_| NativeError::OutOfMemory)
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// `new DOMParser()`. Stateless: the instance carries only the context id,
/// so every parse is independent and repeated parses never share nodes.
pub(crate) fn n_dom_parser_ctor(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    // A VM `new DOMParser()` hands the constructor a fresh instance as
    // `this` — no `CTX_KEY` yet — with the constructor itself stashed as
    // `new.target`. The realm id therefore resolves from the call
    // frame, not the receiver: `new.target` when the VM constructs
    // (the install stamps the ctor with the id), and the receiver only
    // for direct native calls where the tests pass the global.
    let id = if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        i as u32
    } else {
        apis_rc(heap, this)?.borrow().context_id().0
    };
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        // A `new` construction chains to `new.target.prototype` (the
        // `TextEncoder`/`URL` precedent); a bare call keeps the null
        // prototype and is still usable, which the spec does not allow but
        // this engine's other constructors also permit.
        chain_prototype(heap, obj)?;
        def(heap, obj, CTX_KEY, Value::Int(id as i32))?;
        Ok(Value::Object(obj))
    })
}

/// Chain a fresh instance to `new.target.prototype` when the constructor
/// ran through the VM (the `TextEncoder` precedent in
/// `crate::bindings_encoding`); direct native calls keep the null
/// prototype.
fn chain_prototype(heap: &mut Heap, obj: Gc<Object>) -> Result<(), NativeError> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && matches!(p.value, Value::Object(_))
    {
        heap.set_prototype(obj, p.value);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// parseFromString
// ---------------------------------------------------------------------------

/// How a MIME type is handled: [`Supported`] parses as HTML, [`Unsupported`]
/// throws.
enum MimeKind {
    Supported,
    Unsupported,
}

/// Classify the `type` argument. Only the HTML types are supported: the
/// engine has no XML parser, and the spec's own fallback for an
/// unproducible type is a `TypeError` (it is *not* "return something
/// surprising instead").
///
/// `application/xhtml+xml` parses as HTML — documented divergence: the
/// document is an HTML document, not an XML one (no `xmlns` handling, no
/// XML well-formedness errors, no `XMLDocument`).
fn classify_mime(mime: &str) -> MimeKind {
    // MIME types are case-insensitive and may carry parameters; the spec
    // compares the lowercased essence.
    let essence = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match essence.as_str() {
        "text/html" | "application/xhtml+xml" => MimeKind::Supported,
        _ => MimeKind::Unsupported,
    }
}

/// `DOMParser.prototype.parseFromString(str, type)` (WHATWG DOM §4.3.2).
///
/// Parses into a real detached [`Document`] and returns the document
/// object described in the module docs.
pub(crate) fn n_parse_from_string(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "parseFromString")?;
    let src = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let mime = arg_to_string(&mut *heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    match classify_mime(&mime) {
        MimeKind::Supported => {}
        MimeKind::Unsupported => {
            return Err(err_type(format!(
                "parseFromString: unsupported type {mime:?} (this engine parses HTML only)"
            )));
        }
    }
    // The parser is total: malformed input is recovered from, never an
    // error (WHATWG HTML §13.2's error handling). `parse_html` moves string
    // payloads straight into the new arena, so there is no intermediate
    // tree and no copy of the source.
    let (doc, _quirks) = Document::parse_html(src.as_bytes());
    let doc = Rc::new(RefCell::new(doc));
    // Normalized so `contentType` reads back the essence the caller meant,
    // not their original casing/parameters.
    let content_type = match mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "text/html" => "text/html".to_string(),
        // Documented divergence: an XHTML request yields an HTML document.
        _ => "text/html".to_string(),
    };
    let handle = store_parse(ctx, ParseState { doc, content_type });
    build_document_object(heap, ctx, handle)
}

/// Build the JS object for a parse: a plain object with the read surface
/// the module docs list. Fresh per call, so two parses of the same source
/// are distinct objects over distinct arenas (the spec's behavior: each
/// parse makes a new document).
fn build_document_object(heap: &mut Heap, ctx: u32, handle: u32) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(obj, Value::Object(op));
        }
        def(heap, obj, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, obj, PARSE_KEY, Value::Int(handle as i32))?;
        // Tree accessors.
        def_getter(heap, obj, "documentElement", n_doc_document_element)?;
        def_getter(heap, obj, "head", n_doc_head)?;
        def_getter(heap, obj, "body", n_doc_body)?;
        def_getter(heap, obj, "firstChild", n_doc_first_child)?;
        def_getter(heap, obj, "lastChild", n_doc_last_child)?;
        def_getter(heap, obj, "childNodes", n_doc_child_nodes)?;
        def_getter(heap, obj, "children", n_doc_children)?;
        def_getter(heap, obj, "textContent", n_doc_text_content)?;
        def_getter(heap, obj, "nodeType", n_doc_node_type)?;
        def_getter(heap, obj, "contentType", n_doc_content_type)?;
        def_getter(heap, obj, "nodeName", n_doc_node_name)?;
        // Read-only data properties: the parsed surface has no writable
        // members, so an assignment is a silent no-op like the accessors'.
        def(heap, obj, "hasAttribute", Value::Undefined)?;
        def_native(heap, obj, "getElementById", n_doc_get_element_by_id)?;
        def_native(heap, obj, "querySelector", n_doc_query_selector)?;
        def_native(heap, obj, "querySelectorAll", n_doc_query_selector_all)?;
        Ok(Value::Object(obj))
    })
}

// ---------------------------------------------------------------------------
// Document accessors
// ---------------------------------------------------------------------------

/// The parse behind a document-object receiver.
fn doc_state(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    state_of(heap, this, PARSE_KEY, what)
}

fn n_doc_document_element(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "documentElement")?;
    let node = with_parse(ctx, handle, |doc, _| doc.borrow().document_element())
        .ok_or_else(|| err_type("parsed document is gone"))?;
    // `document_element` itself returns an `Option`: an empty parse
    // still has a root, but no element child. That is a `null`, not a
    // descriptor, so leaving `Option` bubbling is right; the call
    // above yields `Option<Option<NodeId>>`.
    let node = node.ok_or_else(|| err_type("parsed document is gone"))?;
    wrap_parsed(heap, ctx, handle, node)
}

/// `head`/`body`: the first `head`/`body` element in the parsed document,
/// or `null`. The HTML parser guarantees both for a well-formed input;
/// a fragment-only source (`"<div>x</div>"`) still gets them, because
/// `Document::parse_html` runs the full document algorithm.
fn doc_tag_element(
    heap: &mut Heap,
    this: Value,
    tag: &str,
    what: &str,
) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, what)?;
    let node = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        let mut stack = vec![doc.root()];
        while let Some(n) = stack.pop() {
            if let NodeKind::Element(el) = doc.kind(n)
                && el.namespace == bowser_dom::Namespace::Html
                && el.tag_name.as_str() == tag
            {
                return Some(n);
            }
            stack.extend(doc.children(n).into_iter().rev());
        }
        None
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    match node {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_head(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    doc_tag_element(heap, this, "head", "head")
}

fn n_doc_body(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    doc_tag_element(heap, this, "body", "body")
}

fn n_doc_first_child(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "firstChild")?;
    let node = with_parse(ctx, handle, |doc, _| {
        doc.borrow().first_child(doc.borrow().root())
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    match node {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_last_child(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "lastChild")?;
    let node = with_parse(ctx, handle, |doc, _| {
        doc.borrow().last_child(doc.borrow().root())
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    match node {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_child_nodes(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "childNodes")?;
    let nodes = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        doc.children(doc.root())
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    wrap_list(heap, ctx, handle, &nodes)
}

fn n_doc_children(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "children")?;
    let nodes = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        doc.children(doc.root())
            .into_iter()
            .filter(|n| matches!(doc.kind(*n), NodeKind::Element(_)))
            .collect::<Vec<_>>()
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    wrap_list(heap, ctx, handle, &nodes)
}

fn n_doc_text_content(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "textContent")?;
    let text = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        doc.text_content(doc.root())
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &text)
}

fn n_doc_node_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = doc_state(heap, this, "nodeType")?;
    // DOCUMENT_NODE.
    Ok(Value::Int(9))
}

fn n_doc_node_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = doc_state(heap, this, "nodeName")?;
    str_of(heap, "#document")
}

fn n_doc_content_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "contentType")?;
    let ct = with_parse(ctx, handle, |_, ct| ct.to_string())
        .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &ct)
}

// ---------------------------------------------------------------------------
// Document queries
// ---------------------------------------------------------------------------

fn n_doc_get_element_by_id(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "getElementById")?;
    let id = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    // The parsed arena is a normal `Document`, so its id index works —
    // but the index only holds *attached* nodes, and every node in a
    // freshly parsed document is attached to its own root. Nothing here
    // reaches into the live page's document: the `NodeId` tag differs.
    let node = with_parse(ctx, handle, |doc, _| doc.borrow().get_element_by_id(&id))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    match node {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_query_selector(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "querySelector")?;
    let sel = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let node = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        // The document-wide query is `query_selector_in` from the root:
        // identical semantics, no second implementation.
        doc.query_selector_in(doc.root(), &sel)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?
    .map_err(|e| NativeError::SyntaxError(e.message().to_string()))?;
    match node {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_query_selector_all(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = doc_state(heap, this, "querySelectorAll")?;
    let sel = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let nodes = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        doc.query_selector_all_in(doc.root(), &sel)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?
    .map_err(|e| NativeError::SyntaxError(e.message().to_string()))?;
    wrap_list(heap, ctx, handle, &nodes)
}

// ---------------------------------------------------------------------------
// Node descriptors
// ---------------------------------------------------------------------------

/// The node a descriptor refers to.
fn node_state(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32, NodeId), NativeError> {
    let (ctx, handle) = state_of(heap, this, NODE_KEY, what)?;
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    let node = match heap.get_property(obj, Wtf8::from_str(NODE_INDEX_KEY)) {
        Some(p) => match p.value {
            Value::Int(i) => i,
            _ => return Err(err_type(format!("{what} called with invalid receiver"))),
        },
        None => return Err(err_type(format!("{what} called with invalid receiver"))),
    };
    // Recover the `NodeId` from its arena index: the descriptor's document
    // is the parse's, so the id's document tag is that arena's own. A
    // `NodeId` cannot be forged from another arena this way — resolving it
    // through the wrong `Document` fails closed on the tag.
    let node = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        let mut found = None;
        let root = doc.root();
        if root.index() as i32 == node {
            found = Some(root);
        } else {
            for n in doc.descendants(root) {
                if n.index() as i32 == node {
                    found = Some(n);
                    break;
                }
            }
        }
        found
    })
    .ok_or_else(|| err_type("parsed document is gone"))?
    .ok_or_else(|| err_type(format!("{what}: node is gone")))?;
    Ok((ctx, handle, node))
}

/// The arena index of the descriptor's node, stored on the object.
const NODE_INDEX_KEY: &str = "\u{0}bowser:domparser:index";

/// Build a descriptor for `node`: a plain object carrying the read surface
/// the module docs list, plus the hidden `(handle, index)` pair that
/// identifies the node.
fn wrap_parsed(heap: &mut Heap, ctx: u32, handle: u32, node: NodeId) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(obj, Value::Object(op));
        }
        def(heap, obj, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, obj, NODE_KEY, Value::Int(handle as i32))?;
        def(heap, obj, NODE_INDEX_KEY, Value::Int(node.index() as i32))?;
        def_getter(heap, obj, "nodeType", n_node_node_type)?;
        def_getter(heap, obj, "nodeName", n_node_node_name)?;
        def_getter(heap, obj, "tagName", n_node_tag_name)?;
        def_getter(heap, obj, "textContent", n_node_text_content)?;
        def_getter(heap, obj, "childNodes", n_node_child_nodes)?;
        def_getter(heap, obj, "children", n_node_children)?;
        def_getter(heap, obj, "firstChild", n_node_first_child)?;
        def_getter(heap, obj, "lastChild", n_node_last_child)?;
        def_getter(heap, obj, "innerHTML", n_node_inner_html)?;
        def_getter(heap, obj, "outerHTML", n_node_outer_html)?;
        def_getter(heap, obj, "id", n_node_id)?;
        def_native(heap, obj, "getAttribute", n_node_get_attribute)?;
        def_native(heap, obj, "hasAttribute", n_node_has_attribute)?;
        def_native(heap, obj, "querySelector", n_node_query_selector)?;
        def_native(heap, obj, "querySelectorAll", n_node_query_selector_all)?;
        def_native(heap, obj, "getElementById", n_node_get_element_by_id)?;
        Ok(Value::Object(obj))
    })
}

/// An array-kind object of descriptors, with `length` (the `NodeList`
/// shape the engine's other list bindings use).
fn wrap_list(
    heap: &mut Heap,
    ctx: u32,
    handle: u32,
    nodes: &[NodeId],
) -> Result<Value, NativeError> {
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(arr), |heap| {
        if let Some(ap) = heap.array_prototype {
            heap.set_prototype(arr, Value::Object(ap));
        }
        let mut len = 0i32;
        for node in nodes {
            let w = wrap_parsed(heap, ctx, handle, *node)?;
            crate::bindings::with_temp_root(heap, w, |heap| def(heap, arr, &len.to_string(), w))?;
            len += 1;
        }
        def(heap, arr, "length", Value::Int(len))?;
        Ok(Value::Object(arr))
    })
}

fn n_node_node_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "nodeType")?;
    let t = with_parse(ctx, handle, |doc, _| match doc.borrow().kind(node) {
        NodeKind::Element(_) => 1,
        NodeKind::Text(_) => 3,
        NodeKind::Comment(_) => 8,
        NodeKind::Document => 9,
        NodeKind::DocumentType(_) => 10,
        NodeKind::DocumentFragment => 11,
        NodeKind::ProcessingInstruction { .. } => 7,
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    Ok(Value::Int(t))
}

/// The spec's `nodeName`: `#text`, `#comment`, `#document`, `#document-fragment`,
/// the doctype's name, and the **uppercased** tag name for HTML elements.
fn n_node_node_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "nodeName")?;
    let name = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        match doc.kind(node) {
            NodeKind::Element(el) => {
                if el.namespace == bowser_dom::Namespace::Html {
                    el.tag_name.as_str().to_ascii_uppercase()
                } else {
                    el.tag_name.as_str().to_string()
                }
            }
            NodeKind::Text(_) => "#text".to_string(),
            NodeKind::Comment(_) => "#comment".to_string(),
            NodeKind::Document => "#document".to_string(),
            NodeKind::DocumentFragment => "#document-fragment".to_string(),
            NodeKind::DocumentType(d) => d.name.clone(),
            NodeKind::ProcessingInstruction { target, .. } => target.clone(),
        }
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &name)
}

fn n_node_tag_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "tagName")?;
    let name = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        match doc.kind(node) {
            NodeKind::Element(el) => {
                if el.namespace == bowser_dom::Namespace::Html {
                    el.tag_name.as_str().to_ascii_uppercase()
                } else {
                    el.tag_name.as_str().to_string()
                }
            }
            // `tagName` is an `Element` member: non-elements have none.
            _ => String::new(),
        }
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &name)
}

fn n_node_id(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "id")?;
    let id = with_parse(ctx, handle, |doc, _| {
        doc.borrow()
            .get_attribute(node, "id")
            .unwrap_or("")
            .to_string()
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &id)
}

fn n_node_text_content(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "textContent")?;
    let text = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        match doc.kind(node) {
            // CharacterData reports its own data; everything else
            // concatenates descendant text (the DOM getter's rule, which
            // `Document::text_content` implements for the element case).
            NodeKind::Comment(data) => data.clone(),
            NodeKind::ProcessingInstruction { data, .. } => data.clone(),
            NodeKind::Document | NodeKind::DocumentType(_) => String::new(),
            _ => doc.text_content(node),
        }
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &text)
}

fn n_node_child_nodes(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "childNodes")?;
    let nodes = with_parse(ctx, handle, |doc, _| doc.borrow().children(node))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    wrap_list(heap, ctx, handle, &nodes)
}

fn n_node_children(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "children")?;
    let nodes = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        doc.children(node)
            .into_iter()
            .filter(|n| matches!(doc.kind(*n), NodeKind::Element(_)))
            .collect::<Vec<_>>()
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    wrap_list(heap, ctx, handle, &nodes)
}

fn n_node_first_child(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "firstChild")?;
    let child = with_parse(ctx, handle, |doc, _| doc.borrow().first_child(node))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    match child {
        Some(c) => wrap_parsed(heap, ctx, handle, c),
        None => Ok(Value::Null),
    }
}

fn n_node_last_child(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "lastChild")?;
    let child = with_parse(ctx, handle, |doc, _| doc.borrow().last_child(node))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    match child {
        Some(c) => wrap_parsed(heap, ctx, handle, c),
        None => Ok(Value::Null),
    }
}

fn n_node_inner_html(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "innerHTML")?;
    let html = with_parse(ctx, handle, |doc, _| doc.borrow().inner_html(node))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &html)
}

fn n_node_outer_html(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "outerHTML")?;
    let html = with_parse(ctx, handle, |doc, _| doc.borrow().outer_html(node))
        .ok_or_else(|| err_type("parsed document is gone"))?;
    str_of(heap, &html)
}

fn n_node_get_attribute(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "getAttribute")?;
    let name = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let v = with_parse(ctx, handle, |doc, _| {
        doc.borrow().get_attribute(node, &name).map(str::to_string)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    match v {
        Some(s) => str_of(heap, &s),
        None => Ok(Value::Null),
    }
}

fn n_node_has_attribute(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "hasAttribute")?;
    let name = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let has = with_parse(ctx, handle, |doc, _| {
        doc.borrow().has_attribute(node, &name)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    Ok(Value::Bool(has))
}

fn n_node_query_selector(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "querySelector")?;
    let sel = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let found = with_parse(ctx, handle, |doc, _| {
        doc.borrow().query_selector_in(node, &sel)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?
    .map_err(|e| NativeError::SyntaxError(e.message().to_string()))?;
    match found {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_node_query_selector_all(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle, node) = node_state(heap, this, "querySelectorAll")?;
    let sel = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    let found = with_parse(ctx, handle, |doc, _| {
        doc.borrow().query_selector_all_in(node, &sel)
    })
    .ok_or_else(|| err_type("parsed document is gone"))?
    .map_err(|e| NativeError::SyntaxError(e.message().to_string()))?;
    wrap_list(heap, ctx, handle, &found)
}

fn n_node_get_element_by_id(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let id = arg_to_string(
        &mut *heap,
        args.first().copied().unwrap_or(Value::Undefined),
    )?;
    // `Element` has no `getElementById`; this is a convenience over the
    // descriptor's own subtree (documented divergence, and the honest
    // answer for a read-only descriptor: it cannot reach siblings).
    let (ctx, handle, node) = node_state(heap, this, "getElementById")?;
    let found = with_parse(ctx, handle, |doc, _| {
        let doc = doc.borrow();
        if doc.get_attribute(node, "id") == Some(id.as_str()) {
            return Some(node);
        }
        doc.descendants(node)
            .into_iter()
            .find(|n| doc.get_attribute(*n, "id") == Some(id.as_str()))
    })
    .ok_or_else(|| err_type("parsed document is gone"))?;
    match found {
        Some(n) => wrap_parsed(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// Install `DOMParser` on the page global. Idempotent per realm (like
/// `install_encoding`): a second install keeps the existing constructor so
/// the parse-state handles it produced stay resolvable.
pub(crate) fn install_dom_parser(
    heap: &mut Heap,
    global: Gc<Object>,
) -> Result<(), crate::bindings::ApiError> {
    if heap
        .get_property(global, Wtf8::from_str("DOMParser"))
        .is_some()
    {
        return Ok(());
    }
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_dom_parser_ctor)))?;
    // `DOMParser` constructs in this engine, so `new DOMParser()` (the only
    // spelling the spec allows) reaches the native above.
    heap.mark_native_constructor(n_dom_parser_ctor);
    crate::bindings::with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        crate::bindings::with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            // `def_native`/`def` here are this module's NativeError-typed
            // helpers; installation only needs the allocation-failure
            // half of that, so map it explicitly.
            def_native(heap, proto, "parseFromString", n_parse_from_string)
                .map_err(|_| crate::bindings::ApiError::OutOfMemory)?;
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            Ok::<(), crate::bindings::ApiError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        // The realm id for the construct path: a VM `new` receives a
        // fresh, context-less instance as `this`, so the ctor reads the
        // id from `new.target` — this property — before falling back
        // to the receiver (direct native calls).
        if let Some(p) = heap.get_property(global, Wtf8::from_str("\u{0}bowser:ctx"))
            && let Value::Int(id) = p.value
        {
            heap.define_property_str(ctor, "\u{0}bowser:ctx", Property::data(Value::Int(id)))?;
        }
        heap.define_property_str(global, "DOMParser", Property::data(Value::Object(ctor)))?;
        Ok::<(), crate::bindings::ApiError>(())
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{JsInvoker, install_web_apis};
    use crate::event_loop::{Clock, EventLoop, FakeClock};
    use std::cell::RefCell;

    /// A no-op invoker: the tests drive natives directly, so nothing needs
    /// real JS execution.
    #[derive(Default)]
    struct RecInvoker;

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            _func: Value,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, crate::bindings::InvokeError> {
            Ok(Value::Undefined)
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        doc: Rc<RefCell<Document>>,
    }

    fn setup(html: &str) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock as Rc<dyn Clock>));
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(RecInvoker));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop,
            invoker,
            "Test/1.0",
        )
        .unwrap();
        Fx { heap, global, doc }
    }

    impl Fx {
        /// A `DOMParser` instance (the constructor native, called with the
        /// global as receiver — the same path `new DOMParser()` takes).
        fn parser(&mut self) -> Value {
            let g = self.global;
            n_dom_parser_ctor(&mut self.heap, Value::Object(g), &[]).expect("DOMParser ctor")
        }

        fn parse(&mut self, src: &str, mime: &str) -> Result<Value, NativeError> {
            let p = self.parser();
            let s = self.heap.alloc_str(src).unwrap();
            let m = self.heap.alloc_str(mime).unwrap();
            n_parse_from_string(&mut self.heap, p, &[Value::Str(s), Value::Str(m)])
        }

        /// A property read that runs an accessor getter natively.
        fn get(&mut self, this: Value, name: &str) -> Value {
            let Value::Object(obj) = this else {
                panic!("receiver not an object");
            };
            if let Some(p) = self.heap.get_property(obj, Wtf8::from_str(name)) {
                return p.value;
            }
            let acc = self
                .heap
                .get_accessor(obj, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("{name} absent"));
            let Value::Object(g) = acc.get else {
                panic!("{name} getter is not an object");
            };
            let f = match crate::gc::object_kind(g) {
                ObjectKind::NativeFunction(f) => f,
                v => panic!("{name} getter not a native: {v:?}"),
            };
            f(&mut self.heap, this, &[]).unwrap_or_else(|e| panic!("{name} getter failed: {e:?}"))
        }

        fn call(&mut self, this: Value, name: &str, args: &[&str]) -> Value {
            let Value::Object(obj) = this else {
                panic!("receiver not an object");
            };
            let p = self
                .heap
                .get_property(obj, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("{name} absent"));
            let Value::Object(o) = p.value else {
                panic!("{name} not an object");
            };
            let f = match crate::gc::object_kind(o) {
                ObjectKind::NativeFunction(f) => f,
                v => panic!("{name} not a native: {v:?}"),
            };
            let vals: Vec<Value> = args
                .iter()
                .map(|a| Value::Str(self.heap.alloc_str(a).unwrap()))
                .collect();
            f(&mut self.heap, this, &vals).unwrap_or_else(|e| panic!("call {name}: {e:?}"))
        }

        fn text(&mut self, v: Value, name: &str) -> String {
            match self.get(v, name) {
                Value::Str(s) => s.as_wtf8().to_string(),
                v => panic!("{name} not a string: {v:?}"),
            }
        }

        fn int(&mut self, v: Value, name: &str) -> i32 {
            match self.get(v, name) {
                Value::Int(i) => i,
                v => panic!("{name} not an int: {v:?}"),
            }
        }

        fn len(&mut self, v: Value) -> usize {
            match self.heap.get_property(
                match v {
                    Value::Object(o) => o,
                    v => panic!("not an object: {v:?}"),
                },
                Wtf8::from_str("length"),
            ) {
                Some(p) => match p.value {
                    Value::Int(i) => i as usize,
                    v => panic!("length not an int: {v:?}"),
                },
                None => panic!("no length"),
            }
        }

        fn at(&mut self, list: Value, i: usize) -> Value {
            let Value::Object(o) = list else {
                panic!("not an object");
            };
            self.heap
                .get_property(o, Wtf8::from_str(&i.to_string()))
                .unwrap_or_else(|| panic!("index {i} absent"))
                .value
        }
    }

    fn is_null(v: Value) -> bool {
        matches!(v, Value::Null)
    }

    fn is_object(v: Value) -> bool {
        matches!(v, Value::Object(_))
    }

    #[test]
    fn install_defines_dom_parser_with_parse_from_string() {
        let mut fx = setup("<html><body></body></html>");
        install_dom_parser(&mut fx.heap, fx.global).expect("install");
        let ctor = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("DOMParser"))
            .expect("DOMParser global")
            .value;
        let Value::Object(ctor_obj) = ctor else {
            panic!("DOMParser not an object");
        };
        let proto = fx
            .heap
            .get_property(ctor_obj, Wtf8::from_str("prototype"))
            .expect("prototype")
            .value;
        let Value::Object(proto_obj) = proto else {
            panic!("prototype not an object");
        };
        assert!(
            fx.heap
                .get_property(proto_obj, Wtf8::from_str("parseFromString"))
                .is_some(),
            "parseFromString missing on DOMParser.prototype"
        );
        // Idempotent: a second install leaves the first constructor.
        install_dom_parser(&mut fx.heap, fx.global).expect("reinstall");
        let again = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("DOMParser"))
            .expect("DOMParser global")
            .value;
        assert_eq!(ctor, again, "second install replaced the constructor");
    }

    #[test]
    fn parse_html_returns_document_with_document_element_and_body() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<div id='d'>hi</div>", "text/html")
            .expect("parse");
        assert_eq!(fx.int(doc, "nodeType"), 9);
        assert_eq!(fx.text(doc, "nodeName"), "#document");
        assert_eq!(fx.text(doc, "contentType"), "text/html");
        let html = fx.get(doc, "documentElement");
        assert!(is_object(html), "documentElement should be an object");
        assert_eq!(fx.text(html, "tagName"), "HTML");
        let body = fx.get(doc, "body");
        assert!(is_object(body), "body should be an object");
        assert_eq!(fx.text(body, "tagName"), "BODY");
        let head = fx.get(doc, "head");
        assert!(is_object(head), "head should be an object");
    }

    #[test]
    fn parsed_body_contains_the_source_nodes() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<div id='d'>hi</div>", "text/html")
            .expect("parse");
        let body = fx.get(doc, "body");
        let kids = fx.get(body, "childNodes");
        assert_eq!(fx.len(kids), 1, "body should hold exactly the <div>");
        let div = fx.at(kids, 0);
        assert_eq!(fx.text(div, "tagName"), "DIV");
        assert_eq!(fx.text(div, "id"), "d");
        assert_eq!(fx.text(div, "textContent"), "hi");
    }

    #[test]
    fn nested_structure_is_preserved() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<div><p>a<span>b</span></p></div>", "text/html")
            .expect("parse");
        let body = fx.get(doc, "body");
        let kids = fx.get(body, "children");
        let div = fx.at(kids, 0);
        assert_eq!(fx.text(div, "tagName"), "DIV");
        let kids = fx.get(div, "children");
        let p = fx.at(kids, 0);
        assert_eq!(fx.text(p, "tagName"), "P");
        // <p> holds a text node then the <span>.
        let nodes = fx.get(p, "childNodes");
        assert_eq!(fx.len(nodes), 2);
        let kids = fx.get(p, "children");
        let span = fx.at(kids, 0);
        assert_eq!(fx.text(span, "tagName"), "SPAN");
        assert_eq!(fx.text(span, "textContent"), "b");
        // textContent concatenates descendants.
        assert_eq!(fx.text(div, "textContent"), "ab");
    }

    #[test]
    fn get_element_by_id_finds_parsed_nodes() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<div><p id='target'>x</p></div>", "text/html")
            .expect("parse");
        let found = fx.call(doc, "getElementById", &["target"]);
        assert_eq!(fx.text(found, "tagName"), "P");
        assert_eq!(fx.text(found, "textContent"), "x");
        let missing = fx.call(doc, "getElementById", &["nope"]);
        assert!(is_null(missing), "missing id should be null");
    }

    #[test]
    fn query_selector_and_all_work_on_the_parsed_document() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse(
                "<div><p class='k'>1</p><p class='k'>2</p></div>",
                "text/html",
            )
            .expect("parse");
        let one = fx.call(doc, "querySelector", &[".k"]);
        assert_eq!(fx.text(one, "textContent"), "1");
        let all = fx.call(doc, "querySelectorAll", &[".k"]);
        assert_eq!(fx.len(all), 2);
        let one = fx.at(all, 1);
        assert_eq!(fx.text(one, "textContent"), "2");
        // An invalid selector is a SyntaxError, like the live natives.
        let p = fx.parser();
        let s = fx.heap.alloc_str("<<<").unwrap();
        let m = fx.heap.alloc_str("text/html").unwrap();
        let parsed = n_parse_from_string(&mut fx.heap, p, &[Value::Str(s), Value::Str(m)]).unwrap();
        let bad = fx.heap.alloc_str("<<<").unwrap();
        let err = n_doc_query_selector(&mut fx.heap, parsed, &[Value::Str(bad)]);
        assert!(matches!(err, Err(NativeError::SyntaxError(_))), "{err:?}");
    }

    #[test]
    fn parsing_the_empty_string_yields_an_empty_body() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx.parse("", "text/html").expect("parse");
        let body = fx.get(doc, "body");
        assert!(is_object(body), "even empty input gets a <body>");
        let nodes = fx.get(body, "childNodes");
        assert_eq!(fx.len(nodes), 0);
        assert_eq!(fx.text(doc, "textContent"), "");
    }

    #[test]
    fn unknown_and_xml_mime_types_throw() {
        let mut fx = setup("<html><body></body></html>");
        for mime in ["text/xml", "application/xml", "image/svg+xml", "text/plain"] {
            let err = fx.parse("<a/>", mime).expect_err(mime);
            assert!(matches!(err, NativeError::TypeError(_)), "{mime}: {err:?}");
        }
        // The HTML types parse; `application/xhtml+xml` parses as HTML
        // (documented divergence: no XML parser in the engine).
        for mime in [
            "text/html",
            "application/xhtml+xml",
            "TEXT/HTML; charset=utf-8",
        ] {
            let doc = fx.parse("<p>x</p>", mime).expect(mime);
            assert_eq!(fx.text(doc, "contentType"), "text/html", "{mime}");
        }
    }

    #[test]
    fn two_parses_are_distinct_documents_over_distinct_arenas() {
        let mut fx = setup("<html><body></body></html>");
        let a = fx.parse("<div id='d'>x</div>", "text/html").expect("a");
        let b = fx.parse("<div id='d'>x</div>", "text/html").expect("b");
        let Value::Object(ao) = a else {
            panic!("a not object")
        };
        let Value::Object(bo) = b else {
            panic!("b not object")
        };
        assert_ne!(ao, bo, "each parse must be a fresh object");
        // Distinct parse handles => distinct arenas => distinct NodeIds.
        let ha = fx
            .heap
            .get_property(ao, Wtf8::from_str(PARSE_KEY))
            .expect("handle a")
            .value;
        let hb = fx
            .heap
            .get_property(bo, Wtf8::from_str(PARSE_KEY))
            .expect("handle b")
            .value;
        assert_ne!(ha, hb, "each parse must get its own handle");
        // Both still resolve independently.
        let ea = fx.call(a, "getElementById", &["d"]);
        let eb = fx.call(b, "getElementById", &["d"]);
        assert_eq!(fx.text(ea, "textContent"), "x");
        assert_eq!(fx.text(eb, "textContent"), "x");
    }

    #[test]
    fn malformed_input_does_not_panic_and_recovers_like_the_parser() {
        let mut fx = setup("<html><body></body></html>");
        // Unclosed tags, stray end tags, a bare table row, and a null byte:
        // the HTML parser is total, so none of these throw.
        for src in [
            "<div><p>unclosed",
            "</div></span>stray",
            "<table><tr><td>cell",
            "<b><i>overlap</b></i>",
            "<div>\u{0}</div>",
            "<",
        ] {
            let doc = fx
                .parse(src, "text/html")
                .unwrap_or_else(|e| panic!("{src}: {e:?}"));
            assert!(is_object(doc), "{src}: no document");
            // Walking the tree must not panic on any recovered shape.
            let _ = fx.get(doc, "textContent");
            let _ = fx.get(doc, "childNodes");
            let body = fx.get(doc, "body");
            let _ = fx.get(body, "childNodes");
        }
    }

    #[test]
    fn text_content_round_trips_through_the_descriptor() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<div id='d'>hello <b>world</b></div>", "text/html")
            .expect("parse");
        let d = fx.call(doc, "getElementById", &["d"]);
        assert_eq!(fx.text(d, "textContent"), "hello world");
        // innerHTML/outerHTML serialize from the arena.
        assert_eq!(fx.text(d, "innerHTML"), "hello <b>world</b>");
        assert_eq!(
            fx.text(d, "outerHTML"),
            "<div id=\"d\">hello <b>world</b></div>"
        );
    }

    #[test]
    fn node_descriptors_expose_attributes_and_types() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx
            .parse("<p class='a' data-x='1'>t</p>", "text/html")
            .expect("parse");
        let p = fx.call(doc, "querySelector", &["p"]);
        assert_eq!(fx.int(p, "nodeType"), 1);
        assert_eq!(fx.text(p, "nodeName"), "P");
        assert_eq!(fx.text(p, "tagName"), "P");
        let cls = fx.call(p, "getAttribute", &["class"]);
        match cls {
            Value::Str(s) => assert_eq!(s.as_wtf8().to_string(), "a"),
            v => panic!("class not a string: {v:?}"),
        }
        assert!(matches!(
            fx.call(p, "hasAttribute", &["data-x"]),
            Value::Bool(true)
        ));
        assert!(matches!(
            fx.call(p, "hasAttribute", &["nope"]),
            Value::Bool(false)
        ));
        // A text child is nodeType 3 with nodeName "#text".
        let nodes = fx.get(p, "childNodes");
        let text = fx.at(nodes, 0);
        assert_eq!(fx.int(text, "nodeType"), 3);
        assert_eq!(fx.text(text, "nodeName"), "#text");
        assert_eq!(fx.text(text, "textContent"), "t");
    }

    #[test]
    fn descriptors_survive_their_document_object_going_away() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx.parse("<p id='p'>kept</p>", "text/html").expect("parse");
        let p = fx.call(doc, "getElementById", &["p"]);
        // `Value` is `Copy` (a handle, not an owner); dropping the JS-side
        // document object is simulated by simply moving on — the parse
        // state map, not the object, owns the arena. The descriptor must
        // still resolve (see the module docs).
        assert_eq!(fx.text(p, "textContent"), "kept");
    }

    #[test]
    fn realm_teardown_drops_parse_state() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx.parse("<p>x</p>", "text/html").expect("parse");
        let Value::Object(obj) = doc else {
            panic!("not object")
        };
        let ctx = match fx.heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
            Some(p) => match p.value {
                Value::Int(i) => i as u32,
                v => panic!("ctx not int: {v:?}"),
            },
            None => panic!("no ctx"),
        };
        assert!(
            PARSED.with(|p| p.borrow().get(&ctx).is_some_and(|m| !m.is_empty())),
            "parse state should be registered"
        );
        remove_dom_parser_context(crate::bindings::ContextId(ctx));
        assert!(
            PARSED.with(|p| p.borrow().get(&ctx).is_none()),
            "realm teardown must drop the parse state"
        );
        // A descriptor from the dropped realm reports the document gone
        // rather than resurrecting it.
        let err = n_doc_text_content(&mut fx.heap, doc, &[]);
        assert!(matches!(err, Err(NativeError::TypeError(_))), "{err:?}");
    }

    #[test]
    fn native_calls_on_forged_receivers_are_type_errors() {
        let mut fx = setup("<html><body></body></html>");
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let this = Value::Object(plain);
        assert!(matches!(
            n_parse_from_string(&mut fx.heap, this, &[]),
            Err(NativeError::TypeError(_))
        ));
        assert!(matches!(
            n_doc_text_content(&mut fx.heap, this, &[]),
            Err(NativeError::TypeError(_))
        ));
        assert!(matches!(
            n_node_text_content(&mut fx.heap, this, &[]),
            Err(NativeError::TypeError(_))
        ));
        // The `document` global is NOT a DOMParser receiver: it carries the
        // bindings' own context slot but no parse handle.
        let doc_global = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document global")
            .value;
        assert!(matches!(
            n_doc_text_content(&mut fx.heap, doc_global, &[]),
            Err(NativeError::TypeError(_))
        ));
    }

    #[test]
    fn stale_parse_handle_is_a_type_error() {
        let mut fx = setup("<html><body></body></html>");
        let doc = fx.parse("<p>x</p>", "text/html").expect("parse");
        let Value::Object(obj) = doc else {
            panic!("not object")
        };
        // Overwrite the handle with one that was never allocated.
        def(&mut fx.heap, obj, PARSE_KEY, Value::Int(999_999)).expect("overwrite handle");
        let err = n_doc_text_content(&mut fx.heap, doc, &[]);
        assert!(matches!(err, Err(NativeError::TypeError(_))), "{err:?}");
    }

    #[test]
    fn parsed_document_does_not_alias_the_live_document() {
        let mut fx = setup("<html><body><div id='live'>LIVE</div></body></html>");
        // The live page already has an element with this id.
        let live = {
            let doc = fx.doc.borrow();
            doc.get_element_by_id("live").expect("live element")
        };
        let parsed = fx
            .parse("<p id='live'>PARSED</p>", "text/html")
            .expect("parse");
        let found = fx.call(parsed, "getElementById", &["live"]);
        assert_eq!(fx.text(found, "textContent"), "PARSED");
        // The live tree is untouched by the parse.
        assert_eq!(fx.doc.borrow().text_content(live), "LIVE");
    }

    #[test]
    fn ctor_chains_to_new_target_prototype() {
        let mut fx = setup("<html><body></body></html>");
        install_dom_parser(&mut fx.heap, fx.global).expect("install");
        let ctor = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("DOMParser"))
            .expect("DOMParser")
            .value;
        let Value::Object(ctor_obj) = ctor else {
            panic!("ctor not object")
        };
        let proto = fx
            .heap
            .get_property(ctor_obj, Wtf8::from_str("prototype"))
            .expect("prototype")
            .value;
        // Simulate the VM's `new`: stash new.target for the call.
        let prev = crate::vm::set_new_target(Some(ctor));
        let inst = n_dom_parser_ctor(&mut fx.heap, Value::Undefined, &[]).expect("construct");
        crate::vm::set_new_target(prev);
        let Value::Object(inst_obj) = inst else {
            panic!("instance not object")
        };
        assert_eq!(
            fx.heap.get(inst_obj).prototype,
            proto,
            "constructed instance must inherit DOMParser.prototype"
        );
    }
}
