// `DOMImplementation` scope: no JS surface exists yet (Chrome probe below).
//
// Chrome 158 (live CDP, this box): `document.implementation` is SameObject,
// `[object DOMImplementation]`, own names = the four factories below;
// descriptor w/e/c all true on the instance and on the prototype methods.
// `DOMImplementation` global is a function (name / length 0): `new` and plain
// call both TypeError "Illegal constructor". `hasFeature` always true.
// `createDocument(ns, qname, doctype)` returns an XML document;
// `createDocumentType(name, publicId, systemId)` returns a doctype;
// `createHTMLDocument(title)` builds html/head/body/title.
//
// Architecture: each created document is a complete `Document` in a
// thread-local host table keyed by `(ContextId, doc_handle)`. Wrapper nodes
// carry a POD slot index into a `Vec<NodeId>` owned by the document entry;
// Rust tables hold NO `Gc` node handles. A dense node-cache array on each
// document wrapper preserves JS wrapper identity, matching `bindings.rs`.
//
// Divergences: no XML serializer/XPath, no DOMException throw seam (errors
// are TypeErrors with Chrome's message), created documents are not wired
// into page layout/style, null namespace yields `null` on read, and
// `NodeList`s are engine-wide snapshots.
//
// Wiring (orchestrator): add `mod bindings_dom_implementation;` to
// `crates/bowser_js/src/lib.rs`; in `bindings.rs::install_web_apis_inner`
// call `install_dom_implementation(heap, global, ContextId(id))`; add
// `remove_dom_implementation_context(id)` to `remove_context`.

use crate::bindings::{ApiError, CTX_KEY, ContextId, arg_to_string, err_type, with_temp_root};
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{AccessorProp, NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

use bowser_dom::{Document, Namespace, NodeId, NodeKind};
use std::cell::RefCell;
use std::collections::HashMap;

const DI_HOLDER_KEY: &str = "\u{0}bowser:dom-implementation:holder";
const DI_DOCS_KEY: &str = "\u{0}bowser:dom-implementation:docs";
const DI_PROTOS_KEY: &str = "\u{0}bowser:dom-implementation:protos";
const DI_DOC_CACHE_KEY: &str = "\u{0}bowser:dom-implementation:node-cache";
const DI_IMPL_KEY: &str = "\u{0}bowser:dom-implementation:impl";
const DI_NODE_SLOT_KEY: &str = "\u{0}bowser:dom-implementation:node-slot";
const DI_NODE_KIND_KEY: &str = "\u{0}bowser:dom-implementation:node-kind";
const DI_NODE_DOC_KEY: &str = "\u{0}bowser:dom-implementation:node-doc";
const DI_DOC_HANDLE_KEY: &str = "\u{0}bowser:dom-implementation:doc-handle";
const MAX_DOCS_PER_CONTEXT: usize = 256;
const MAX_NODES_PER_DOC: usize = 1 << 16;

struct DetachedDoc {
    doc: Document,
    url: String,
    content_type: String,
    /// Append-only POD node slots (never removed).
    nodes: Vec<NodeId>,
    /// Arena index -> slot, so wrapping is idempotent.
    index_to_slot: HashMap<usize, u32>,
}

struct DiHost {
    global: Gc<Object>,
    docs: HashMap<u32, DetachedDoc>,
    next_doc: u32,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, DiHost>> = RefCell::new(HashMap::new());
}

fn with_host<T>(ctx: u32, f: impl FnOnce(&mut DiHost) -> T) -> Option<T> {
    HOSTS.with(|hs| {
        let mut hs = hs.borrow_mut();
        let h = hs.get_mut(&ctx)?;
        Some(f(h))
    })
}

fn host<T>(ctx: u32, f: impl FnOnce(&DiHost) -> T) -> Option<T> {
    HOSTS.with(|hs| {
        let hs = hs.borrow();
        let h = hs.get(&ctx)?;
        Some(f(h))
    })
}

fn type_err(msg: impl Into<String>) -> NativeError {
    err_type(msg)
}

fn alloc_ordinary(heap: &mut Heap) -> Result<Gc<Object>, AllocError> {
    heap.alloc_object(Object::new(ObjectKind::Ordinary))
}

fn stamp_int(heap: &mut Heap, obj: Gc<Object>, key: &str, v: u32) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        key,
        Property {
            value: Value::Float(v as f64),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| type_err("out of memory"))
}

fn own_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Int(i)) if i >= 0 => Some(i as u32),
        Some(Value::Float(f)) if f >= 0.0 && f.fract() == 0.0 && f <= u32::MAX as f64 => {
            Some(f as u32)
        }
        _ => None,
    }
}

fn with_node<T>(
    ctx: u32,
    handle: u32,
    slot: u32,
    f: impl FnOnce(&Document, NodeId) -> T,
) -> Option<T> {
    with_host(ctx, |h| {
        let e = h.docs.get(&handle)?;
        let node = e.nodes.get(slot as usize).copied()?;
        Some(f(&e.doc, node))
    })
    .flatten()
}

fn holder_of(heap: &Heap, ctx: u32) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx, |h| h.global).ok_or_else(|| type_err("context is gone"))?;
    match heap.get_property(global, Wtf8::from_str(DI_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(type_err("context is gone")),
        },
        None => Err(type_err("context is gone")),
    }
}

fn docs_array_of(heap: &Heap, ctx: u32) -> Result<Gc<Object>, NativeError> {
    let holder = holder_of(heap, ctx)?;
    match heap.get_property(holder, Wtf8::from_str(DI_DOCS_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(type_err("context is gone")),
        },
        None => Err(type_err("context is gone")),
    }
}

fn proto_slot(heap: &Heap, ctx: u32, idx: usize) -> Result<Gc<Object>, NativeError> {
    let holder = holder_of(heap, ctx)?;
    let arr = match heap.get_property(holder, Wtf8::from_str(DI_PROTOS_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(type_err("context is gone")),
        },
        None => return Err(type_err("context is gone")),
    };
    match heap.dense_get(arr, idx as u64) {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(type_err("context is gone")),
    }
}

/// Scan the holder's dense docs array for the hidden handle slot.
fn doc_wrapper_of(heap: &Heap, ctx: u32, handle: u32) -> Option<Gc<Object>> {
    let arr = docs_array_of(heap, ctx).ok()?;
    for i in 0..heap.dense_len(arr) {
        if let Some(Value::Object(o)) = heap.dense_get(arr, i)
            && own_int(heap, o, DI_DOC_HANDLE_KEY) == Some(handle)
        {
            return Some(o);
        }
    }
    None
}

fn register_doc_wrapper(heap: &mut Heap, ctx: u32, handle: u32) -> Result<Gc<Object>, NativeError> {
    let arr = docs_array_of(heap, ctx)?;
    let obj = alloc_ordinary(heap)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let proto = proto_slot(heap, ctx, 0)?;
        heap.set_prototype(obj, Value::Object(proto));
        stamp_int(heap, obj, CTX_KEY, ctx)?;
        stamp_int(heap, obj, DI_DOC_HANDLE_KEY, handle)?;
        stamp_int(heap, obj, DI_NODE_DOC_KEY, handle)?;
        stamp_int(heap, obj, DI_NODE_SLOT_KEY, 0)?;
        let cache = heap.new_dense_array()?;
        heap.define_property_str(obj, DI_DOC_CACHE_KEY, Property::data(Value::Object(cache)))?;
        heap.dense_push(arr, Value::Object(obj))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(obj)
}

/// Intern a `NodeId` as a POD slot owned by the document entry.
fn intern_node(ctx: u32, handle: u32, node: NodeId) -> Option<u32> {
    with_host(ctx, |h| {
        let d = h.docs.get_mut(&handle)?;
        if let Some(slot) = d.index_to_slot.get(&node.index()) {
            return Some(*slot);
        }
        if d.nodes.len() >= MAX_NODES_PER_DOC {
            return None;
        }
        let slot = d.nodes.len() as u32;
        d.nodes.push(node);
        d.index_to_slot.insert(node.index(), slot);
        Some(slot)
    })
    .flatten()
}

fn node_of(ctx: u32, doc_handle: u32, slot: u32) -> Option<NodeId> {
    host(ctx, |h| {
        h.docs
            .get(&doc_handle)
            .and_then(|d| d.nodes.get(slot as usize))
            .copied()
    })
    .flatten()
}

fn doc_wrapper(heap: &Heap, ctx: u32, handle: u32) -> Result<Gc<Object>, NativeError> {
    doc_wrapper_of(heap, ctx, handle).ok_or_else(|| type_err("document is gone"))
}

fn detached_entry<T>(ctx: u32, handle: u32, f: impl FnOnce(&DetachedDoc) -> T) -> Option<T> {
    host(ctx, |h| h.docs.get(&handle).map(f)).flatten()
}

fn detached_entry_mut<T>(
    ctx: u32,
    handle: u32,
    f: impl FnOnce(&mut DetachedDoc) -> T,
) -> Option<T> {
    with_host(ctx, |h| h.docs.get_mut(&handle).map(f)).flatten()
}

fn node_kind_tag(node: &NodeKind) -> u32 {
    match node {
        NodeKind::Document => 9,
        NodeKind::DocumentType(_) => 10,
        NodeKind::Element(_) => 1,
        NodeKind::Text(_) => 3,
        NodeKind::Comment(_) => 8,
        NodeKind::ProcessingInstruction { .. } => 7,
        NodeKind::DocumentFragment => 11,
    }
}

/// Resolve a detached-node wrapper to its `(context, doc handle, node slot)`.
fn node_parts(heap: &Heap, v: Value) -> Option<(u32, u32, u32)> {
    let Value::Object(obj) = v else { return None };
    let ctx = own_int(heap, obj, CTX_KEY)?;
    let handle = own_int(heap, obj, DI_NODE_DOC_KEY)?;
    let slot = own_int(heap, obj, DI_NODE_SLOT_KEY)?;
    Some((ctx, handle, slot))
}

fn require_node(heap: &Heap, v: Value, msg: &str) -> Result<(u32, u32, u32), NativeError> {
    node_parts(heap, v).ok_or_else(|| type_err(msg))
}

/// Wrap a node from a detached document, preserving wrapper identity via a
/// dense cache on the document wrapper.
fn wrap_detached(
    heap: &mut Heap,
    ctx: u32,
    handle: u32,
    node: NodeId,
) -> Result<Value, NativeError> {
    let Some(slot) = intern_node(ctx, handle, node) else {
        return Err(type_err("document is gone"));
    };
    let doc = doc_wrapper(heap, ctx, handle)?;
    let cache = match heap.get_property(doc, Wtf8::from_str(DI_DOC_CACHE_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(type_err("document is gone")),
        },
        None => return Err(type_err("document is gone")),
    };
    if let Some(Value::Object(existing)) = heap.dense_get(cache, slot as u64) {
        return Ok(Value::Object(existing));
    }
    let obj = alloc_ordinary(heap)?;
    let tag = detached_entry(ctx, handle, |d| Some(node_kind_tag(d.doc.kind(node))))
        .flatten()
        .ok_or_else(|| type_err("node is gone"))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let proto_idx = match tag {
            9 => 0,
            10 => 1,
            1 => 2,
            3 | 8 | 7 => 3,
            11 => 4,
            _ => 3,
        };
        let proto = proto_slot(heap, ctx, proto_idx)?;
        heap.set_prototype(obj, Value::Object(proto));
        stamp_int(heap, obj, CTX_KEY, ctx)?;
        stamp_int(heap, obj, DI_NODE_DOC_KEY, handle)?;
        stamp_int(heap, obj, DI_NODE_SLOT_KEY, slot)?;
        stamp_int(heap, obj, DI_NODE_KIND_KEY, tag)?;
        heap.dense_set(cache, slot as u64, Value::Object(obj))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

fn node_id_of(ctx: u32, handle: u32, slot: u32) -> Result<NodeId, NativeError> {
    node_of(ctx, handle, slot).ok_or_else(|| type_err("node is gone"))
}

/// Accessors shared by every detached-node prototype.
fn n_node_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, _, slot) = require_node(heap, this, "nodeType: illegal invocation")?;
    let (ctx, handle, _) = node_parts(heap, this).unwrap();
    let tag = detached_entry(ctx, handle, |d| {
        d.nodes
            .get(slot as usize)
            .map(|&n| node_kind_tag(d.doc.kind(n)))
    })
    .flatten()
    .unwrap_or(1);
    Ok(Value::Int(tag as i32))
}

fn n_document_element(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, _) = require_node(heap, this, "documentElement: illegal invocation")?;
    let root = detached_entry(ctx, handle, |d| d.doc.root())
        .ok_or_else(|| type_err("document is gone"))?;
    let elem = detached_entry(ctx, handle, |d| {
        d.doc
            .children(root)
            .into_iter()
            .find(|&n| matches!(d.doc.kind(n), NodeKind::Element(_)))
    })
    .flatten();
    match elem {
        Some(n) => wrap_detached(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doctype(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, _) = require_node(heap, this, "doctype: illegal invocation")?;
    let root = detached_entry(ctx, handle, |d| d.doc.root())
        .ok_or_else(|| type_err("document is gone"))?;
    let dt = detached_entry(ctx, handle, |d| {
        d.doc
            .children(root)
            .into_iter()
            .find(|&n| matches!(d.doc.kind(n), NodeKind::DocumentType(_)))
    })
    .flatten();
    match dt {
        Some(n) => wrap_detached(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_doc_url(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "URL: illegal invocation")?;
    let s = detached_entry(ctx, handle, |d| d.url.clone())
        .ok_or_else(|| type_err("document is gone"))?;
    Ok(Value::Str(heap.alloc_str(&s)?))
}

fn n_doc_content_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "contentType: illegal invocation")?;
    let s = detached_entry(ctx, handle, |d| d.content_type.clone())
        .ok_or_else(|| type_err("document is gone"))?;
    Ok(Value::Str(heap.alloc_str(&s)?))
}

fn n_child_nodes(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "childNodes: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let kids = detached_entry(ctx, handle, |d| d.doc.children(node))
        .ok_or_else(|| type_err("document is gone"))?;
    let arr = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for kid in kids {
            let v = wrap_detached(heap, ctx, handle, kid)?;
            heap.dense_push(arr, v)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

fn n_first_child(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "firstChild: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let kid = detached_entry(ctx, handle, |d| d.doc.children(node).into_iter().next()).flatten();
    match kid {
        Some(n) => wrap_detached(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_parent_node(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "parentNode: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let parent = detached_entry(ctx, handle, |d| d.doc.parent(node)).flatten();
    match parent {
        Some(n) => wrap_detached(heap, ctx, handle, n),
        None => Ok(Value::Null),
    }
}

fn n_owner_document(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, _) = require_node(heap, this, "ownerDocument: illegal invocation")?;
    Ok(Value::Object(doc_wrapper(heap, ctx, handle)?))
}

fn n_node_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "nodeName: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let s = detached_entry(ctx, handle, |d| match d.doc.kind(node) {
        NodeKind::Document => "#document".to_string(),
        NodeKind::DocumentType(dt) => dt.name.to_string(),
        NodeKind::Element(e) => {
            let ns = &e.namespace;
            if *ns == Namespace::Html {
                e.tag_name.as_str().to_uppercase()
            } else {
                e.tag_name.as_str().to_string()
            }
        }
        NodeKind::Text(_) => "#text".to_string(),
        NodeKind::Comment(_) => "#comment".to_string(),
        NodeKind::ProcessingInstruction { target, .. } => target.clone(),
        NodeKind::DocumentFragment => "#document-fragment".to_string(),
    })
    .ok_or_else(|| type_err("node is gone"))?;
    Ok(Value::Str(heap.alloc_str(&s)?))
}

fn n_data_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "data: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let s = detached_entry(ctx, handle, |d| match d.doc.kind(node) {
        NodeKind::Text(s) => s.as_ref().to_string(),
        NodeKind::Comment(s) => s.clone(),
        NodeKind::ProcessingInstruction { data, .. } => data.clone(),
        _ => String::new(),
    })
    .ok_or_else(|| type_err("node is gone"))?;
    Ok(Value::Str(heap.alloc_str(&s)?))
}

fn n_data_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "data: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let data = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    detached_entry_mut(ctx, handle, |d| match d.doc.kind(node) {
        NodeKind::Text(_) | NodeKind::Comment(_) | NodeKind::ProcessingInstruction { .. } => {
            d.doc.set_text_content(node, &data);
        }
        _ => {}
    })
    .ok_or_else(|| type_err("node is gone"))?;
    Ok(Value::Undefined)
}

fn doctype_part(heap: &mut Heap, this: Value, which: u8) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "DOCTYPE: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let out = detached_entry(ctx, handle, |d| match d.doc.kind(node) {
        NodeKind::DocumentType(dt) => match which {
            0 => Some(dt.name.to_string()),
            1 => dt.public_id.clone(),
            _ => dt.system_id.clone(),
        },
        _ => None,
    })
    .flatten();
    match out {
        Some(s) => Ok(Value::Str(heap.alloc_str(&s)?)),
        None => Ok(Value::Null),
    }
}

fn n_doctype_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    doctype_part(heap, this, 0)
}

fn n_doctype_public_id(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    doctype_part(heap, this, 1)
}

fn n_doctype_system_id(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    doctype_part(heap, this, 2)
}

fn n_tag_name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "tagName: illegal invocation")?;
    let node = node_id_of(ctx, handle, slot)?;
    let name = detached_entry(ctx, handle, |d| match d.doc.kind(node) {
        NodeKind::Element(e) => {
            let raw = e.tag_name.as_str();
            if e.namespace == Namespace::Html {
                raw.to_uppercase()
            } else {
                raw.to_string()
            }
        }
        _ => String::new(),
    })
    .ok_or_else(|| type_err("node is gone"))?;
    Ok(Value::Str(heap.alloc_str(&name)?))
}

fn require_doc(heap: &Heap, this: Value, msg: &str) -> Result<(u32, u32), NativeError> {
    let Value::Object(o) = this else {
        return Err(err_type(msg));
    };
    let ctx = own_int(heap, o, CTX_KEY).ok_or_else(|| err_type(msg))?;
    let handle = own_int(heap, o, DI_NODE_DOC_KEY).ok_or_else(|| err_type(msg))?;
    Ok((ctx, handle))
}

fn impl_ctx(heap: &Heap, this: Value, label: &str) -> Result<u32, NativeError> {
    match this {
        Value::Object(o) => own_int(heap, o, CTX_KEY)
            .or_else(|| own_int(heap, o, DI_IMPL_KEY))
            .ok_or_else(|| err_type(format!("{label}: illegal invocation"))),
        _ => Err(err_type(format!("{label}: illegal invocation"))),
    }
}

fn current_impl(heap: &mut Heap, ctx: u32) -> Result<Value, NativeError> {
    let global = host(ctx, |h| h.global).ok_or_else(|| err_type("context is gone"))?;
    if let Some(Property {
        value: Value::Object(o),
        ..
    }) = heap.get_property(global, Wtf8::from_str(DI_IMPL_KEY))
    {
        return Ok(Value::Object(o));
    }
    let proto = proto_slot(heap, ctx, 5)?;
    let obj = alloc_ordinary(heap)?;
    let result = with_temp_root(heap, Value::Object(obj), |heap| {
        heap.set_prototype(obj, Value::Object(proto));
        stamp_int(heap, obj, CTX_KEY, ctx)?;
        Ok::<Gc<Object>, NativeError>(obj)
    })?;
    heap.define_property_str(global, DI_IMPL_KEY, Property::data(Value::Object(result)))?;
    Ok(Value::Object(result))
}

fn split_qualified(name: &str) -> (&str, Option<&str>) {
    match name.split_once(':') {
        Some((prefix, local)) => (local, Some(prefix)),
        None => (name, None),
    }
}

fn namespace_of(uri: &str) -> Namespace {
    match uri {
        "" | "http://www.w3.org/1999/xhtml" => Namespace::Html,
        "http://www.w3.org/1998/Math/MathML" => Namespace::MathMl,
        "http://www.w3.org/2000/svg" => Namespace::Svg,
        other => Namespace::Other(other.into()),
    }
}

fn new_doc_handle(ctx: u32) -> Result<u32, NativeError> {
    with_host(ctx, |h| {
        if h.docs.len() >= MAX_DOCS_PER_CONTEXT {
            return None;
        }
        let id = h.next_doc;
        h.next_doc += 1;
        Some(id)
    })
    .flatten()
    .ok_or_else(|| err_type("too many detached documents"))
}

fn install_document(
    heap: &mut Heap,
    ctx: u32,
    handle: u32,
    doc: Document,
) -> Result<(), NativeError> {
    let root = doc.root();
    let mut entry = DetachedDoc {
        doc,
        url: "about:blank".to_string(),
        content_type: "text/html".to_string(),
        nodes: vec![root],
        index_to_slot: HashMap::new(),
    };
    entry.index_to_slot.insert(root.index(), 0);
    with_host(ctx, |h| {
        h.docs.insert(handle, entry);
    });
    let _wrapper = register_doc_wrapper(heap, ctx, handle)?;
    Ok(())
}

fn n_create_document(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = impl_ctx(heap, this, "createDocument")?;
    let ns = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let qname = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    let (local, prefix) = split_qualified(&qname);
    if qname.is_empty() || local.is_empty() || prefix.is_some_and(|p| p.is_empty()) {
        return Err(err_type("createDocument: invalid qualified name"));
    }
    let namespace = namespace_of(&ns);
    let mut doc = Document::new();
    let root = doc.root();
    if let Some(Value::Object(o)) = args.get(2).copied()
        && let (Some(c), Some(h), Some(slot)) = (
            own_int(heap, o, CTX_KEY),
            own_int(heap, o, DI_NODE_DOC_KEY),
            own_int(heap, o, DI_NODE_SLOT_KEY),
        )
    {
        let info = with_node(c, h, slot, |d, n| match d.kind(n) {
            NodeKind::DocumentType(dt) => Some((
                dt.name.to_string(),
                dt.public_id.clone().unwrap_or_default(),
                dt.system_id.clone().unwrap_or_default(),
            )),
            _ => None,
        })
        .flatten();
        if let Some((name, public, system)) = info {
            let dt = doc.create_document_type(&name, &public, &system);
            doc.append_child(root, dt);
        }
    }
    let element = doc.create_element_ns(namespace, qname.as_str());
    if let Some(p) = prefix {
        doc.set_attribute(element, &format!("xmlns:{}", p), namespace_of(&ns).uri());
    }
    doc.append_child(root, element);
    let handle = new_doc_handle(ctx)?;
    install_document(heap, ctx, handle, doc)?;
    Ok(Value::Object(doc_wrapper(heap, ctx, handle)?))
}

fn n_create_document_type(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = impl_ctx(heap, this, "createDocumentType")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if name.is_empty() {
        return Err(err_type("createDocumentType: invalid qualified name"));
    }
    let public = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    let system = arg_to_string(heap, args.get(2).copied().unwrap_or(Value::Undefined))?;
    let mut doc = Document::new();
    let root = doc.root();
    let dt = doc.create_document_type(&name, &public, &system);
    doc.append_child(root, dt);
    let handle = new_doc_handle(ctx)?;
    install_document(heap, ctx, handle, doc)?;
    wrap_detached(heap, ctx, handle, dt)
}

fn n_create_html_document(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = impl_ctx(heap, this, "createHTMLDocument")?;
    let title = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let (mut doc, _) = Document::parse_html(
        b"<!DOCTYPE html><html><head><title></title></head><body></body></html>",
    );
    let root = doc.root();
    let html = doc
        .children(root)
        .into_iter()
        .find(|&n| matches!(doc.kind(n), NodeKind::Element(_)))
        .ok_or_else(|| err_type("document is gone"))?;
    let head = doc
        .children(html)
        .into_iter()
        .next()
        .ok_or_else(|| err_type("document is gone"))?;
    let title_node = doc
        .children(head)
        .into_iter()
        .find(|&n| matches!(doc.kind(n), NodeKind::Element(_)))
        .ok_or_else(|| err_type("document is gone"))?;
    doc.set_text_content(title_node, &title);
    let handle = new_doc_handle(ctx)?;
    install_document(heap, ctx, handle, doc)?;
    Ok(Value::Object(doc_wrapper(heap, ctx, handle)?))
}

fn n_document_implementation(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = match this {
        Value::Object(o) => own_int(heap, o, CTX_KEY)
            .ok_or_else(|| err_type("implementation: illegal invocation"))?,
        _ => return Err(err_type("implementation: illegal invocation")),
    };
    current_impl(heap, ctx)
}

fn n_has_feature(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Bool(false))
}

fn n_doc_create_element(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "createElement: illegal invocation")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if name.is_empty() {
        return Err(err_type("createElement: invalid tag name"));
    }
    let node = with_host(ctx, |h| {
        let d = h.docs.get_mut(&handle)?;
        Some(d.doc.create_element(&name))
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    wrap_detached(heap, ctx, handle, node)
}

fn n_doc_create_element_ns(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "createElementNS: illegal invocation")?;
    let ns = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let qname = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    let (local, prefix) = split_qualified(&qname);
    if local.is_empty() || prefix.is_some_and(|p| p.is_empty()) {
        return Err(err_type("createElementNS: invalid qualified name"));
    }
    let node = with_host(ctx, |h| {
        let d = h.docs.get_mut(&handle)?;
        Some(d.doc.create_element_ns(namespace_of(&ns), local))
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    wrap_detached(heap, ctx, handle, node)
}

fn n_doc_create_text(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "createTextNode: illegal invocation")?;
    let text = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let node = with_host(ctx, |h| {
        h.docs
            .get_mut(&handle)
            .map(|d| d.doc.create_text_node(&text))
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    wrap_detached(heap, ctx, handle, node)
}

fn n_doc_create_comment(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "createComment: illegal invocation")?;
    let text = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let node = with_host(ctx, |h| {
        h.docs.get_mut(&handle).map(|d| d.doc.create_comment(&text))
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    wrap_detached(heap, ctx, handle, node)
}

fn n_doc_create_fragment(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = require_doc(heap, this, "createDocumentFragment: illegal invocation")?;
    let node = with_host(ctx, |h| {
        h.docs
            .get_mut(&handle)
            .map(|d| d.doc.create_document_fragment())
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    wrap_detached(heap, ctx, handle, node)
}

fn n_doc_append_child(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle, slot) = require_node(heap, this, "appendChild: illegal invocation")?;
    let child = *args
        .first()
        .ok_or_else(|| err_type("appendChild: 1 argument required"))?;
    let (cctx, chandle, cslot) = require_node(heap, child, "appendChild: not a node")?;
    if cctx != ctx || chandle != handle {
        return Err(err_type("appendChild: wrong document"));
    }
    let (parent, node) = with_host(ctx, |h| {
        let e = h.docs.get(&handle)?;
        Some((
            e.nodes.get(slot as usize).copied()?,
            e.nodes.get(cslot as usize).copied()?,
        ))
    })
    .flatten()
    .ok_or_else(|| err_type("node is gone"))?;
    with_host(ctx, |h| {
        h.docs
            .get_mut(&handle)
            .map(|d| d.doc.append_child(parent, node))
    })
    .flatten()
    .ok_or_else(|| err_type("document is gone"))?;
    let _ = node;
    Ok(child)
}

fn define_method(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    f: NativeFn,
    len: u32,
) -> Result<(), NativeError> {
    let func = new_native_function(heap, name, f, len)?;
    heap.define_property_str(
        obj,
        name,
        Property {
            value: Value::Object(func),
            writable: true,
            enumerable: true,
            configurable: true,
        },
    )?;
    Ok(())
}

fn define_get(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    f: NativeFn,
) -> Result<(), NativeError> {
    let func = new_native_function(heap, name, f, 0)?;
    heap.define_accessor_str(
        obj,
        name,
        AccessorProp::new(Value::Object(func), Value::Undefined),
    )?;
    Ok(())
}

/// Install `DOMImplementation` on `global` and detached-document factories.
pub fn install_dom_implementation(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    install_inner(heap, global, ctx.0).map_err(|_| ApiError::OutOfMemory)
}

fn install_inner(heap: &mut Heap, global: Gc<Object>, ctx: u32) -> Result<(), NativeError> {
    HOSTS.with(|hs| {
        let mut hosts = hs.borrow_mut();
        let h = hosts.entry(ctx).or_insert_with(|| DiHost {
            global,
            docs: HashMap::new(),
            next_doc: 1,
        });
        h.global = global;
    });
    let document_proto = alloc_ordinary(heap)?;
    let doctype_proto = alloc_ordinary(heap)?;
    let element_proto = alloc_ordinary(heap)?;
    let character_proto = alloc_ordinary(heap)?;
    let fragment_proto = alloc_ordinary(heap)?;
    let impl_proto = alloc_ordinary(heap)?;
    with_temp_root(heap, Value::Object(impl_proto), |heap| {
        define_method(heap, impl_proto, "createDocument", n_create_document, 3)?;
        define_method(
            heap,
            impl_proto,
            "createDocumentType",
            n_create_document_type,
            3,
        )?;
        define_method(
            heap,
            impl_proto,
            "createHTMLDocument",
            n_create_html_document,
            1,
        )?;
        define_method(heap, impl_proto, "hasFeature", n_has_feature, 2)?;
        let ctor = new_native_function(heap, "DOMImplementation", n_dom_impl_ctor, 0)?;
        heap.mark_native_constructor(n_dom_impl_ctor);
        heap.set_prototype(ctor, Value::Object(impl_proto));
        heap.define_property_str(
            impl_proto,
            "constructor",
            Property {
                value: Value::Object(ctor),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )?;
        heap.define_property_str(
            global,
            "DOMImplementation",
            Property {
                value: Value::Object(ctor),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )?;
        Ok::<(), NativeError>(())
    })?;
    with_temp_root(heap, Value::Object(document_proto), |heap| {
        define_method(
            heap,
            document_proto,
            "createElement",
            n_doc_create_element,
            1,
        )?;
        define_method(
            heap,
            document_proto,
            "createElementNS",
            n_doc_create_element_ns,
            2,
        )?;
        define_method(heap, document_proto, "createTextNode", n_doc_create_text, 1)?;
        define_method(
            heap,
            document_proto,
            "createComment",
            n_doc_create_comment,
            1,
        )?;
        define_method(
            heap,
            document_proto,
            "createDocumentFragment",
            n_doc_create_fragment,
            0,
        )?;
        define_method(heap, document_proto, "appendChild", n_doc_append_child, 1)?;
        define_get(heap, document_proto, "documentElement", n_document_element)?;
        define_get(heap, document_proto, "doctype", n_doctype)?;
        define_get(heap, document_proto, "nodeType", n_node_type)?;
        define_get(heap, document_proto, "URL", n_doc_url)?;
        define_get(heap, document_proto, "contentType", n_doc_content_type)?;
        define_get(heap, document_proto, "childNodes", n_child_nodes)?;
        define_get(heap, document_proto, "firstChild", n_first_child)?;
        Ok::<(), NativeError>(())
    })?;
    with_temp_root(heap, Value::Object(element_proto), |heap| {
        define_get(heap, element_proto, "tagName", n_tag_name)?;
        define_get(heap, element_proto, "nodeName", n_node_name)?;
        define_get(heap, element_proto, "nodeType", n_node_type)?;
        define_get(heap, element_proto, "parentNode", n_parent_node)?;
        define_get(heap, element_proto, "ownerDocument", n_owner_document)?;
        define_get(heap, element_proto, "childNodes", n_child_nodes)?;
        define_get(heap, element_proto, "firstChild", n_first_child)?;
        define_method(heap, element_proto, "appendChild", n_doc_append_child, 1)?;
        Ok::<(), NativeError>(())
    })?;
    with_temp_root(heap, Value::Object(doctype_proto), |heap| {
        define_get(heap, doctype_proto, "name", n_doctype_name)?;
        define_get(heap, doctype_proto, "publicId", n_doctype_public_id)?;
        define_get(heap, doctype_proto, "systemId", n_doctype_system_id)?;
        define_get(heap, doctype_proto, "nodeName", n_node_name)?;
        define_get(heap, doctype_proto, "nodeType", n_node_type)?;
        define_get(heap, doctype_proto, "childNodes", n_child_nodes)?;
        define_get(heap, doctype_proto, "firstChild", n_first_child)?;
        Ok::<(), NativeError>(())
    })?;
    with_temp_root(heap, Value::Object(character_proto), |heap| {
        define_get(heap, character_proto, "nodeName", n_node_name)?;
        define_get(heap, character_proto, "nodeType", n_node_type)?;
        define_get(heap, character_proto, "parentNode", n_parent_node)?;
        define_get(heap, character_proto, "ownerDocument", n_owner_document)?;
        define_get(heap, character_proto, "data", n_data_get)?;
        let data_get = new_native_function(heap, "data", n_data_get, 0)?;
        let data_set = new_native_function(heap, "data", n_data_set, 1)?;
        heap.define_accessor_str(
            character_proto,
            "data",
            AccessorProp::new(Value::Object(data_get), Value::Object(data_set)),
        )?;
        define_get(heap, character_proto, "childNodes", n_child_nodes)?;
        define_get(heap, character_proto, "firstChild", n_first_child)?;
        Ok::<(), NativeError>(())
    })?;
    with_temp_root(heap, Value::Object(fragment_proto), |heap| {
        define_get(heap, fragment_proto, "nodeName", n_node_name)?;
        define_get(heap, fragment_proto, "nodeType", n_node_type)?;
        define_get(heap, fragment_proto, "childNodes", n_child_nodes)?;
        define_get(heap, fragment_proto, "firstChild", n_first_child)?;
        define_method(heap, fragment_proto, "appendChild", n_doc_append_child, 1)?;
        Ok::<(), NativeError>(())
    })?;
    let holder = alloc_ordinary(heap)?;
    let protos = heap.new_dense_array()?;
    let docs = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        heap.set_prototype(holder, Value::Null);
        heap.define_property_str(holder, DI_DOCS_KEY, Property::data(Value::Object(docs)))?;
        heap.define_property_str(holder, DI_PROTOS_KEY, Property::data(Value::Object(protos)))?;
        let all = [
            Value::Object(document_proto),
            Value::Object(doctype_proto),
            Value::Object(element_proto),
            Value::Object(character_proto),
            Value::Object(fragment_proto),
            Value::Object(impl_proto),
        ];
        for p in all {
            heap.dense_push(protos, p)?;
        }
        heap.define_property_str(global, DI_HOLDER_KEY, Property::data(Value::Object(holder)))?;
        if let Some(Property {
            value: Value::Object(doc),
            ..
        }) = heap.get_property(global, Wtf8::from_str("document"))
        {
            let getter =
                new_native_function(heap, "get implementation", n_document_implementation, 0)?;
            heap.define_accessor_str(
                doc,
                "implementation",
                AccessorProp::new(Value::Object(getter), Value::Undefined),
            )?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(())
}

pub fn remove_dom_implementation_context(ctx: ContextId) {
    HOSTS.with(|hs| hs.borrow_mut().remove(&ctx.0));
}

fn n_dom_impl_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type(
        "Failed to construct 'DOMImplementation': Illegal constructor",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
    }

    fn fixture() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://x/", None).unwrap();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "Test/1.0")
            .expect("install");
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object")
        };
        install_dom_implementation(vm.heap_mut(), g, ContextId(ctx)).expect("install");
        Fx { vm, doc }
    }

    #[test]
    fn surface_shape() {
        let mut fx = fixture();
        let out = eval(
            &mut fx.vm,
            r#"typeof DOMImplementation + ',' + DOMImplementation.name + ',' + DOMImplementation.length"#,
        );
        assert_eq!(out, "function,DOMImplementation,0");
    }

    #[test]
    fn create_document_surface() {
        let mut fx = fixture();
        let out = eval(
            &mut fx.vm,
            r#"(() => { const x = document.implementation.createDocument('urn:x','p:root'); return x.documentElement.tagName + '|' + x.documentElement.nodeName + '|' + x.nodeType; })()"#,
        );
        assert_eq!(out, "p:root|p:root|9");
    }

    #[test]
    fn html_document_and_doctype() {
        let mut fx = fixture();
        let out = eval(
            &mut fx.vm,
            r#"(() => { const impl = document.implementation; const d = impl.createHTMLDocument('Hello'); const dt = impl.createDocumentType('html','',' '); return d.documentElement.tagName + '|' + (d.doctype && d.doctype.name) + '|' + dt.name + '|' + dt.nodeType; })()"#,
        );
        assert_eq!(out, "HTML|html|html|10");
    }

    #[test]
    fn nodes_and_data() {
        let mut fx = fixture();
        let out = eval(
            &mut fx.vm,
            r#"(() => { const d = document.implementation.createDocument(null,'root'); const t = d.createTextNode('abc'); d.documentElement.appendChild(t); const before = t.data; t.data = 'xyz'; return before + '|' + t.data + '|' + t.parentNode.tagName + '|' + t.ownerDocument.nodeType; })()"#,
        );
        assert_eq!(out, "abc|xyz|root|9");
    }

    fn eval(vm: &mut Vm, src: &str) -> String {
        let v = vm.eval(src).unwrap();
        match v {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".into(),
            Value::Undefined => "undefined".into(),
            _ => "[object]".into(),
        }
    }
}
