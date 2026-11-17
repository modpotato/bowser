//! Minimal `XMLSerializer` for the JS bindings.
//!
//! `new XMLSerializer().serializeToString(node)` walks the live
//! `bowser_dom` tree of the node's owning document and emits XML syntax:
//! escaped text, quoted attributes, empty-element tags, comments,
//! processing instructions and doctypes. The document/fragment case is
//! simply the concatenation of its children.
//!
//! Divergences, stated:
//! - No namespace fixups: Bowser's DOM stores a namespace on each element,
//!   but this v1 serializer emits the qualified tag/attribute names and
//!   does not invent `xmlns` declarations (unlike Chrome's HTML-document
//!   special case).
//! - No shadow-including serialization; declarative shadow roots and
//!   template contents are not emitted (light-DOM children only).
//! - A node owned by a different document fails closed: the DOM crate's
//!   `NodeId` accessor yields a neutral empty comment rather than
//!   serializing that document's tree (Chrome would serialize it).
//! - Subclassing fails closed: the constructor resolves its realm from
//!   `new.target`'s own context stamp, which a subclass constructor lacks.
//! - Output is capped at 8 MiB and depth at 256 levels; a TreeWalker-style
//!   cyclic tree cannot hang the page.
//!
//! WIRING: call `install_xml(heap, global, ctx)` from
//! `install_web_apis_inner` and `remove_xml_context(ctx)` from
//! `remove_context` in `bindings.rs`. No task-runner hook is needed.

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_dom::{Document, NodeId, NodeKind};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, err_type, target_node, web_apis, with_temp_root,
};
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

thread_local! {
    /// Prototypes are rooted by the global's constructor (`ctor.prototype`),
    /// so a borrowed handle here cannot outlive the realm; entries are
    /// removed in `remove_xml_context`.
    static XML_PROTOS: RefCell<HashMap<u32, Gc<Object>>> = RefCell::new(HashMap::new());
}

const XML_CTX_KEY: &str = "\u{0}bowser:xml-ctx";
const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_DEPTH: u32 = 256;

fn alloc_ordinary(heap: &mut Heap) -> Result<Gc<Object>, AllocError> {
    heap.alloc_object(Object::new(ObjectKind::Ordinary))
}

fn native_object(heap: &mut Heap, f: NativeFn) -> Result<Gc<Object>, AllocError> {
    new_native_function(heap, "serializeToString", f, 0).map_err(|_| AllocError)
}

fn stamp(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), AllocError> {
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

fn native_data(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    f: NativeFn,
) -> Result<(), AllocError> {
    let f_obj = native_object(heap, f)?;
    stamp(heap, obj, name, Value::Object(f_obj))
}

fn define_to_string_tag(heap: &mut Heap, obj: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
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

fn xml_ctx_of(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("XMLSerializer: invalid receiver"));
    };
    match heap.get_property(obj, Wtf8::from_str(XML_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(i) if i >= 0 => Ok(i as u32),
            _ => Err(err_type("XMLSerializer: invalid receiver")),
        },
        None => Err(err_type("XMLSerializer: invalid receiver")),
    }
}

fn push_limited(out: &mut String, s: &str) -> Result<(), NativeError> {
    if out.len().saturating_add(s.len()) > MAX_OUTPUT_BYTES {
        return Err(err_type("XMLSerializer: output too large"));
    }
    out.push_str(s);
    Ok(())
}

fn escape_text(out: &mut String, text: &str) -> Result<(), NativeError> {
    for ch in text.chars() {
        match ch {
            '&' => push_limited(out, "&amp;")?,
            '<' => push_limited(out, "&lt;")?,
            '>' => push_limited(out, "&gt;")?,
            '\r' => push_limited(out, "&#13;")?,
            _ => {
                if out.len() + 4 > MAX_OUTPUT_BYTES {
                    return Err(err_type("XMLSerializer: output too large"));
                }
                out.push(ch);
            }
        }
    }
    Ok(())
}

fn escape_attr(out: &mut String, value: &str) -> Result<(), NativeError> {
    for ch in value.chars() {
        match ch {
            '&' => push_limited(out, "&amp;")?,
            '<' => push_limited(out, "&lt;")?,
            '"' => push_limited(out, "&quot;")?,
            '\t' => push_limited(out, "&#9;")?,
            '\n' => push_limited(out, "&#10;")?,
            '\r' => push_limited(out, "&#13;")?,
            _ => {
                if out.len() + 4 > MAX_OUTPUT_BYTES {
                    return Err(err_type("XMLSerializer: output too large"));
                }
                out.push(ch);
            }
        }
    }
    Ok(())
}

fn write_node(
    doc: &Document,
    node: NodeId,
    depth: u32,
    out: &mut String,
) -> Result<(), NativeError> {
    if depth > MAX_DEPTH {
        return Err(err_type("XMLSerializer: tree too deep"));
    }
    match doc.kind(node) {
        NodeKind::Document | NodeKind::DocumentFragment => {
            for child in doc.children(node) {
                write_node(doc, child, depth + 1, out)?;
            }
        }
        NodeKind::Element(data) => {
            let tag = data.tag_name.as_str();
            push_limited(out, "<")?;
            push_limited(out, tag)?;
            for attr in data.attributes.as_slice() {
                push_limited(out, " ")?;
                push_limited(out, attr.name.as_str())?;
                push_limited(out, "=\"")?;
                escape_attr(out, &attr.value)?;
                push_limited(out, "\"")?;
            }
            let kids = doc.children(node);
            if kids.is_empty() {
                push_limited(out, "/>")?;
            } else {
                push_limited(out, ">")?;
                for kid in kids {
                    write_node(doc, kid, depth + 1, out)?;
                }
                push_limited(out, "</")?;
                push_limited(out, tag)?;
                push_limited(out, ">")?;
            }
        }
        NodeKind::Text(text) => escape_text(out, text.as_ref())?,
        NodeKind::Comment(text) => {
            push_limited(out, "<!--")?;
            push_limited(out, text)?;
            push_limited(out, "-->")?;
        }
        NodeKind::ProcessingInstruction { target, data } => {
            push_limited(out, "<?")?;
            push_limited(out, target)?;
            push_limited(out, " ")?;
            push_limited(out, data)?;
            push_limited(out, "?>")?;
        }
        NodeKind::DocumentType(dt) => {
            push_limited(out, "<!DOCTYPE ")?;
            push_limited(out, &dt.name)?;
            match (&dt.public_id, &dt.system_id) {
                (Some(public), Some(system)) => {
                    push_limited(out, " PUBLIC \"")?;
                    push_limited(out, public)?;
                    push_limited(out, "\" \"")?;
                    push_limited(out, system)?;
                    push_limited(out, "\"")?;
                }
                (None, Some(system)) => {
                    push_limited(out, " SYSTEM \"")?;
                    push_limited(out, system)?;
                    push_limited(out, "\"")?;
                }
                _ => {}
            }
            push_limited(out, ">")?;
        }
    }
    Ok(())
}
fn n_xml_ctor(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = crate::vm::active_new_target()
        .and_then(|v| match v {
            Value::Object(o) => heap.get_property(o, Wtf8::from_str(CTX_KEY)),
            _ => None,
        })
        .and_then(|p| match p.value {
            Value::Int(i) if i >= 0 => Some(i as u32),
            _ => None,
        })
        .ok_or_else(|| err_type("Failed to construct 'XMLSerializer': no context"))?;
    let proto = XML_PROTOS.with(|p| p.borrow().get(&ctx).copied());
    let mut obj = Object::new(ObjectKind::Ordinary);
    if let Some(p) = proto {
        obj.prototype = Value::Object(p);
    }
    let obj = heap.alloc_object(obj)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        stamp(heap, obj, CTX_KEY, Value::Int(ctx as i32))?;
        stamp(heap, obj, XML_CTX_KEY, Value::Int(ctx as i32))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

fn n_serialize_to_string(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = xml_ctx_of(heap, this)?;
    let Some(node_val) = args.first().copied() else {
        return Err(err_type("serializeToString: 1 argument required"));
    };
    let apis =
        web_apis(ContextId(ctx)).ok_or_else(|| err_type("XMLSerializer: context is gone"))?;
    let node = {
        let apis = apis.borrow();
        target_node(heap, node_val, &apis)?
    };
    let out = {
        let doc = apis.borrow().live_document()?;
        let doc = doc.borrow();
        let mut out = String::new();
        write_node(&doc, node, 0, &mut out)?;
        out
    };
    let str = heap.alloc_str(&out)?;
    Ok(Value::Str(str))
}

pub fn install_xml(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    heap.mark_native_constructor(n_xml_ctor as NativeFn);
    let proto = alloc_ordinary(heap)?;
    let _ctor = with_temp_root(heap, Value::Object(proto), |heap| {
        native_data(heap, proto, "serializeToString", n_serialize_to_string)?;
        define_to_string_tag(heap, proto, "XMLSerializer")?;
        let ctor =
            new_native_function(heap, "XMLSerializer", n_xml_ctor, 0).map_err(|_| AllocError)?;
        with_temp_root(heap, Value::Object(ctor), |heap| {
            stamp(heap, ctor, "prototype", Value::Object(proto))?;
            stamp(heap, ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
            stamp(heap, global, "XMLSerializer", Value::Object(ctor))?;
            Ok(())
        })?;
        Ok::<_, AllocError>(ctor)
    })?;
    XML_PROTOS.with(|p| {
        p.borrow_mut().insert(ctx.0, proto);
    });
    Ok(())
}

pub fn remove_xml_context(ctx: ContextId) {
    XML_PROTOS.with(|p| {
        p.borrow_mut().remove(&ctx.0);
    });
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use bowser_dom::Document;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<std::cell::RefCell<Document>>,
    }

    fn setup(html: &str) -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(std::cell::RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("page web apis install"),
        );
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        install_xml(vm.heap_mut(), global, ctx).expect("install_xml");
        Fx { vm, doc }
    }

    fn install_bare() -> (Heap, Gc<Object>, ContextId) {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(77);
        install_xml(&mut heap, global, ctx).unwrap();
        (heap, global, ctx)
    }

    fn eval_str(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn global_has_constructor_and_prototype() {
        let (heap, global, _) = install_bare();
        let ctor = heap
            .get_property(global, Wtf8::from_str("XMLSerializer"))
            .unwrap()
            .value;
        let Value::Object(ctor) = ctor else {
            panic!("ctor")
        };
        let proto = heap
            .get_property(ctor, Wtf8::from_str("prototype"))
            .unwrap()
            .value;
        let Value::Object(proto) = proto else {
            panic!("proto")
        };
        assert!(
            heap.get_property(proto, Wtf8::from_str("serializeToString"))
                .is_some()
        );
    }

    #[test]
    fn serializes_element_with_attributes_and_escaping() {
        let mut fx = setup(r#"<div id="a" title="x&amp;&quot;y"><b>hi &amp; bye</b></div>"#);
        let out = eval_str(
            &mut fx,
            "new XMLSerializer().serializeToString(document.getElementById('a'))",
        );
        assert_eq!(
            out,
            "<div id=\"a\" title=\"x&amp;&quot;y\"><b>hi &amp; bye</b></div>"
        );
    }

    #[test]
    fn empty_element_uses_self_closing_form() {
        let mut fx = setup("<div id='a'><br></div>");
        let out = eval_str(
            &mut fx,
            "new XMLSerializer().serializeToString(document.getElementById('a'))",
        );
        assert_eq!(out, "<div id=\"a\"><br/></div>");
    }

    #[test]
    fn serializes_comment_and_text_nodes() {
        let mut fx = setup("<div id='a'>a<!--c-->b</div>");
        let out = eval_str(
            &mut fx,
            "var e=document.getElementById('a');new XMLSerializer().serializeToString(e.childNodes[0])+'|'+new XMLSerializer().serializeToString(e.childNodes[1])+'|'+new XMLSerializer().serializeToString(e.childNodes[2])",
        );
        assert_eq!(out, "a|<!--c-->|b");
    }

    #[test]
    fn serializes_document_concatenating_children() {
        let mut fx = setup("<div>a</div><div>b</div>");
        let out = eval_str(&mut fx, "new XMLSerializer().serializeToString(document)");
        assert!(out.contains("<div>a</div>"));
        assert!(out.contains("<div>b</div>"));
    }

    #[test]
    fn missing_argument_throws() {
        let mut fx = setup("<div></div>");
        assert!(
            fx.vm
                .eval("new XMLSerializer().serializeToString()")
                .is_err()
        );
    }

    #[test]
    fn wrong_receiver_throws() {
        let mut fx = setup("<div id='a'></div>");
        let src = "var f=new XMLSerializer().serializeToString;f(document.getElementById('a'))";
        assert!(fx.vm.eval(src).is_err());
    }

    #[test]
    fn teardown_drops_proto_table() {
        let (_heap, _global, ctx) = install_bare();
        remove_xml_context(ctx);
        assert!(!XML_PROTOS.with(|p| p.borrow().contains_key(&ctx.0)));
    }
}
