//! Reflection of common `Element` IDL attributes as live content-attribute accessors.
//!
//! Chrome exposes `id`, `className`, `title`, `lang`, `dir`, and friends as
//! accessor pairs on `HTMLElement.prototype` / `Element.prototype`. Bowser has
//! one shared element prototype and its own attribute bookkeeping, so this
//! module installs the same names on that prototype and reads/writes the live
//! DOM attribute on every access. `setAttribute` is therefore immediately
//! visible through the IDL property and vice versa.
//!
//! Wiring: add `mod bindings_element_reflection;` to `lib.rs` and call
//! `install_element_reflection(heap, element_proto)?` inside the existing
//! `with_temp_root(element_proto, ...)` block in
//! `bindings.rs::install_web_apis_inner`, after the core attribute natives.

use crate::bindings::{after_dom_mutation_all, apis_rc, target_node};
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, Value};
use bowser_dom::NodeId;
use std::cell::RefCell;
use std::rc::Rc;

type RcApis = Rc<RefCell<crate::bindings::WebApis>>;

fn receiver(heap: &Heap, this: Value) -> Result<(RcApis, NodeId), NativeError> {
    let apis = apis_rc(heap, this)?;
    let node = target_node(heap, this, &apis.borrow())?;
    Ok((apis, node))
}

fn illegal(name: &str) -> NativeError {
    NativeError::TypeError(format!(
        "Failed to execute '{name}' on 'Element': Illegal invocation"
    ))
}

fn string_get(
    heap: &mut Heap,
    this: Value,
    attr: &str,
    default: &str,
) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this)?;
    let text = {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal(attr))?;
        doc.borrow()
            .get_attribute(node, attr)
            .unwrap_or(default)
            .to_owned()
    };
    heap.alloc_str(&text)
        .map(Value::Str)
        .map_err(NativeError::from)
}

fn string_set(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    attr: &str,
) -> Result<Value, NativeError> {
    let value = match args.first() {
        Some(v) => crate::bindings::arg_to_string(heap, *v)?,
        None => {
            return Err(NativeError::TypeError(format!(
                "Failed to set the '{attr}' property on 'Element': 1 argument required, but only 0 present."
            )));
        }
    };
    let (apis, node) = receiver(heap, this)?;
    {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal(attr))?;
        let mut doc = doc.borrow_mut();
        if value.is_empty() {
            doc.remove_attribute(node, attr);
        } else {
            doc.set_attribute(node, attr, &value);
        }
    }
    after_dom_mutation_all(heap, &mut apis.borrow_mut(), &[node])?;
    Ok(Value::Undefined)
}
fn bool_get(heap: &Heap, this: Value, attr: &str) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this)?;
    let present = {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal(attr))?;
        doc.borrow().has_attribute(node, attr)
    };
    Ok(Value::Bool(present))
}

fn bool_set(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    attr: &str,
) -> Result<Value, NativeError> {
    let on = args.first().is_some_and(|v| v.is_truthy());
    let (apis, node) = receiver(heap, this)?;
    {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal(attr))?;
        let mut doc = doc.borrow_mut();
        if on {
            doc.set_attribute(node, attr, "");
        } else {
            doc.remove_attribute(node, attr);
        }
    }
    after_dom_mutation_all(heap, &mut apis.borrow_mut(), &[node])?;
    Ok(Value::Undefined)
}

fn tabindex_get(heap: &Heap, this: Value) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this)?;
    let text = {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal("tabIndex"))?;
        doc.borrow()
            .get_attribute(node, "tabindex")
            .map(str::to_owned)
    };
    let Some(text) = text else {
        return Ok(Value::Int(-1));
    };
    let Ok(parsed) = text.trim().parse::<i64>() else {
        return Ok(Value::Int(0));
    };
    Ok(Value::Int(parsed.clamp(-32768, 2147483647) as i32))
}

fn tabindex_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let n = match args.first() {
        Some(Value::Int(i)) => *i as i64,
        Some(Value::Float(f)) if f.is_finite() => f.trunc() as i64,
        _ => 0,
    }
    .clamp(-32768, 2147483647);
    let (apis, node) = receiver(heap, this)?;
    {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal("tabIndex"))?;
        let mut doc = doc.borrow_mut();
        if n == -1 {
            doc.remove_attribute(node, "tabindex");
        } else {
            doc.set_attribute(node, "tabindex", &n.to_string());
        }
    }
    after_dom_mutation_all(heap, &mut apis.borrow_mut(), &[node])?;
    Ok(Value::Undefined)
}

fn spellcheck_get(heap: &Heap, this: Value) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this)?;
    let text = {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal("spellcheck"))?;
        doc.borrow()
            .get_attribute(node, "spellcheck")
            .map(str::to_owned)
    };
    Ok(Value::Bool(match text.as_deref() {
        Some("false") => false,
        Some("true") => true,
        _ => true,
    }))
}

fn spellcheck_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let on = args.first().is_some_and(|v| v.is_truthy());
    let (apis, node) = receiver(heap, this)?;
    {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| illegal("spellcheck"))?;
        let mut doc = doc.borrow_mut();
        if on {
            doc.remove_attribute(node, "spellcheck");
        } else {
            doc.set_attribute(node, "spellcheck", "false");
        }
    }
    after_dom_mutation_all(heap, &mut apis.borrow_mut(), &[node])?;
    Ok(Value::Undefined)
}
macro_rules! string_accessors {
    ($heap:expr, $proto:expr; $($idl:literal => $attr:literal),* $(,)?) => {
        $(
            {
                fn getter(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
                    string_get(heap, this, $attr, "")
                }
                fn setter(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
                    string_set(heap, this, args, $attr)
                }
                crate::bindings::def_accessor($heap, $proto, $idl, getter as NativeFn, setter as NativeFn)?;
            }
        )*
    };
}

macro_rules! bool_accessors {
    ($heap:expr, $proto:expr; $($idl:literal => $attr:literal),* $(,)?) => {
        $(
            {
                fn getter(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
                    bool_get(heap, this, $attr)
                }
                fn setter(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
                    bool_set(heap, this, args, $attr)
                }
                crate::bindings::def_accessor($heap, $proto, $idl, getter as NativeFn, setter as NativeFn)?;
            }
        )*
    };
}

/// Install the reflected accessors on Bowser's shared element prototype.
///
/// The prototype is already rooted by its caller; each accessor derives the
/// realm from the receiver's `CTX_KEY`, so stale wrappers from a disposed page
/// fail closed rather than reaching another document.
pub fn install_element_reflection(
    heap: &mut Heap,
    proto: Gc<Object>,
) -> Result<(), crate::bindings::ApiError> {
    use crate::value::NativeFn;
    string_accessors!(heap, proto;
        "id" => "id",
        "className" => "class",
        "title" => "title",
        "lang" => "lang",
        "dir" => "dir",
        "slot" => "slot",
    );
    bool_accessors!(heap, proto;
        "hidden" => "hidden",
        "inert" => "inert",
    );
    fn tab_get(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
        tabindex_get(heap, this)
    }
    fn tab_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
        tabindex_set(heap, this, args)
    }
    crate::bindings::def_accessor(
        heap,
        proto,
        "tabIndex",
        tab_get as NativeFn,
        tab_set as NativeFn,
    )?;
    fn spell_get(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
        spellcheck_get(heap, this)
    }
    fn spell_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
        spellcheck_set(heap, this, args)
    }
    crate::bindings::def_accessor(
        heap,
        proto,
        "spellcheck",
        spell_get as NativeFn,
        spell_set as NativeFn,
    )?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn eval(vm: &mut Vm, src: &str) -> String {
        let v = vm.eval(src).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".into(),
            Value::Undefined => "undefined".into(),
            other => format!("{other:?}"),
        }
    }

    fn vm() -> (Vm, Rc<RefCell<bowser_dom::Document>>) {
        let mut vm = Vm::new();
        let doc = Rc::new(RefCell::new(
            bowser_dom::Document::parse_html(
                b"<body><div id=x class='a b' title=t lang=en dir=ltr slot=s hidden inert tabindex='2' spellcheck='false'>q</div></body>",
            )
            .0,
        ));
        vm.install_page_web_apis(
            doc.clone(),
            bowser_url::parse("http://example.test/", None).unwrap(),
            "Test/1.0",
        )
        .expect("install");
        // The accessors come from production's install_web_apis_inner, so the
        // tests exercise the real page wiring rather than a second install.
        (vm, doc)
    }

    #[test]
    fn reflected_attributes_read_live_values() {
        let (mut vm, _doc) = vm();
        let src = "(()=>{const e=document.getElementById('x');\
                   return [e.id,e.className,e.title,e.lang,e.dir,e.slot,\
                   e.hidden,e.inert,e.tabIndex,e.spellcheck].join('|')})()";
        assert_eq!(eval(&mut vm, src), "x|a b|t|en|ltr|s|true|true|2|false");
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.setAttribute('title','z');return e.title})()"
            ),
            "z"
        );
    }

    #[test]
    fn reflected_setters_write_through_to_attributes() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.id='y';e.className='c';e.title='';e.lang='fr';e.hidden=false;e.inert=true;e.tabIndex=5;e.spellcheck=true;return [e.getAttribute('id'),e.getAttribute('class'),e.getAttribute('title'),e.getAttribute('lang'),e.hasAttribute('hidden'),e.hasAttribute('inert'),e.getAttribute('tabindex'),e.hasAttribute('spellcheck')].join('|')})()"
            ),
            "y|c||fr|false|true|5|false"
        );
    }

    #[test]
    fn string_setters_require_an_argument() {
        let (mut vm, _doc) = vm();
        let out = eval(
            &mut vm,
            "(()=>{const e=document.getElementById('x');const d=Object.getOwnPropertyDescriptor(Element.prototype,'id');let m='';try{d.set.call(e)}catch(err){m=String(err)}return [m.includes('1 argument required'),e.getAttribute('id')].join('|')})()",
        );
        assert_eq!(out, "true|x");
    }

    #[test]
    fn tab_index_defaults_and_clamps() {
        assert_eq!(
            {
                let (mut vm, _doc) = vm();
                eval(
                    &mut vm,
                    "(()=>{const d=document.createElement('div');const a=d.tabIndex;d.setAttribute('tabindex','bogus');const b=d.tabIndex;d.tabIndex=-1;return [a,b,d.hasAttribute('tabindex')].join('|')})()",
                )
            },
            "-1|0|false"
        );
    }

    #[test]
    fn accessors_are_on_the_element_prototype() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const d=Object.getOwnPropertyDescriptor(Element.prototype,'id');return [typeof d.get,typeof d.set,d.enumerable,d.configurable].join('|')})()"
            ),
            "function|function|true|true"
        );
    }
}
