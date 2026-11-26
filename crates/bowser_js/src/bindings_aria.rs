//! Reflection of ARIA string attributes as camel-cased `Element` accessors.
//!
//! Chrome exposes `ariaLabel`, `ariaAtomic`, and friends as accessor pairs on
//! `Element.prototype`, backed by the corresponding lowercase, hyphenated
//! content attribute. This module installs that surface on Bowser's single
//! shared element prototype (the engine does not model per-interface
//! prototypes). Each accessor reads and writes the live DOM attribute, so
//! `setAttribute('aria-label', ...)` is immediately visible through
//! `el.ariaLabel` and setting the IDL property writes the attribute.
//!
//! Eight ARIA element/object references exposed by newer Chrome (`ariaLabel...
//! Elements`, `ariaActiveDescendantElement`, and friends) are installed as
//! null-returning getters with no-op setters: the engine has no element-reference
//! conversion, so these are documented divergences rather than silent success
//! stubs. `ariaNotify` is separate: Chrome 158 exposes it as a writable data
//! property on `Element.prototype`, so assigning it creates an own property and
//! never writes an `aria-notify` content attribute.
//!
//! Wiring: add `mod bindings_aria;` to `lib.rs` and call
//! `install_aria_reflection(heap, element_proto)?` inside the existing
//! `with_temp_root(element_proto, ...)` installation block in
//! `bindings.rs::install_web_apis_inner`, after the core attribute natives are
//! installed. The context is derived from each receiver's hidden `CTX_KEY`.

use crate::bindings::{after_dom_mutation_all, apis_rc, target_node};
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{AccessorProp, NativeError, Property, Value};
use bowser_dom::NodeId;

/// (IDL property, content attribute) pairs for the string-valued ARIA
/// reflection accessors Chrome 158 ships as writable accessor pairs. Used by
/// the completeness test so the macro installation table cannot silently lose
/// an entry.
#[cfg(test)]
const STRING_ATTRS: &[(&str, &str)] = &[
    ("ariaAtomic", "aria-atomic"),
    ("ariaAutoComplete", "aria-autocomplete"),
    ("ariaBrailleLabel", "aria-braillelabel"),
    ("ariaBrailleRoleDescription", "aria-brailleroledescription"),
    ("ariaBusy", "aria-busy"),
    ("ariaChecked", "aria-checked"),
    ("ariaColCount", "aria-colcount"),
    ("ariaColIndex", "aria-colindex"),
    ("ariaColIndexText", "aria-colindextext"),
    ("ariaColSpan", "aria-colspan"),
    ("ariaCurrent", "aria-current"),
    ("ariaDescription", "aria-description"),
    ("ariaDisabled", "aria-disabled"),
    ("ariaExpanded", "aria-expanded"),
    ("ariaHasPopup", "aria-haspopup"),
    ("ariaHidden", "aria-hidden"),
    ("ariaInvalid", "aria-invalid"),
    ("ariaKeyShortcuts", "aria-keyshortcuts"),
    ("ariaLabel", "aria-label"),
    ("ariaLevel", "aria-level"),
    ("ariaLive", "aria-live"),
    ("ariaModal", "aria-modal"),
    ("ariaMultiLine", "aria-multiline"),
    ("ariaMultiSelectable", "aria-multiselectable"),
    ("ariaOrientation", "aria-orientation"),
    ("ariaPlaceholder", "aria-placeholder"),
    ("ariaPosInSet", "aria-posinset"),
    ("ariaPressed", "aria-pressed"),
    ("ariaReadOnly", "aria-readonly"),
    ("ariaRelevant", "aria-relevant"),
    ("ariaRequired", "aria-required"),
    ("ariaRoleDescription", "aria-roledescription"),
    ("ariaRowCount", "aria-rowcount"),
    ("ariaRowIndex", "aria-rowindex"),
    ("ariaRowIndexText", "aria-rowindextext"),
    ("ariaRowSpan", "aria-rowspan"),
    ("ariaSelected", "aria-selected"),
    ("ariaSetSize", "aria-setsize"),
    ("ariaSort", "aria-sort"),
    ("ariaValueMax", "aria-valuemax"),
    ("ariaValueMin", "aria-valuemin"),
    ("ariaValueNow", "aria-valuenow"),
    ("ariaValueText", "aria-valuetext"),
];

/// ARIA properties whose getter returns `null` (unimplemented element refs).
#[cfg(test)]
const NULL_GETTERS: &[&str] = &[
    "ariaActionsElements",
    "ariaActiveDescendantElement",
    "ariaControlsElements",
    "ariaDescribedByElements",
    "ariaDetailsElements",
    "ariaErrorMessageElements",
    "ariaFlowToElements",
    "ariaLabelledByElements",
];

fn receiver(heap: &Heap, this: Value) -> Result<(RcApis, NodeId), NativeError> {
    let apis = apis_rc(heap, this)?;
    let node = target_node(heap, this, &apis.borrow())?;
    Ok((apis, node))
}

type RcApis = std::rc::Rc<std::cell::RefCell<crate::bindings::WebApis>>;

fn invalid_receiver() -> NativeError {
    NativeError::TypeError("Failed to execute ARIA reflection: Illegal invocation".into())
}

fn string_getter_impl(heap: &mut Heap, this: Value, attr: &str) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this).map_err(|_| invalid_receiver())?;
    let getter = {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| invalid_receiver())?;
        doc.borrow().get_attribute(node, attr).map(str::to_owned)
    };
    match getter {
        Some(text) => Ok(heap.alloc_str(&text).map(Value::Str)?),
        None => Ok(Value::Null),
    }
}

fn string_setter_impl(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    attr: &str,
) -> Result<Value, NativeError> {
    let (apis, node) = receiver(heap, this).map_err(|_| invalid_receiver())?;
    let value = match args.first() {
        None | Some(Value::Null | Value::Undefined) => None,
        Some(v) => Some(crate::bindings::arg_to_string(heap, *v)?),
    };
    {
        let a = apis.borrow();
        let doc = a.live_document().map_err(|_| invalid_receiver())?;
        let mut doc = doc.borrow_mut();
        match value {
            None => doc.remove_attribute(node, attr),
            Some(text) => doc.set_attribute(node, attr, &text),
        }
    }
    after_dom_mutation_all(heap, &mut apis.borrow_mut(), &[node])?;
    Ok(Value::Undefined)
}

fn null_getter(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Null)
}

fn null_setter(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

macro_rules! install_string_pair {
    ($heap:expr, $proto:expr, $(($js:literal, $attr:literal)),+ $(,)?) => {{
        $(
            {
                fn get_fn(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
                    string_getter_impl(heap, this, $attr)
                }
                fn set_fn(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
                    string_setter_impl(heap, this, args, $attr)
                }
                let getter = new_native_function($heap, $js, get_fn, 0)?;
                let setter = new_native_function($heap, $js, set_fn, 1)?;
                $heap.define_accessor_str($proto, $js, AccessorProp::new(Value::Object(getter), Value::Object(setter)))?;
            }
        )+
    }};
}

macro_rules! install_null_pair {
    ($heap:expr, $proto:expr, $($js:literal),+ $(,)?) => {{
        $(
            {
                let getter = new_native_function($heap, concat!("get ", $js), null_getter, 0)?;
                let setter = new_native_function($heap, concat!("set ", $js), null_setter, 1)?;
                $heap.define_accessor_str($proto, $js, AccessorProp::new(Value::Object(getter), Value::Object(setter)))?;
            }
        )+
    }};
}

/// Install the 52 ARIA reflection accessors on `element_proto`.
pub fn install_aria_reflection(
    heap: &mut Heap,
    element_proto: Gc<crate::value::Object>,
) -> Result<(), NativeError> {
    // Chrome 158 exposes `ariaNotify` as a writable data property on
    // `Element.prototype`, not as an attribute-backing accessor: assigning it
    // creates an own property and does not set `aria-notify`.
    heap.define_property_str(
        element_proto,
        "ariaNotify",
        Property::data(Value::Undefined),
    )?;

    install_string_pair!(
        heap,
        element_proto,
        ("ariaAtomic", "aria-atomic"),
        ("ariaAutoComplete", "aria-autocomplete"),
        ("ariaBrailleLabel", "aria-braillelabel"),
        ("ariaBrailleRoleDescription", "aria-brailleroledescription"),
        ("ariaBusy", "aria-busy"),
        ("ariaChecked", "aria-checked"),
        ("ariaColCount", "aria-colcount"),
        ("ariaColIndex", "aria-colindex"),
        ("ariaColIndexText", "aria-colindextext"),
        ("ariaColSpan", "aria-colspan"),
        ("ariaCurrent", "aria-current"),
        ("ariaDescription", "aria-description"),
        ("ariaDisabled", "aria-disabled"),
        ("ariaExpanded", "aria-expanded"),
        ("ariaHasPopup", "aria-haspopup"),
        ("ariaHidden", "aria-hidden"),
        ("ariaInvalid", "aria-invalid"),
        ("ariaKeyShortcuts", "aria-keyshortcuts"),
        ("ariaLabel", "aria-label"),
        ("ariaLevel", "aria-level"),
        ("ariaLive", "aria-live"),
        ("ariaModal", "aria-modal"),
        ("ariaMultiLine", "aria-multiline"),
        ("ariaMultiSelectable", "aria-multiselectable"),
        ("ariaOrientation", "aria-orientation"),
        ("ariaPlaceholder", "aria-placeholder"),
        ("ariaPosInSet", "aria-posinset"),
        ("ariaPressed", "aria-pressed"),
        ("ariaReadOnly", "aria-readonly"),
        ("ariaRelevant", "aria-relevant"),
        ("ariaRequired", "aria-required"),
        ("ariaRoleDescription", "aria-roledescription"),
        ("ariaRowCount", "aria-rowcount"),
        ("ariaRowIndex", "aria-rowindex"),
        ("ariaRowIndexText", "aria-rowindextext"),
        ("ariaRowSpan", "aria-rowspan"),
        ("ariaSelected", "aria-selected"),
        ("ariaSetSize", "aria-setsize"),
        ("ariaSort", "aria-sort"),
        ("ariaValueMax", "aria-valuemax"),
        ("ariaValueMin", "aria-valuemin"),
        ("ariaValueNow", "aria-valuenow"),
        ("ariaValueText", "aria-valuetext"),
    );
    install_null_pair!(
        heap,
        element_proto,
        "ariaActionsElements",
        "ariaActiveDescendantElement",
        "ariaControlsElements",
        "ariaDescribedByElements",
        "ariaErrorMessageElements",
        "ariaFlowToElements",
        "ariaLabelledByElements",
        "ariaDetailsElements",
    );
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
            bowser_dom::Document::parse_html(b"<body><div id=x></div></body>").0,
        ));
        vm.install_page_web_apis(
            doc.clone(),
            bowser_url::parse("http://example.test/", None).unwrap(),
            "Test/1.0",
        )
        .expect("install");
        let global = match vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            _ => panic!("globalThis"),
        };
        let doc_val = match vm.eval("document").unwrap() {
            Value::Object(d) => d,
            _ => panic!("document"),
        };
        let element_proto = vm.heap().get(doc_val).prototype;
        install_aria_reflection(
            vm.heap_mut(),
            match element_proto {
                Value::Object(o) => o,
                _ => panic!("proto"),
            },
        )
        .expect("install aria");
        let _ = global;
        (vm, doc)
    }

    #[test]
    fn aria_surface_matches_chrome_158() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(
                &mut vm,
                "Object.getOwnPropertyNames(Element.prototype).filter(n=>n.startsWith('aria')).length"
            ),
            "52"
        );
        for name in [
            "ariaColIndexText",
            "ariaRowIndexText",
            "ariaActionsElements",
            "ariaErrorMessageElements",
        ] {
            assert_eq!(
                eval(
                    &mut vm,
                    &format!("typeof Object.getOwnPropertyDescriptor(Element.prototype,'{name}')")
                ),
                "object"
            );
        }
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.ariaRowIndexText='row 4';return e.getAttribute('aria-rowindextext')})()"
            ),
            "row 4"
        );
    }

    #[test]
    fn aria_every_chrome_property_is_installed() {
        let (mut vm, _doc) = vm();
        for (js, _attr) in STRING_ATTRS {
            assert_eq!(
                eval(
                    &mut vm,
                    &format!("typeof Object.getOwnPropertyDescriptor(Element.prototype,'{js}')")
                ),
                "object",
                "missing string accessor {js}"
            );
        }
        for js in NULL_GETTERS {
            assert_eq!(
                eval(
                    &mut vm,
                    &format!("typeof Object.getOwnPropertyDescriptor(Element.prototype,'{js}')")
                ),
                "object",
                "missing null getter {js}"
            );
        }
        assert_eq!(
            eval(
                &mut vm,
                "typeof Object.getOwnPropertyDescriptor(Element.prototype,'ariaNotify')"
            ),
            "object"
        );
        assert_eq!(
            STRING_ATTRS.len() + NULL_GETTERS.len() + 1,
            52,
            "Chrome 158 ships 52 aria-named own properties"
        );
    }

    #[test]
    fn aria_reflects_string_attributes() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(&mut vm, "document.getElementById('x').ariaLabel"),
            "null"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.setAttribute('aria-label','hello');return e.ariaLabel})()"
            ),
            "hello"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.ariaLabel='world';return e.getAttribute('aria-label')})()"
            ),
            "world"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.ariaLabel=null;return e.hasAttribute('aria-label')})()"
            ),
            "false"
        );
    }

    #[test]
    fn aria_accessors_have_browser_shape() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(
                &mut vm,
                "Object.getOwnPropertyDescriptor(Element.prototype,'ariaLabel').get.length"
            ),
            "0"
        );
        assert_eq!(
            eval(
                &mut vm,
                "Object.getOwnPropertyDescriptor(Element.prototype,'ariaLabel').set.length"
            ),
            "1"
        );
        assert_eq!(
            eval(
                &mut vm,
                "typeof Object.getOwnPropertyDescriptor(Element.prototype,'ariaNotify')"
            ),
            "object"
        );
        assert_eq!(
            eval(&mut vm, "document.getElementById('x').ariaNotify"),
            "undefined"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const e=document.getElementById('x');e.ariaNotify='x';return e.ariaNotify+'|'+e.getAttribute('aria-notify')})()"
            ),
            "x|null"
        );
    }
}
