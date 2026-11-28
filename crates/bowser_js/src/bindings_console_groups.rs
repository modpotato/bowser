//! `console.group`, `console.groupCollapsed`, and `console.groupEnd`.
//!
//! Chrome exposes these as ordinary console methods with `length === 0`,
//! enumerable/writable/configurable own properties, and no return value. This
//! module adds the same surface to the engine's console object. Bowser has no
//! developer-tools front end, so a group is represented honestly as a set of
//! indented lines routed through the same `console.log` used by `console.table`:
//! `group()` and `groupCollapsed()` prefix their label with two spaces per
//! open group, and `groupEnd()` pops one level. Nested labels are not
//! distinguishable from ordinary indented log records.
//!
//! Divergences: Chrome's console groups are a DevTools protocol event, not
//! text, and an unbalanced `groupEnd()` is ignored there while this module
//! also ignores it (the depth floor is zero). The depth is clamped to 256
//! levels to keep a hostile page from building an unbounded indent string;
//! the hidden depth property is non-enumerable. A detached call uses the
//! receiver's own `log` method, exactly like the existing `console.table`.
//!
//! # Wiring
//!
//! In `bindings.rs::install_web_apis_inner`, after `console.table`:
//!
//! ```ignore
//! crate::bindings_console_groups::install_console_groups(heap, global)?;
//! ```
//!
//! No state is kept outside the console object, so there is no teardown hook.

use crate::bindings::ApiError;
use crate::builtin_object_array::call_function;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, Property, Value};
use crate::wtf8::Wtf8;

const DEPTH_KEY: &str = "\u{0}bowser:console-groups:depth";
const MAX_DEPTH: usize = 256;

/// Install the three grouping methods on the realm's console object.
pub fn install_console_groups(
    heap: &mut Heap,
    global: Gc<crate::value::Object>,
) -> Result<(), ApiError> {
    let console = match heap.get_property(global, Wtf8::from_str("console")) {
        Some(Property {
            value: Value::Object(o),
            ..
        }) => o,
        _ => return Ok(()),
    };
    if heap
        .get_property(console, Wtf8::from_str("group"))
        .is_some()
    {
        return Ok(());
    }
    let group =
        new_native_function(heap, "group", n_group, 0).map_err(|_| ApiError::OutOfMemory)?;
    let collapsed = new_native_function(heap, "groupCollapsed", n_group, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    let end =
        new_native_function(heap, "groupEnd", n_group_end, 0).map_err(|_| ApiError::OutOfMemory)?;
    heap.define_property_str(console, "group", Property::data(Value::Object(group)))
        .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    heap.define_property_str(
        console,
        "groupCollapsed",
        Property::data(Value::Object(collapsed)),
    )
    .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    heap.define_property_str(console, "groupEnd", Property::data(Value::Object(end)))
        .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    Ok(())
}

fn hidden_depth(heap: &Heap, console: Gc<crate::value::Object>) -> usize {
    match heap.get_property(console, Wtf8::from_str(DEPTH_KEY)) {
        Some(Property {
            value: Value::Int(n),
            ..
        }) if n >= 0 => (n as usize).min(MAX_DEPTH),
        _ => 0,
    }
}

fn set_hidden_depth(
    heap: &mut Heap,
    console: Gc<crate::value::Object>,
    depth: usize,
) -> Result<(), NativeError> {
    heap.define_property_str(
        console,
        DEPTH_KEY,
        Property {
            value: Value::Int(depth.min(MAX_DEPTH) as i32),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    Ok(())
}

fn console_of(_heap: &Heap, this: Value) -> Result<Gc<crate::value::Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(NativeError::TypeError(
            "console.group: Illegal invocation".into(),
        )),
    }
}

fn log_method(heap: &mut Heap, console: Gc<crate::value::Object>) -> Result<Value, NativeError> {
    let log = heap
        .get_property(console, Wtf8::from_str("log"))
        .map(|p| p.value)
        .ok_or_else(|| NativeError::TypeError("console.group: no log method".into()))?;
    if !crate::builtin_object_array::is_callable(heap, log) {
        return Err(NativeError::TypeError(
            "console.group: log is not callable".into(),
        ));
    }
    Ok(log)
}

fn n_group(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    // Keep the receiver alive across the allocations below: `this` is a bare
    // JS handle and is not a GC root of its own.
    let root = heap.protect(Value::Object(console));
    let depth = hidden_depth(heap, console);
    let mut text = "  ".repeat(depth + 1);
    for (i, arg) in args.iter().enumerate() {
        if i != 0 {
            text.push(' ');
        }
        let s = crate::builtin_object_array::to_string_js_str(heap, *arg)?;
        text.push_str(&s.as_wtf8().to_utf8_lossy());
    }
    let line = heap.alloc_str(&text)?;
    set_hidden_depth(heap, console, depth + 1)?;
    let log = log_method(heap, console)?;
    call_function(heap, log, this, &[Value::Str(line)])?;
    heap.release_temp(root);
    Ok(Value::Undefined)
}

fn n_group_end(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    let root = heap.protect(Value::Object(console));
    let depth = hidden_depth(heap, console);
    set_hidden_depth(heap, console, depth.saturating_sub(1))?;
    heap.release_temp(root);
    Ok(Value::Undefined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn eval(vm: &mut Vm, src: &str) -> String {
        let value = vm.eval(src).expect("eval");
        match value {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            Value::Int(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn vm() -> Vm {
        let mut vm = Vm::new();
        let doc = Rc::new(RefCell::new(
            bowser_dom::Document::parse_html(b"<body></body>").0,
        ));
        vm.install_page_web_apis(
            doc,
            bowser_url::parse("http://example.test/", None).unwrap(),
            "Test/1.0",
        )
        .expect("install page apis");
        vm
    }

    #[test]
    fn group_methods_have_browser_function_shape() {
        let mut vm = vm();
        for name in ["group", "groupCollapsed", "groupEnd"] {
            assert_eq!(eval(&mut vm, &format!("typeof console.{name}")), "function");
            assert_eq!(eval(&mut vm, &format!("console.{name}.name")), name);
            assert_eq!(eval(&mut vm, &format!("console.{name}.length")), "0");
            let desc = eval(
                &mut vm,
                &format!(
                    "(()=>{{const d=Object.getOwnPropertyDescriptor(console,'{name}');return [d.writable,d.enumerable,d.configurable].join(',')}})()"
                ),
            );
            assert_eq!(desc, "true,true,true");
        }
    }

    #[test]
    fn nested_groups_indent_and_end_pops() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.group('one'); console.log('body'); console.groupCollapsed('two'); \
             console.log('deep'); console.groupEnd(); console.log('back'); \
             console.groupEnd(); console.log('root'); console.log=old; out.join('|')",
        );
        assert_eq!(text, "  one|body|    two|deep|back|root");
    }

    #[test]
    fn group_returns_undefined_and_end_is_floor_clamped() {
        let mut vm = vm();
        let values = eval(
            &mut vm,
            "var old=console.log; console.log=function(){}; \
             var r=[console.group('x'), console.groupEnd(), console.groupEnd()].map(function(v){return typeof v}); \
             console.log=old; r.join(',')",
        );
        assert_eq!(values, "undefined,undefined,undefined");
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.groupEnd(); console.group('x'); console.log=old; out.join('|')",
        );
        assert_eq!(text, "  x");
    }

    #[test]
    fn group_coerces_labels_and_accepts_no_arguments() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.group(); console.log(1,null,true); console.group(5); \
             console.groupEnd(); console.groupEnd(); console.log=old; out.join('|')",
        );
        assert!(text.starts_with("  |"), "{text}");
        assert!(text.contains("5"), "{text}");
    }

    #[test]
    fn group_joins_multiple_labels_like_console_log() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.group('a', 2, null); console.groupEnd(); console.log=old; out.join('|')",
        );
        assert_eq!(text, "  a 2 null");
    }

    #[test]
    fn primitive_receiver_is_rejected() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var r='no-error'; try { console.group.call(1, 'x') } \
             catch (e) { r = 'caught:' + typeof e } String(r)",
        );
        assert!(text.starts_with("caught:"), "{text}");
        assert_ne!(text, "no-error");
    }

    #[test]
    fn hidden_depth_is_not_enumerable() {
        let mut vm = vm();
        let keys = eval(
            &mut vm,
            "console.group('x'); console.groupEnd(); Object.keys(console).filter(k=>k.indexOf('group')>=0).join(',')",
        );
        assert!(keys.contains("group"), "{keys}");
        assert!(!keys.contains('\0'), "{keys}");
    }
}
