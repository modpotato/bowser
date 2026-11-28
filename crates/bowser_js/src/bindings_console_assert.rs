//! `console.assert`, `console.dir`, and `console.trace`.
//!
//! Chrome exposes these as ordinary console methods with `length === 0` and
//! writable/enumerable/configurable own properties. `assert` emits only when
//! its first argument is falsy; `dir` emits object-style records; `trace`
//! emits a labelled record with a call stack.
//!
//! Bowser has no DevTools front end and no source-level stack capture for
//! native console methods, so this module routes text records through the
//! current `console.warn` (`assert`) or `console.log` (`dir`, `trace`) method,
//! in the same style as `console.table`, `console.group`, and `console.count`.
//! The explanatory prefix (`Assertion failed: `, `DIR: `, `Trace: `) stands in
//! for Chrome's protocol event type. Record bodies are JS string coercions,
//! not an inspector rendering, so `dir({a: 1})` prints `[object Object]`
//! instead of an expandable object tree. A page that overrides `console.log`
//! can therefore observe these records, which Chrome's protocol events hide.
//! Primitive receivers throw `TypeError`, matching the other Bowser console
//! islands; Chrome ignores the receiver here.
//!
//! # Wiring
//!
//! In `bindings.rs::install_web_apis_inner`, after `console.count`:
//!
//! ```ignore
//! crate::bindings_console_assert::install_console_assert(heap, global)?;
//! ```
//!
//! No teardown hook is needed: the methods have no Rust-side state.

use crate::bindings::ApiError;
use crate::builtin_object_array::{call_function, is_callable, to_string_js_str};
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, Property, Value};
use crate::wtf8::Wtf8;

const MAX_LINE_BYTES: usize = 8192;
const ASSERT_FALLBACK: &str = "console.assert";
const DIR_FALLBACK: &str = "console.dir";
const TRACE_FALLBACK: &str = "console.trace";

/// Install `assert`, `dir`, and `trace` on the realm's console object.
pub fn install_console_assert(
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
        .get_property(console, Wtf8::from_str("assert"))
        .is_some()
    {
        return Ok(());
    }
    let specs = [
        ("assert", n_assert as crate::value::NativeFn),
        ("dir", n_dir),
        ("trace", n_trace),
    ];
    for (name, f) in specs {
        let native = new_native_function(heap, name, f, 0).map_err(|_| ApiError::OutOfMemory)?;
        heap.define_property_str(console, name, Property::data(Value::Object(native)))
            .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    }
    Ok(())
}

fn console_of(_heap: &Heap, this: Value) -> Result<Gc<crate::value::Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(NativeError::TypeError("console: Illegal invocation".into())),
    }
}

fn truncate_line(s: &mut String) {
    if s.len() <= MAX_LINE_BYTES {
        return;
    }
    let mut end = MAX_LINE_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
}

fn join_args(
    heap: &mut Heap,
    args: &[Value],
    skip: usize,
    fallback: &str,
) -> Result<String, NativeError> {
    let mut out = String::new();
    for (idx, arg) in args.iter().enumerate().skip(skip) {
        if idx != skip {
            out.push(' ');
        }
        let s = to_string_js_str(heap, *arg)?;
        out.push_str(&s.as_wtf8().to_utf8_lossy());
    }
    if skip >= args.len() {
        out.push_str(fallback);
    }
    truncate_line(&mut out);
    Ok(out)
}

fn emit(
    heap: &mut Heap,
    this: Value,
    console: Gc<crate::value::Object>,
    warn: bool,
    text: String,
) -> Result<Value, NativeError> {
    let root = heap.protect(this);
    let result = (|| {
        let name = if warn { "warn" } else { "log" };
        let method = heap
            .get_property(console, Wtf8::from_str(name))
            .map(|p| p.value)
            .filter(|v| is_callable(heap, *v))
            .ok_or_else(|| NativeError::TypeError(format!("console: {name} is not callable")))?;
        let line = heap.alloc_str(&text)?;
        call_function(heap, method, this, &[Value::Str(line)])?;
        Ok(Value::Undefined)
    })();
    heap.release_temp(root);
    result
}

fn n_assert(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    let root_this = heap.protect(this);
    let root_console = heap.protect(Value::Object(console));
    let result = (|| {
        if args.first().is_some_and(|v| v.is_truthy()) {
            return Ok(Value::Undefined);
        }
        let body = join_args(heap, args, 1, ASSERT_FALLBACK)?;
        emit(
            heap,
            this,
            console,
            true,
            format!("Assertion failed: {body}"),
        )
    })();
    heap.release_temp(root_console);
    heap.release_temp(root_this);
    result
}

fn n_dir(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    let root_this = heap.protect(this);
    let root_console = heap.protect(Value::Object(console));
    let result = (|| {
        if args.is_empty() {
            return Ok(Value::Undefined);
        }
        let body = join_args(heap, args, 0, DIR_FALLBACK)?;
        emit(heap, this, console, false, format!("DIR: {body}"))
    })();
    heap.release_temp(root_console);
    heap.release_temp(root_this);
    result
}

fn n_trace(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    let root_this = heap.protect(this);
    let root_console = heap.protect(Value::Object(console));
    let result = (|| {
        let body = join_args(heap, args, 0, TRACE_FALLBACK)?;
        emit(heap, this, console, false, format!("Trace: {body}"))
    })();
    heap.release_temp(root_console);
    heap.release_temp(root_this);
    result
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
            Value::Float(n) => n.to_string(),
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
    fn methods_have_browser_function_shape() {
        let mut vm = vm();
        for name in ["assert", "dir", "trace"] {
            assert_eq!(eval(&mut vm, &format!("typeof console.{name}")), "function");
            assert_eq!(eval(&mut vm, &format!("console.{name}.name")), name);
            assert_eq!(eval(&mut vm, &format!("console.{name}.length")), "0");
            let desc = eval(
                &mut vm,
                &format!(
                    "(()=>{{const d=Object.getOwnPropertyDescriptor(console,'{name}');return [d.writable,d.enumerable,d.configurable].join(',')}})()"
                ),
            );
            assert_eq!(desc, "true,true,true", "{name}");
        }
    }

    #[test]
    fn assert_only_emits_for_a_falsy_first_argument() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.warn; console.warn=function(s){out.push(String(s))}; \
             console.assert(true,'hidden'); console.assert(1,'also hidden'); \
             console.assert(false,'bad',7); console.warn=old; out.join('|')",
        );
        assert_eq!(text, "Assertion failed: bad 7");
    }

    #[test]
    fn assert_missing_arguments_use_the_browser_fallback_label() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.warn; console.warn=function(s){out.push(String(s))}; \
             console.assert(); console.assert(0); console.assert('', ''); \
             console.warn=old; out.join('|')",
        );
        assert_eq!(
            text,
            "Assertion failed: console.assert|Assertion failed: console.assert|Assertion failed: "
        );
    }

    #[test]
    fn dir_renders_arguments_as_text_and_skips_no_arguments() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.dir(); console.dir({a:1}); console.dir('x', 2); \
             console.log=old; out.join('|')",
        );
        assert_eq!(text, "DIR: [object Object]|DIR: x 2");
    }

    #[test]
    fn trace_labels_a_record_and_uses_a_fallback_without_arguments() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.trace('here'); console.trace(); console.log=old; out.join('|')",
        );
        assert_eq!(text, "Trace: here|Trace: console.trace");
    }

    #[test]
    fn primitive_receivers_are_rejected() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var r='no-error'; try { console.assert.call(1,false) } catch (e) { r='caught:'+typeof e } String(r)",
        );
        assert!(text.starts_with("caught:"), "{text}");
    }

    #[test]
    fn install_is_a_no_op_when_the_realm_has_no_console() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(crate::value::Object::new(
                crate::value::ObjectKind::Ordinary,
            ))
            .unwrap();
        assert!(install_console_assert(&mut heap, global).is_ok());
    }
}
