//! `console.table(tabularData, properties?)` support.
//!
//! The engine's `console` already has `log`, `warn`, `error`, and friends, but
//! no tabular printer. Bowser has no developer-tools front end, so the only
//! honest surface is a textual rendering routed through `console.log`. The
//! renderer mirrors the useful part of Chrome's table algorithm:
//!
//! * array-likes become one row per element, with an `(index)` column;
//! * plain objects become one row per own enumerable property;
//! * primitive rows are reported in a single `Value` column;
//! * an explicit string-array second argument selects and orders columns.
//!
//! Divergences from a real DevTools console are documented: the output is a
//! single log record rather than an interactive grid, no DOM node expansion
//! is attempted, and a detached `console.table` call uses its receiver's
//! `log` method (the normal `console.table(...)` call site is fully correct).
//!
//! # Wiring
//!
//! In `bindings.rs::install_web_apis_inner`, after `console` is installed:
//!
//! ```ignore
//! crate::bindings_console_table::install_console_table(heap, global)?;
//! ```
//!
//! No state is kept, so there is no teardown hook.

use crate::bindings::ApiError;
use crate::builtin_object_array::call_function;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Install `console.table` on the realm's console object.
pub fn install_console_table(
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
        .get_property(console, Wtf8::from_str("table"))
        .is_some()
    {
        return Ok(());
    }
    // Chrome's own `console.table` is a nonstandard V8 binding with length 0.
    let table = new_native_function(heap, "table", n_console_table, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    heap.define_property_str(console, "table", Property::data(Value::Object(table)))
        .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    Ok(())
}

fn n_console_table(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let data = args.first().copied().unwrap_or(Value::Undefined);
    let text = render_table(heap, data, args.get(1).copied())?;
    let logged = heap.alloc_str(&text)?;

    let console = match this {
        Value::Object(o) => o,
        _ => return Ok(Value::Undefined),
    };
    let log = heap
        .get_property(console, Wtf8::from_str("log"))
        .map(|p| p.value)
        .ok_or_else(|| NativeError::TypeError("console.table: no log method".into()))?;
    if !crate::builtin_object_array::is_callable(heap, log) {
        return Err(NativeError::TypeError(
            "console.table: log is not callable".into(),
        ));
    }
    call_function(heap, log, this, &[Value::Str(logged)])?;
    Ok(Value::Undefined)
}

fn render_table(
    heap: &mut Heap,
    data: Value,
    properties: Option<Value>,
) -> Result<String, NativeError> {
    let rows = collect_rows(heap, data)?;
    let columns = match properties {
        Some(v) if !v.is_undefined() && !v.is_null() => {
            // Chrome ignores a non-array `properties` argument instead of
            // throwing; DevTools receives it as a plain console call.
            match explicit_columns(heap, v) {
                Ok(c) => c,
                Err(_) => inferred_columns(heap, &rows),
            }
        }
        _ => inferred_columns(heap, &rows),
    };
    let mut out = String::from("console.table\n");
    out.push('|');
    for c in &columns {
        out.push(' ');
        out.push_str(c);
        out.push_str(" |");
    }
    out.push('\n');
    for row in &rows {
        out.push('|');
        for c in &columns {
            out.push(' ');
            out.push_str(row.get(c).unwrap_or(""));
            out.push_str(" |");
        }
        out.push('\n');
    }
    Ok(out)
}

#[derive(Clone)]
struct Row {
    cells: Vec<(String, String)>,
    ordinal: String,
}

impl Row {
    fn get(&self, name: &str) -> Option<&str> {
        if name == "(index)" {
            return Some(&self.ordinal);
        }
        self.cells
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Hidden engine slots (`\0bowser:...`) are an implementation detail and must
/// never be printed by a debug helper. `Heap::own_property_keys` intentionally
/// enumerates them, so filter them here (and in nested rows) before rendering.
fn visible_keys(keys: Vec<crate::value::Str>) -> Vec<crate::value::Str> {
    keys.into_iter()
        .filter(|k| k.as_wtf8().as_bytes().first() != Some(&0))
        .collect()
}

fn collect_rows(heap: &mut Heap, data: Value) -> Result<Vec<Row>, NativeError> {
    let Value::Object(obj) = data else {
        return Ok(vec![Row {
            cells: vec![("Value".into(), display_value(heap, data)?)],
            ordinal: "0".into(),
        }]);
    };

    match object_kind(obj) {
        ObjectKind::Array | ObjectKind::TypedArrayView { .. } => {
            let mut rows = Vec::new();
            for (i, value) in array_values(heap, obj, 1024)? {
                rows.push(value_row(heap, i.to_string(), value)?);
            }
            Ok(rows)
        }
        ObjectKind::Ordinary => {
            let keys = visible_keys(heap.own_property_keys(obj));
            if keys.is_empty() {
                return Ok(vec![value_row(heap, "0".into(), Value::Object(obj))?]);
            }
            let mut rows = Vec::new();
            for key in keys {
                let name = key.as_wtf8().to_utf8_lossy().into_owned();
                let value = heap
                    .get_property(obj, key.as_wtf8())
                    .map(|p| p.value)
                    .unwrap_or(Value::Undefined);
                rows.push(Row {
                    cells: vec![
                        ("key".into(), name.clone()),
                        ("value".into(), display_value(heap, value)?),
                    ],
                    ordinal: name,
                });
            }
            Ok(rows)
        }
        _ => Ok(vec![value_row(heap, "0".into(), Value::Object(obj))?]),
    }
}

fn value_row(heap: &mut Heap, ordinal: String, value: Value) -> Result<Row, NativeError> {
    let cells = if let Value::Object(obj) = value
        && matches!(object_kind(obj), ObjectKind::Ordinary)
    {
        let keys = visible_keys(heap.own_property_keys(obj));
        if keys.is_empty() {
            vec![("Value".into(), display_value(heap, value)?)]
        } else {
            let mut cells = Vec::new();
            for key in keys {
                let name = key.as_wtf8().to_utf8_lossy().into_owned();
                let cell = heap
                    .get_property(obj, key.as_wtf8())
                    .map(|p| p.value)
                    .unwrap_or(Value::Undefined);
                cells.push((name, display_value(heap, cell)?));
            }
            cells
        }
    } else {
        vec![("Value".into(), display_value(heap, value)?)]
    };
    Ok(Row { cells, ordinal })
}

/// Page-built arrays are not necessarily dense in the engine's Rust-side
/// representation, so read the JS-visible `length` and indexed properties.
fn array_values(
    heap: &mut Heap,
    array: Gc<crate::value::Object>,
    cap: u64,
) -> Result<Vec<(u64, Value)>, NativeError> {
    let length = heap
        .get_property(array, Wtf8::from_str("length"))
        .and_then(|p| match p.value {
            Value::Int(n) if n >= 0 => Some(n as u64),
            Value::Float(n) if n >= 0.0 && n.is_finite() => Some(n as u64),
            _ => None,
        })
        .unwrap_or_else(|| heap.dense_len(array));
    let mut out = Vec::new();
    for i in 0..length.min(cap) {
        let index_str = i.to_string();
        let key = Wtf8::from_str(&index_str);
        let value = heap
            .get_property(array, key)
            .map(|p| p.value)
            .or_else(|| heap.dense_get(array, i))
            .unwrap_or(Value::Undefined);
        out.push((i, value));
    }
    Ok(out)
}

fn display_value(heap: &mut Heap, value: Value) -> Result<String, NativeError> {
    match value {
        Value::Undefined => Ok("undefined".into()),
        Value::Null => Ok("null".into()),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Int(n) => Ok(n.to_string()),
        Value::Float(n) => Ok(js_num_to_string(n)),
        Value::Str(s) => Ok(s.as_wtf8().to_utf8_lossy().into_owned()),
        Value::Object(_) | Value::Symbol(_) | Value::BigInt(_) => {
            let s = crate::builtin_object_array::to_string_js_str(heap, value)?;
            Ok(s.as_wtf8().to_utf8_lossy().into_owned())
        }
    }
}

fn js_num_to_string(n: f64) -> String {
    if n.is_nan() {
        "NaN".into()
    } else if n == f64::INFINITY {
        "Infinity".into()
    } else if n == f64::NEG_INFINITY {
        "-Infinity".into()
    } else {
        n.to_string()
    }
}

fn explicit_columns(heap: &mut Heap, value: Value) -> Result<Vec<String>, NativeError> {
    let Value::Object(arr) = value else {
        return Err(NativeError::TypeError(
            "console.table: properties must be an array".into(),
        ));
    };
    if !matches!(object_kind(arr), ObjectKind::Array) {
        return Err(NativeError::TypeError(
            "console.table: properties must be an array".into(),
        ));
    }
    let mut columns = Vec::new();
    for (_, v) in array_values(heap, arr, 256)? {
        let s = crate::builtin_object_array::to_string_js_str(heap, v)?;
        columns.push(s.as_wtf8().to_utf8_lossy().into_owned());
    }
    Ok(columns)
}

fn inferred_columns(heap: &Heap, rows: &[Row]) -> Vec<String> {
    let _ = heap;
    if rows.is_empty() {
        return Vec::new();
    }
    if rows[0].cells.len() == 1 && rows[0].cells[0].0 == "Value" {
        return vec!["(index)".into(), "Value".into()];
    }
    let mut columns = vec!["(index)".into()];
    for row in rows {
        for (key, _) in &row.cells {
            if !columns.iter().any(|c| c == key) {
                columns.push(key.clone());
            }
        }
    }
    columns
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
    fn table_is_installed_with_browser_function_shape() {
        let mut vm = vm();
        assert_eq!(eval(&mut vm, "typeof console.table"), "function");
        assert_eq!(eval(&mut vm, "console.table.name"), "table");
        assert_eq!(eval(&mut vm, "console.table.length"), "0");
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{const d=Object.getOwnPropertyDescriptor(console,'table');return [d.writable,d.enumerable,d.configurable].join(',')})()"
            ),
            "true,true,true"
        );
    }

    #[test]
    fn object_rows_are_rendered_as_a_log_record() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=''; var old=console.log; console.log=function(s){out+=s}; \
             console.table([{a:1,b:'x'},{a:2,b:'y'}]); console.log=old; out",
        );
        assert!(text.contains("console.table"), "{text}");
        assert!(text.contains("(index)"), "{text}");
        assert!(text.contains("a"), "{text}");
        assert!(text.contains("x"), "{text}");
        assert!(text.contains("y"), "{text}");
    }

    #[test]
    fn explicit_properties_select_columns() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=''; var old=console.log; console.log=function(s){out+=s}; \
             console.table([{a:1,b:2}],['b']); console.log=old; out",
        );
        assert!(text.contains('b'), "{text}");
        assert!(!text.contains("| a |"), "{text}");
    }

    #[test]
    fn primitive_and_object_data_do_not_panic() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=''; var old=console.log; console.log=function(s){out+=s}; \
             console.table(5); console.table({x:1}); console.log=old; out",
        );
        assert!(text.contains("console.table"), "{text}");
    }

    #[test]
    fn hidden_engine_slots_are_not_printed() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=''; var old=console.log; console.log=function(s){out+=s}; \
             console.table(document.body); console.log=old; out",
        );
        assert!(!text.contains("bowser:"), "{text}");
        assert!(!text.contains('\0'), "{text}");
    }

    #[test]
    fn bad_properties_argument_is_ignored() {
        let mut vm = vm();
        let caught = eval(
            &mut vm,
            "(()=>{try{console.table([],5);return 'no'}catch(e){return e instanceof TypeError}})()",
        );
        assert_eq!(caught, "no");
    }
}
