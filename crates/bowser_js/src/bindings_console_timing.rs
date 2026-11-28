//! `console.count`, `console.countReset`, `console.time`, `console.timeLog`,
//! and `console.timeEnd`.
//!
//! Chrome exposes these as ordinary console methods with `length === 0` and
//! writable/enumerable/configurable own properties. Each label keeps a counter
//! or a monotonic start timestamp in a hidden dense-pair array on the realm's
//! console object; no `Gc` handle lives in a Rust-side table. The pair arrays
//! are bounded to 256 labels so a hostile page cannot grow them without limit.
//!
//! Bowser has no DevTools front end, so the records are emitted as text through
//! the current `console.log`/`console.warn` methods, in the same style as
//! `console.table` and `console.group`. The wording matches Chrome's visible
//! strings (`label: n`, `label: n.nnn ms`, `Timer 'x' does not exist`). Chrome
//! tags count/time records with dedicated protocol event types; here they are
//! ordinary log records, which is observable to a page that overrides
//! `console.log`.
//!
//! # Wiring
//!
//! In `bindings.rs::install_web_apis_inner`, after `console.group`:
//!
//! ```ignore
//! crate::bindings_console_timing::install_console_timing(heap, global)?;
//! ```
//!
//! No teardown hook is needed: state is stored on the console object itself.

use crate::bindings::ApiError;
use crate::builtin_object_array::{call_function, is_callable, to_string_js_str};
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, Property, Value};
use crate::wtf8::Wtf8;
use std::time::Instant;

const COUNTS_KEY: &str = "\u{0}bowser:console-timing:counts";
const TIMERS_KEY: &str = "\u{0}bowser:console-timing:timers";
const MAX_LABELS: u64 = 256;
const DEFAULT_LABEL: &str = "default";

thread_local! {
    static ORIGIN: Instant = Instant::now();
}

fn console_of(heap: &Heap, this: Value) -> Result<Gc<crate::value::Object>, NativeError> {
    let _ = heap;
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(NativeError::TypeError(
            "console timing: Illegal invocation".into(),
        )),
    }
}

/// Install the five timing methods on the realm's console object.
pub fn install_console_timing(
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
        .get_property(console, Wtf8::from_str("count"))
        .is_some()
    {
        return Ok(());
    }
    let specs = [
        ("count", n_count as crate::value::NativeFn),
        ("countReset", n_count_reset),
        ("time", n_time),
        ("timeLog", n_time_log),
        ("timeEnd", n_time_end),
    ];
    for (name, f) in specs {
        let native = new_native_function(heap, name, f, 0).map_err(|_| ApiError::OutOfMemory)?;
        heap.define_property_str(console, name, Property::data(Value::Object(native)))
            .map_err(|_: AllocError| ApiError::OutOfMemory)?;
    }
    Ok(())
}

fn hidden_table(
    heap: &Heap,
    console: Gc<crate::value::Object>,
    key: &str,
) -> Option<Gc<crate::value::Object>> {
    match heap.get_property(console, Wtf8::from_str(key)) {
        Some(Property {
            value: Value::Object(o),
            ..
        }) => Some(o),
        _ => None,
    }
}

fn ensure_table(
    heap: &mut Heap,
    console: Gc<crate::value::Object>,
    key: &str,
) -> Result<Gc<crate::value::Object>, NativeError> {
    if let Some(table) = hidden_table(heap, console, key) {
        return Ok(table);
    }
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let table = heap.new_dense_array()?;
        crate::bindings::with_temp_root(heap, Value::Object(table), |heap| {
            heap.define_property_str(
                console,
                key,
                Property {
                    value: Value::Object(table),
                    writable: true,
                    enumerable: false,
                    configurable: true,
                },
            )?;
            Ok(table)
        })
    })
}

fn label_of(heap: &mut Heap, args: &[Value]) -> Result<String, NativeError> {
    if args.is_empty() {
        return Ok(DEFAULT_LABEL.to_string());
    }
    Ok(to_string_js_str(heap, args[0])?
        .as_wtf8()
        .to_utf8_lossy()
        .into_owned())
}

fn entry_label(heap: &Heap, pair: Value) -> Option<String> {
    match pair {
        Value::Object(o) => match heap.get_property(o, Wtf8::from_str("0")) {
            Some(Property {
                value: Value::Str(s),
                ..
            }) => Some(s.as_wtf8().to_utf8_lossy().into_owned()),
            _ => None,
        },
        _ => None,
    }
}

fn find_entry(heap: &Heap, table: Gc<crate::value::Object>, label: &str) -> Option<u64> {
    let len = heap.dense_len(table);
    if len > MAX_LABELS {
        return None;
    }
    for i in 0..len {
        if let Some(pair) = heap.dense_get(table, i)
            && entry_label(heap, pair).as_deref() == Some(label)
        {
            return Some(i);
        }
    }
    None
}

fn set_entry(
    heap: &mut Heap,
    console: Gc<crate::value::Object>,
    key: &str,
    label: &str,
    value: Value,
    is_count: bool,
) -> Result<(), NativeError> {
    let table = ensure_table(heap, console, key)?;
    let root_table = heap.protect(Value::Object(table));
    let result = crate::bindings::with_temp_root(heap, Value::Object(table), |heap| {
        if let Some(idx) = find_entry(heap, table, label)
            && let Some(Value::Object(pair)) = heap.dense_get(table, idx)
        {
            let next = if is_count {
                match heap.get_property(pair, Wtf8::from_str("1")) {
                    Some(Property {
                        value: Value::Int(n),
                        ..
                    }) if (0..i32::MAX).contains(&n) => Value::Int(n + 1),
                    _ => Value::Int(1),
                }
            } else {
                value
            };
            heap.define_property_str(pair, "1", Property::data(next))?;
            return Ok(());
        }
        if heap.dense_len(table) >= MAX_LABELS {
            return Err(NativeError::TypeError(
                "console timing: too many labels".into(),
            ));
        }
        let pair = heap.new_dense_array()?;
        crate::bindings::with_temp_root(heap, Value::Object(pair), |heap| {
            let text = heap.alloc_str(label)?;
            let text_value = Value::Str(text);
            let text_root = heap.protect(text_value);
            heap.dense_push(pair, text_value)?;
            heap.release_temp(text_root);
            heap.dense_push(pair, value)?;
            heap.dense_push(table, Value::Object(pair))
        })
    });
    heap.release_temp(root_table);
    result
}

fn take_entry(
    heap: &mut Heap,
    console: Gc<crate::value::Object>,
    key: &str,
    label: &str,
) -> Result<Option<Value>, NativeError> {
    let Some(table) = hidden_table(heap, console, key) else {
        return Ok(None);
    };
    let Some(idx) = find_entry(heap, table, label) else {
        return Ok(None);
    };
    let found = heap.dense_get(table, idx).and_then(|pair| match pair {
        Value::Object(o) => heap.get_property(o, Wtf8::from_str("1")).map(|p| p.value),
        _ => None,
    });
    let root_table = heap.protect(Value::Object(table));
    let result: Result<(), NativeError> =
        crate::bindings::with_temp_root(heap, Value::Object(table), |heap| {
            let fresh = heap.new_dense_array()?;
            crate::bindings::with_temp_root(heap, Value::Object(fresh), |heap| {
                let len = heap.dense_len(table).min(MAX_LABELS);
                for i in 0..len {
                    if i != idx
                        && let Some(pair) = heap.dense_get(table, i)
                    {
                        heap.dense_push(fresh, pair)?;
                    }
                }
                heap.define_property_str(
                    console,
                    key,
                    Property {
                        value: Value::Object(fresh),
                        writable: true,
                        enumerable: false,
                        configurable: true,
                    },
                )?;
                Ok(())
            })
        });
    heap.release_temp(root_table);
    result?;
    Ok(found)
}

fn read_slot(
    heap: &Heap,
    console: Gc<crate::value::Object>,
    key: &str,
    label: &str,
) -> Option<Value> {
    let table = hidden_table(heap, console, key)?;
    let idx = find_entry(heap, table, label)?;
    let pair = heap.dense_get(table, idx)?;
    match pair {
        Value::Object(o) => heap.get_property(o, Wtf8::from_str("1")).map(|p| p.value),
        _ => None,
    }
}

fn elapsed_ms(start: Value) -> Option<f64> {
    match start {
        Value::Float(ms) if ms.is_finite() && ms >= 0.0 => Some(ms),
        Value::Int(ms) if ms >= 0 => Some(ms as f64),
        _ => None,
    }
}

fn now_ms() -> f64 {
    ORIGIN.with(|origin| origin.elapsed().as_secs_f64() * 1000.0)
}

fn emit(
    heap: &mut Heap,
    console: Gc<crate::value::Object>,
    this: Value,
    warn: bool,
    text: String,
) -> Result<(), NativeError> {
    let name = if warn { "warn" } else { "log" };
    let method = heap
        .get_property(console, Wtf8::from_str(name))
        .map(|p| p.value)
        .or_else(|| {
            heap.get_property(console, Wtf8::from_str("log"))
                .map(|p| p.value)
        })
        .ok_or_else(|| NativeError::TypeError("console timing: no log method".into()))?;
    if !is_callable(heap, method) {
        return Err(NativeError::TypeError(
            "console timing: log is not callable".into(),
        ));
    }
    let text_value = Value::Str(heap.alloc_str(&text)?);
    let root = heap.protect(text_value);
    let result = call_function(heap, method, this, &[text_value]);
    heap.release_temp(root);
    result.map(|_| ())
}

fn n_count(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let label = label_of(heap, args)?;
        set_entry(heap, console, COUNTS_KEY, &label, Value::Int(1), true)?;
        let count = match read_slot(heap, console, COUNTS_KEY, &label) {
            Some(Value::Int(n)) => n,
            _ => 1,
        };
        emit(heap, console, this, false, format!("{label}: {count}"))?;
        Ok(Value::Undefined)
    })
}

fn n_count_reset(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let label = label_of(heap, args)?;
        match hidden_table(heap, console, COUNTS_KEY).and_then(|t| find_entry(heap, t, &label)) {
            Some(_) => {
                take_entry(heap, console, COUNTS_KEY, &label)?;
            }
            None => emit(
                heap,
                console,
                this,
                true,
                format!("Count for '{label}' does not exist"),
            )?,
        }
        Ok(Value::Undefined)
    })
}

fn n_time(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let label = label_of(heap, args)?;
        if hidden_table(heap, console, TIMERS_KEY)
            .and_then(|t| find_entry(heap, t, &label))
            .is_some()
        {
            emit(
                heap,
                console,
                this,
                true,
                format!("Timer '{label}' already exists"),
            )?;
            return Ok(Value::Undefined);
        }
        set_entry(
            heap,
            console,
            TIMERS_KEY,
            &label,
            Value::Float(now_ms()),
            false,
        )?;
        Ok(Value::Undefined)
    })
}

fn n_time_log(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let label = label_of(heap, args)?;
        match read_slot(heap, console, TIMERS_KEY, &label)
            .and_then(elapsed_ms)
            .map(|start| (now_ms() - start).max(0.0))
        {
            Some(ms) => {
                let extra = args.get(1..).unwrap_or_default();
                let mut text = format!("{label}: {ms:.3} ms");
                for arg in extra {
                    text.push(' ');
                    text.push_str(&to_string_js_str(heap, *arg)?.as_wtf8().to_utf8_lossy());
                }
                emit(heap, console, this, false, text)?;
            }
            None => emit(
                heap,
                console,
                this,
                true,
                format!("Timer '{label}' does not exist"),
            )?,
        }
        Ok(Value::Undefined)
    })
}

fn n_time_end(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let console = console_of(heap, this)?;
    crate::bindings::with_temp_root(heap, Value::Object(console), |heap| {
        let label = label_of(heap, args)?;
        match take_entry(heap, console, TIMERS_KEY, &label)?
            .and_then(elapsed_ms)
            .map(|start| (now_ms() - start).max(0.0))
        {
            Some(ms) => emit(heap, console, this, false, format!("{label}: {ms:.3} ms"))?,
            None => emit(
                heap,
                console,
                this,
                true,
                format!("Timer '{label}' does not exist"),
            )?,
        }
        Ok(Value::Undefined)
    })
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
            Value::Float(n) => n.to_string(),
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
    fn timing_methods_have_browser_function_shape() {
        let mut vm = vm();
        for name in ["count", "countReset", "time", "timeLog", "timeEnd"] {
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
    fn count_uses_default_and_named_labels() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; console.log=function(s){out.push(String(s))}; \
             console.count(); console.count(); console.count('x'); console.count('x'); \
             console.count(7); console.log=old; out.join('|')",
        );
        assert_eq!(text, "default: 1|default: 2|x: 1|x: 2|7: 1");
    }

    #[test]
    fn count_reset_restarts_and_warns_for_unknown_labels() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var oldLog=console.log, oldWarn=console.warn; \
             console.log=function(s){out.push('L:'+String(s))}; \
             console.warn=function(s){out.push('W:'+String(s))}; \
             console.count('x'); console.countReset('x'); console.count('x'); \
             console.countReset('nope'); \
             console.log=oldLog; console.warn=oldWarn; out.join('|')",
        );
        assert_eq!(text, "L:x: 1|L:x: 1|W:Count for 'nope' does not exist");
    }

    #[test]
    fn duplicate_time_warns_and_keeps_the_original_start() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var oldLog=console.log, oldWarn=console.warn; \
             console.log=function(s){out.push('L:'+String(s))}; \
             console.warn=function(s){out.push('W:'+String(s))}; \
             console.time('x'); var spin=0; while(spin<200000){spin++}; console.time('x'); \
             console.timeEnd('x'); \
             console.log=oldLog; console.warn=oldWarn; out.join('|')",
        );
        assert!(
            text.starts_with("W:Timer 'x' already exists|L:x: "),
            "{text}"
        );
    }

    #[test]
    fn timer_logs_elapsed_and_end_removes_the_timer() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.log; var warn=console.warn; \
             console.log=function(s){out.push(String(s))}; console.warn=function(s){out.push(String(s))}; \
             console.time('t'); console.timeLog('t', 'extra'); console.timeEnd('t'); \
             console.timeEnd('t'); console.log=old; console.warn=warn; out.join('|')",
        );
        let parts: Vec<&str> = text.split('|').collect();
        assert_eq!(parts.len(), 3, "{text}");
        assert!(parts[0].starts_with("t: "), "{}", parts[0]);
        assert!(parts[0].ends_with(" ms extra"), "{}", parts[0]);
        assert!(
            parts[1].starts_with("t: ") && parts[1].ends_with(" ms"),
            "{}",
            parts[1]
        );
        assert_eq!(parts[2], "Timer 't' does not exist");
    }

    #[test]
    fn missing_timers_warn_with_chrome_wording() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var out=[]; var old=console.warn; console.warn=function(s){out.push(String(s))}; \
             console.timeLog('nope'); console.timeEnd('nope'); console.time('d'); console.timeEnd(); \
             console.warn=old; out.join('|')",
        );
        assert_eq!(
            text,
            "Timer 'nope' does not exist|Timer 'nope' does not exist|Timer 'default' does not exist"
        );
    }

    #[test]
    fn primitive_receivers_are_rejected() {
        let mut vm = vm();
        let text = eval(
            &mut vm,
            "var r='no-error'; try { console.count.call(1) } catch (e) { r='caught:'+typeof e } String(r)",
        );
        assert!(text.starts_with("caught:"), "{text}");
        assert_ne!(text, "no-error");
    }

    #[test]
    fn hidden_tables_are_not_enumerable() {
        let mut vm = vm();
        let keys = eval(
            &mut vm,
            "console.count('x'); console.time('t'); Object.keys(console).filter(k=>k.indexOf('timing')>=0).join(',')",
        );
        assert!(!keys.contains('\0'), "{keys}");
    }
}
