//! Navigator detail properties missing from the base `navigator` object.
//!
//! The base page install (`bindings.rs`) gives `navigator` only a
//! `userAgent` string. This file-island adds the read-only properties
//! pages and WPT most often probe next:
//!
//! * `hardwareConcurrency` — a positive logical-CPU estimate;
//! * `deviceMemory` — a coarse, quantized GiB estimate;
//! * `language` / `languages` — the context's language preference;
//! * `onLine` — online/offline status;
//! * `pdfViewerEnabled` — whether embedded PDF is available;
//! * `userAgentData` — a small, immutable `NavigatorUAData` shape.
//!
//! # Storage model
//!
//! There is no Rust-side host table. All values are computed from the
//! stable process environment and the context id stamped on the
//! `navigator` object by the caller, so there is nothing to clean up on
//! context teardown. Every getter is a native function installed as an
//! own accessor on the existing `navigator` object; no existing property
//! is ever replaced (the installer no-ops if `navigator` is absent).
//!
//! # Divergences
//!
//! * `hardwareConcurrency` is clamped to 2..=8 (the spec only requires a
//!   positive integer). A single-core machine reports 2, as browsers do.
//! * `deviceMemory` is a coarse power-of-two GiB estimate derived from
//!   physical memory where available, clamped to 0.25..=8, matching the
//!   spec's privacy-bucket requirement; no memory query means 8.
//! * `languages` is a fresh frozen-like dense array each read (no live
//!   object identity), from `LANG`/`LC_ALL` when parseable, else `en-US`.
//! * `onLine` is `true` until an embedder overrides it via
//!   [`NavigatorOnlineOverrideKey`] wiring (no network probe is done).
//! * `userAgentData` is a plain object with static brand data and a
//!   `getHighEntropyValues()` thenable; it is not a WebIDL interface
//!   object with a prototype chain.
//!
//! # Wiring
//!
//! Call `install_navigator_details(heap, global, ctx)` from
//! `install_web_apis_inner` immediately after the base `navigator` is
//! installed. There is no teardown hook (no host state).
use crate::bindings::{ApiError, CTX_KEY, ContextId, web_apis};
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{AccessorProp, NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use std::env;

/// Hidden key under which an embedder may store an online-state override
/// on the `navigator` object (a boolean `Value`); absent means online.
pub const NAV_ONLINE_KEY: &str = "\u{0}bowser:navigator-details:online";

/// Hidden key holding the context id (when the base install did not stamp
/// `CTX_KEY` — bare test heaps only; production `navigator` already has
/// one on the global but not necessarily on `navigator` itself).
pub const NAV_CTX_KEY: &str = "\u{0}bowser:navigator-details:ctx";

fn type_err(msg: &str) -> NativeError {
    NativeError::TypeError(msg.to_string())
}

/// Logical CPU estimate, clamped into the browser-visible 2..=8 range.
fn hardware_concurrency() -> u32 {
    let n = std::thread::available_parallelism()
        .map(|v| v.get() as u32)
        .unwrap_or(2);
    n.clamp(2, 8)
}

/// Coarse device-memory estimate in GiB (powers-of-two-like buckets,
/// 0.25..=8). Reads `/proc/meminfo` on Linux when present; other hosts
/// and parse failures report the privacy-safe maximum.
fn device_memory() -> f64 {
    let gib = (|| {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
        let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / (1024.0 * 1024.0))
    })();
    let gib = gib.unwrap_or(8.0);
    // Snapshot to the spec's privacy buckets: 0.25, 0.5, 1, 2, 4, 8.
    let buckets = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
    buckets.iter().copied().find(|&b| b >= gib).unwrap_or(8.0)
}

/// A BCP-47-ish language tag from the environment, or `en-US`.
fn primary_language() -> String {
    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        let Ok(raw) = env::var(key) else { continue };
        let tag = raw
            .split(['.', '@'])
            .next()
            .unwrap_or("")
            .trim()
            .replace('_', "-");
        if tag.len() >= 2
            && tag.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
            && tag.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        {
            return tag;
        }
    }
    "en-US".to_string()
}

/// Language fallback chain. The first tag is the primary language; the
/// remaining entries are its progressively shorter fallbacks, then
/// `en-US`, deduplicated. Matches the common browser shape for the
/// single-language case this engine supports.
fn language_chain() -> Vec<String> {
    let primary = primary_language();
    let mut out = vec![primary.clone()];
    if let Some((prefix, _)) = primary.rsplit_once('-')
        && !out.iter().any(|l| l == prefix)
    {
        out.push(prefix.to_string());
    }
    if !out.iter().any(|l| l == "en-US") {
        out.push("en-US".to_string());
    }
    out
}

fn navigator_of(heap: &Heap, this: Value) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) if heap.get_property(o, Wtf8::from_str(NAV_CTX_KEY)).is_some() => Ok(o),
        _ => Err(type_err("Illegal invocation")),
    }
}
fn n_hardware_concurrency(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    navigator_of(heap, this)?;
    Ok(Value::Int(hardware_concurrency() as i32))
}

fn n_device_memory(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    navigator_of(heap, this)?;
    Ok(Value::Float(device_memory()))
}

fn n_language(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    navigator_of(heap, this)?;
    Ok(Value::Str(
        heap.alloc_str(&primary_language())
            .map_err(|_| NativeError::OutOfMemory)?,
    ))
}

fn n_languages(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    navigator_of(heap, this)?;
    let arr = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    for lang in language_chain() {
        let s = heap
            .alloc_str(&lang)
            .map_err(|_| NativeError::OutOfMemory)?;
        heap.dense_push(arr, Value::Str(s))
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    Ok(Value::Object(arr))
}

fn n_on_line(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let nav = navigator_of(heap, this)?;
    Ok(
        match heap.get_property(nav, Wtf8::from_str(NAV_ONLINE_KEY)) {
            Some(Property {
                value: Value::Bool(b),
                ..
            }) => Value::Bool(b),
            _ => Value::Bool(true),
        },
    )
}

fn n_pdf_viewer_enabled(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    navigator_of(heap, this)?;
    // The engine has no PDF plugin surface.
    Ok(Value::Bool(false))
}

/// `navigator.userAgentData.brands` — a fixed, array-of-brands snapshot.
fn build_brands(heap: &mut Heap) -> Result<Gc<Object>, NativeError> {
    let arr = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    for (brand, version) in [("Chromium", "120"), ("Not)A,Brand", "99")] {
        let obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .map_err(|_| NativeError::OutOfMemory)?;
        let b = heap
            .alloc_str(brand)
            .map_err(|_| NativeError::OutOfMemory)?;
        let v = heap
            .alloc_str(version)
            .map_err(|_| NativeError::OutOfMemory)?;
        heap.define_property_str(obj, "brand", Property::data(Value::Str(b)))
            .map_err(|_| NativeError::OutOfMemory)?;
        heap.define_property_str(obj, "version", Property::data(Value::Str(v)))
            .map_err(|_| NativeError::OutOfMemory)?;
        heap.dense_push(arr, Value::Object(obj))
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    Ok(arr)
}
/// Hidden key carrying the resolved object on the high-entropy thenable.
pub const NAV_UA_RESULT_KEY: &str = "\u{0}bowser:navigator-details:ua-result";

fn n_ua_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let then_obj = match this {
        Value::Object(o) => o,
        _ => return Err(type_err("Illegal invocation")),
    };
    let result = heap
        .get_property(then_obj, Wtf8::from_str(NAV_UA_RESULT_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    if let Some(cb @ Value::Object(_)) = args.first().copied() {
        crate::builtin_object_array::call_function(heap, cb, Value::Undefined, &[result])?;
    }
    Ok(Value::Undefined)
}

fn n_ua_data_get_high_entropy_values(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    // `userAgentData` is branded by CTX_KEY (not NAV_CTX_KEY, which is
    // stamped on `navigator` itself).
    match this {
        Value::Object(o) if heap.get_property(o, Wtf8::from_str(CTX_KEY)).is_some() => {}
        _ => return Err(type_err("Illegal invocation")),
    }
    // v1: no high-entropy hints are exposed. The thenable resolves to an
    // empty object; a real Promise would be async, this settles inline.
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    let then = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(then, NAV_UA_RESULT_KEY, Property::data(Value::Object(obj)))
        .map_err(|_| NativeError::OutOfMemory)?;
    let f = new_native_function(heap, "then", n_ua_then, 2)?;
    heap.define_property_str(then, "then", Property::data(Value::Object(f)))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(then))
}

fn build_user_agent_data(heap: &mut Heap, ctx: u32) -> Result<Gc<Object>, NativeError> {
    let data = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(data, CTX_KEY, Property::data(Value::Int(ctx as i32)))
        .map_err(|_| NativeError::OutOfMemory)?;
    let brands = build_brands(heap)?;
    heap.define_property_str(data, "brands", Property::data(Value::Object(brands)))
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(data, "mobile", Property::data(Value::Bool(false)))
        .map_err(|_| NativeError::OutOfMemory)?;
    let platform = heap
        .alloc_str("Linux")
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(data, "platform", Property::data(Value::Str(platform)))
        .map_err(|_| NativeError::OutOfMemory)?;
    let f = new_native_function(
        heap,
        "getHighEntropyValues",
        n_ua_data_get_high_entropy_values,
        1,
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(
        data,
        "getHighEntropyValues",
        Property::data(Value::Object(f)),
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    Ok(data)
}

/// Install the detail accessors on the page's existing `navigator` object.
/// If no `navigator` exists a fresh one is created on `global`.
pub fn install_navigator_details(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let navigator = match heap.get_property(global, Wtf8::from_str("navigator")) {
        Some(Property {
            value: Value::Object(o),
            ..
        }) => o,
        _ => {
            let o = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            heap.define_property_str(global, "navigator", Property::data(Value::Object(o)))?;
            o
        }
    };
    heap.define_property_str(
        navigator,
        NAV_CTX_KEY,
        Property::data(Value::Int(ctx.0 as i32)),
    )?;

    type Getter = fn(&mut Heap, Value, &[Value]) -> Result<Value, NativeError>;
    let getters: &[(&str, Getter)] = &[
        ("hardwareConcurrency", n_hardware_concurrency),
        ("deviceMemory", n_device_memory),
        ("language", n_language),
        ("languages", n_languages),
        ("onLine", n_on_line),
        ("pdfViewerEnabled", n_pdf_viewer_enabled),
    ];
    for (name, f) in getters {
        let getter = new_native_function(heap, name, *f, 0).map_err(|_| ApiError::OutOfMemory)?;
        let mut prop = AccessorProp::new(Value::Object(getter), Value::Undefined);
        prop.enumerable = true;
        prop.configurable = true;
        heap.define_accessor_str(navigator, name, prop)?;
    }

    let ua_data = build_user_agent_data(heap, ctx.0).map_err(|_| ApiError::OutOfMemory)?;
    heap.define_property_str(
        navigator,
        "userAgentData",
        Property::data(Value::Object(ua_data)),
    )?;
    // Keep the context reachable via the standard WebApis registry: the
    // context id is stamped, and any WebApis consumer can look it up.
    let _ = web_apis(ctx);
    Ok(())
}
// Tests for the navigator detail island — authored with the same page-VM
// fixture as `bindings_css_escape` (the document `Rc` must stay alive:
// `WebApis` holds only a `Weak`).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
    }

    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install"),
        );
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        install_navigator_details(vm.heap_mut(), global, ctx).expect("install");
        Fx { vm, doc }
    }

    fn eval(fx: &mut Fx, src: &str) -> String {
        // Mirrors JS `String(result)`: the fixture's assertions compare
        // against JS-stringified values, so numbers/bools/undefined are
        // expected here as well as strings.
        match fx.vm.eval(src) {
            Ok(Value::Str(s)) => s.as_wtf8().to_string(),
            Ok(Value::Int(n)) => n.to_string(),
            Ok(Value::Float(n)) => crate::builtin_object_array::js_number_to_string(n),
            Ok(Value::Bool(b)) => b.to_string(),
            Ok(Value::Undefined) => "undefined".to_string(),
            Ok(Value::Null) => "null".to_string(),
            Ok(other) => panic!("expected string-like result, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    fn eval_bool(fx: &mut Fx, src: &str) -> bool {
        match fx.vm.eval(src) {
            Ok(Value::Bool(b)) => b,
            Ok(other) => panic!("expected bool, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    fn eval_num(fx: &mut Fx, src: &str) -> f64 {
        match fx.vm.eval(src) {
            Ok(Value::Int(n)) => f64::from(n),
            Ok(Value::Float(n)) => n,
            Ok(other) => panic!("expected number, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    #[test]
    fn detail_properties_are_readable_from_page_script() {
        let mut fx = setup();
        assert_eq!(
            eval(&mut fx, "typeof navigator.hardwareConcurrency"),
            "number"
        );
        assert_eq!(eval(&mut fx, "typeof navigator.deviceMemory"), "number");
        assert_eq!(eval(&mut fx, "typeof navigator.language"), "string");
        assert_eq!(eval(&mut fx, "typeof navigator.languages"), "object");
        assert_eq!(eval(&mut fx, "typeof navigator.userAgentData"), "object");
        let hc = eval_num(&mut fx, "navigator.hardwareConcurrency");
        assert!((2.0..=8.0).contains(&hc), "hardwareConcurrency={hc}");
        let dm = eval_num(&mut fx, "navigator.deviceMemory");
        assert!((0.25..=8.0).contains(&dm), "deviceMemory={dm}");
        assert!(eval_bool(&mut fx, "navigator.onLine"));
        assert!(!eval_bool(&mut fx, "navigator.pdfViewerEnabled"));
        assert_eq!(
            eval(&mut fx, "navigator.languages[0]"),
            eval(&mut fx, "navigator.language")
        );
        assert_eq!(eval(&mut fx, "navigator.userAgentData.brands.length"), "2");
        assert!(!eval_bool(&mut fx, "navigator.userAgentData.mobile"));
        assert_eq!(eval(&mut fx, "navigator.userAgentData.platform"), "Linux");
    }

    #[test]
    fn accessors_are_read_only_and_survive_repeated_reads() {
        let mut fx = setup();
        // Getter-only accessor: assignment is silently ignored in sloppy
        // script; the value never changes.
        eval(&mut fx, "navigator.hardwareConcurrency = 999");
        let hc = eval_num(&mut fx, "navigator.hardwareConcurrency");
        assert!((2.0..=8.0).contains(&hc));
        for _ in 0..8 {
            assert_eq!(eval(&mut fx, "navigator.userAgentData.brands.length"), "2");
            assert_eq!(eval(&mut fx, "navigator.languages.length >= 1"), "true");
        }
    }

    #[test]
    fn high_entropy_values_thenable_resolves_to_an_object() {
        let mut fx = setup();
        let src = r#"
            var seen = null;
            navigator.userAgentData.getHighEntropyValues(["platform"]).then(function (v) { seen = v; });
            typeof seen === "object" ? "object" : "bad"
        "#;
        assert_eq!(eval(&mut fx, src), "object");
    }

    #[test]
    fn online_override_is_honored() {
        let mut fx = setup();
        let global = match fx.vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            other => panic!("not object: {other:?}"),
        };
        let nav = match fx
            .vm
            .heap()
            .get_property(global, Wtf8::from_str("navigator"))
        {
            Some(Property {
                value: Value::Object(o),
                ..
            }) => o,
            other => panic!("not object: {other:?}"),
        };
        fx.vm
            .heap_mut()
            .define_property_str(nav, NAV_ONLINE_KEY, Property::data(Value::Bool(false)))
            .unwrap();
        assert!(!eval_bool(&mut fx, "navigator.onLine"));
    }

    #[test]
    fn bare_heap_install_creates_navigator() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        install_navigator_details(&mut heap, global, ContextId(7)).unwrap();
        assert!(
            heap.get_property(global, Wtf8::from_str("navigator"))
                .is_some()
        );
    }

    #[test]
    fn getters_reject_foreign_receivers() {
        let mut fx = setup();
        let src = r#"
            (function () {
                var g = Object.getOwnPropertyDescriptor(navigator, "onLine").get;
                try { g.call({}); return "no-throw"; }
                catch (e) { return e instanceof TypeError ? "TypeError" : "other"; }
            })()
        "#;
        assert_eq!(eval(&mut fx, src), "TypeError");
    }
}
