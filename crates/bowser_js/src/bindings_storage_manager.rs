//! `navigator.storage` — the small StorageManager surface exposed on page
//! realms.
//!
//! Chrome's `navigator.storage` is a stable `StorageManager` object with
//! four methods: `estimate()`, `persisted()`, `persist()` and
//! `getDirectory()`. This island installs the whole surface:
//!
//! * an enumerable, getter-only `Navigator.prototype.storage`-shaped
//!   accessor on the existing `navigator` object (the same shape Chrome
//!   uses in practice);
//! * a global `StorageManager` interface object whose constructor throws
//!   `TypeError: Illegal constructor`;
//! * a prototype carrying the four methods and `@@toStringTag`.
//!
//! `estimate()` resolves to `{ quota: 10 GiB, usage: 0, usageDetails: {} }`,
//! `persisted()` and `persist()` resolve to `false`, and `getDirectory()`
//! rejects with a `NotSupportedError` string. There is no origin-scoped
//! quota accounting in Bowser yet, so reporting Chrome's canonical 10 GiB
//! quota and zero usage is the honest v1 answer.
//!
//! # Storage model
//!
//! The instance lives in a hidden slot on `navigator`; the prototype is
//! reachable from that instance (and from the global constructor), so no
//! `Gc` handle lives in a Rust-side table and no teardown hook is needed.
//! Branding uses a hidden NUL-prefixed slot on the instance. Results use
//! the codebase's plain thenable shape (`{ then(onFulfilled, onRejected) }`)
//! rather than a real `Promise`; they settle synchronously.
//!
//! # Divergences
//!
//! * Results are thenables, not real promises: no `catch`/`finally`, and
//!   callbacks run synchronously at `then()` time.
//! * `usageDetails` is an empty plain object; Chrome returns a
//!   `StorageUsageDetails` dictionary with per-bucket keys when available.
//! * `persist()` never changes origin state (nothing persists across
//!   reloads in this engine yet); it always resolves `false`.
//! * `getDirectory()` always rejects — the engine has no File System
//!   Access handles.
//! * A forged instance with the hidden brand slot can call the methods;
//!   hidden-key branding is the established pattern for these islands.
//!
//! WIRING: call `install_storage_manager(heap, global, ctx)` from
//! `install_web_apis_inner` after the base `navigator` exists, and call
//! `remove_storage_manager_context(ctx)` from `remove_context`.

use crate::bindings::{ApiError, CTX_KEY, ContextId};
use crate::builtin_object_array::{call_function, is_callable};
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap, PropKey, WellKnown};
use crate::value::{AccessorProp, NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden slot on `navigator` holding the stable `StorageManager` instance.
const NAV_STORAGE_KEY: &str = "\u{0}bowser:storage-manager";
/// Hidden slot on `navigator` holding the prototype of the manager instance.
const NAV_STORAGE_PROTO_KEY: &str = "\u{0}bowser:storage-manager:proto";
/// Hidden brand slot stamped on the manager instance.
const SM_BRAND_KEY: &str = "\u{0}bowser:storage-manager:brand";
/// Hidden result slot on a settled thenable.
const THEN_RESULT_KEY: &str = "\u{0}bowser:storage-manager:result";
/// Hidden rejection slot on a settled thenable (mutually exclusive).
const THEN_ERROR_KEY: &str = "\u{0}bowser:storage-manager:error";

/// Chrome's default opaque origin quota (10 GiB).
const DEFAULT_QUOTA: f64 = 10.0 * 1024.0 * 1024.0 * 1024.0;
/// Error text used by the `getDirectory()` rejection.
const NO_DIRECTORY: &str = "NotSupportedError: File System Access handles are not implemented";

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

fn type_err(msg: &str) -> NativeError {
    NativeError::TypeError(msg.to_string())
}

fn hidden_data(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), NativeError> {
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
    .map_err(|_| oom())
}

/// Brand check shared by all StorageManager methods.
fn manager_of(heap: &Heap, this: Value) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) if heap.get_property(o, Wtf8::from_str(SM_BRAND_KEY)).is_some() => Ok(o),
        _ => Err(type_err(
            "Illegal invocation: receiver is not a StorageManager",
        )),
    }
}

/// Build a settled thenable resolving to `result`, or rejecting with `error`.
///
/// The result/error is stored under a hidden NUL key so page code cannot
/// accidentally enumerate it. The thenable is rooted as soon as it is
/// allocated: later allocations (`then` native, result object) may collect.
fn make_thenable(
    heap: &mut Heap,
    result: Option<Value>,
    error: Option<Value>,
) -> Result<Value, NativeError> {
    let thenable = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    let base = heap.protect(Value::Object(thenable));
    let outcome = (|| -> Result<(), NativeError> {
        match (result, error) {
            (Some(v), None) => hidden_data(heap, thenable, THEN_RESULT_KEY, v)?,
            (None, Some(e)) => hidden_data(heap, thenable, THEN_ERROR_KEY, e)?,
            _ => return Err(type_err("internal: thenable needs one outcome")),
        }
        let then = new_native_function(heap, "then", n_then, 2)?;
        hidden_data(heap, thenable, "then", Value::Object(then))?;
        Ok(())
    })();
    heap.release_temp(base);
    outcome?;
    Ok(Value::Object(thenable))
}

/// `then` on a settled result thenable, matching `bindings_clipboard`.
fn n_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let obj = manager_thenable_of(heap, this)?;
    if let Some(cb) = args.first()
        && !matches!(cb, Value::Null | Value::Undefined)
        && !is_callable(heap, *cb)
    {
        return Err(type_err("then: onFulfilled must be callable or null"));
    }
    if let Some(cb) = args.get(1)
        && !matches!(cb, Value::Null | Value::Undefined)
        && !is_callable(heap, *cb)
    {
        return Err(type_err("then: onRejected must be callable or null"));
    }
    let result = heap.get_property(obj, Wtf8::from_str(THEN_RESULT_KEY));
    let error = heap.get_property(obj, Wtf8::from_str(THEN_ERROR_KEY));
    if let Some(Property { value, .. }) = result
        && let Some(cb) = args.first()
        && is_callable(heap, *cb)
    {
        call_function(heap, *cb, Value::Undefined, &[value])?;
    } else if let Some(Property { value, .. }) = error
        && let Some(cb) = args.get(1)
        && is_callable(heap, *cb)
    {
        call_function(heap, *cb, Value::Undefined, &[value])?;
    }
    Ok(this)
}

/// Brand check for thenables: a hidden result or error slot must exist.
fn manager_thenable_of(heap: &Heap, this: Value) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o)
            if heap
                .get_property(o, Wtf8::from_str(THEN_RESULT_KEY))
                .is_some()
                || heap
                    .get_property(o, Wtf8::from_str(THEN_ERROR_KEY))
                    .is_some() =>
        {
            Ok(o)
        }
        _ => Err(type_err(
            "Illegal invocation: not a StorageManager thenable",
        )),
    }
}

/// `navigator.storage` getter: mint one manager per navigator, then keep it.
fn n_storage_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let navigator = match this {
        Value::Object(o) if heap.get_property(o, Wtf8::from_str(CTX_KEY)).is_some() => o,
        _ => return Err(type_err("Illegal invocation: receiver is not Navigator")),
    };
    if let Some(Property {
        value: Value::Object(o),
        ..
    }) = heap.get_property(navigator, Wtf8::from_str(NAV_STORAGE_KEY))
    {
        return Ok(Value::Object(o));
    }
    let proto = match heap.get_property(navigator, Wtf8::from_str(NAV_STORAGE_PROTO_KEY)) {
        Some(Property {
            value: Value::Object(o),
            ..
        }) => o,
        _ => return Err(type_err("internal: StorageManager prototype missing")),
    };
    let ctx_value = match heap.get_property(navigator, Wtf8::from_str(CTX_KEY)) {
        Some(Property { value, .. }) => value,
        None => return Err(type_err("internal: context stamp missing")),
    };
    let manager = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    let base = heap.protect(Value::Object(manager));
    let outcome = (|| -> Result<(), NativeError> {
        heap.set_prototype(manager, Value::Object(proto));
        hidden_data(heap, manager, SM_BRAND_KEY, Value::Bool(true))?;
        hidden_data(heap, manager, CTX_KEY, ctx_value)?;
        hidden_data(heap, navigator, NAV_STORAGE_KEY, Value::Object(manager))?;
        Ok(())
    })();
    heap.release_temp(base);
    outcome?;
    Ok(Value::Object(manager))
}

fn n_storage_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(type_err(
        "Failed to construct 'StorageManager': Illegal constructor",
    ))
}

fn n_estimate(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    manager_of(heap, this)?;
    let details = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    let base = heap.protect(Value::Object(details));
    let outcome = (|| -> Result<Value, NativeError> {
        let result = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .map_err(|_| oom())?;
        let base2 = heap.protect(Value::Object(result));
        let build = (|| -> Result<(), NativeError> {
            heap.define_property_str(result, "quota", Property::data(Value::Float(DEFAULT_QUOTA)))
                .map_err(|_| oom())?;
            heap.define_property_str(result, "usage", Property::data(Value::Float(0.0)))
                .map_err(|_| oom())?;
            heap.define_property_str(
                result,
                "usageDetails",
                Property::data(Value::Object(details)),
            )
            .map_err(|_| oom())
        })();
        heap.release_temp(base2);
        build?;
        make_thenable(heap, Some(Value::Object(result)), None)
    })();
    heap.release_temp(base);
    outcome
}

fn n_bool_result(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    manager_of(heap, this)?;
    make_thenable(heap, Some(Value::Bool(false)), None)
}

fn n_persisted(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    n_bool_result(heap, this, args)
}

fn n_persist(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    n_bool_result(heap, this, args)
}

fn n_get_directory(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    manager_of(heap, this)?;
    let msg = heap.alloc_str(NO_DIRECTORY).map_err(|_| oom())?;
    make_thenable(heap, None, Some(Value::Str(msg)))
}

/// Install the surface into a page realm. No-op when already installed.
/// Tear down the context (no Rust-side state to release; kept for symmetry).
pub fn remove_storage_manager_context(_ctx: ContextId) {}

pub fn install_storage_manager(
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
    if heap
        .get_property(navigator, Wtf8::from_str(NAV_STORAGE_KEY))
        .is_some()
    {
        return Ok(());
    }
    let base = heap.protect(Value::Object(navigator));
    // The production navigator object is stamped with the realm CTX_KEY by
    // `install_web_apis`; a fallback navigator minted by this island is not.
    if heap
        .get_property(navigator, Wtf8::from_str(CTX_KEY))
        .is_none()
    {
        hidden_data(heap, navigator, CTX_KEY, Value::Int(ctx.0 as i32))
            .map_err(|_| ApiError::OutOfMemory)?;
    }

    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.protect(Value::Object(proto));
    for (name, f) in [
        ("estimate", n_estimate as NativeFn),
        ("persisted", n_persisted as NativeFn),
        ("persist", n_persist as NativeFn),
        ("getDirectory", n_get_directory as NativeFn),
    ] {
        let f = new_native_function(heap, name, f, 0).map_err(|_| ApiError::OutOfMemory)?;
        heap.define_property_str(
            proto,
            name,
            Property {
                value: Value::Object(f),
                writable: true,
                enumerable: true,
                configurable: true,
            },
        )?;
    }
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag = heap.alloc_str("StorageManager")?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )?;
    let ctor = new_native_function(heap, "StorageManager", n_storage_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    heap.protect(Value::Object(ctor));
    heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
    heap.define_property_str(
        proto,
        "constructor",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    heap.mark_native_constructor(n_storage_ctor);
    heap.define_property_str(
        global,
        "StorageManager",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;

    let manager = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.protect(Value::Object(manager));
    heap.set_prototype(manager, Value::Object(proto));
    hidden_data(heap, manager, SM_BRAND_KEY, Value::Bool(true))
        .map_err(|_| ApiError::OutOfMemory)?;
    hidden_data(heap, manager, CTX_KEY, Value::Int(ctx.0 as i32))
        .map_err(|_| ApiError::OutOfMemory)?;
    // A hidden prototype slot lets the getter rebuild the stable instance
    // if a realm ever clears the manager slot; the manager is already
    // minted here so this is only a defensive fallback.
    hidden_data(heap, navigator, NAV_STORAGE_PROTO_KEY, Value::Object(proto))
        .map_err(|_| ApiError::OutOfMemory)?;
    hidden_data(heap, navigator, NAV_STORAGE_KEY, Value::Object(manager))
        .map_err(|_| ApiError::OutOfMemory)?;

    let getter = new_native_function(heap, "storage", n_storage_get, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    let mut accessor = AccessorProp::new(Value::Object(getter), Value::Undefined);
    accessor.enumerable = true;
    accessor.configurable = true;
    heap.define_accessor_str(navigator, "storage", accessor)?;
    heap.release_temp(base);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        ctx: ContextId,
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
        install_storage_manager(vm.heap_mut(), global, ctx).expect("install");
        Fx { vm, ctx, doc }
    }

    fn eval(fx: &mut Fx, src: &str) -> String {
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

    #[test]
    fn surface_matches_the_expected_shape() {
        let mut fx = setup();
        assert_eq!(eval(&mut fx, "typeof StorageManager"), "function");
        assert_eq!(eval(&mut fx, "StorageManager.length"), "0");
        assert_eq!(eval(&mut fx, "StorageManager.name"), "StorageManager");
        assert_eq!(eval(&mut fx, "typeof navigator.storage"), "object");
        assert_eq!(
            eval(&mut fx, "navigator.storage instanceof StorageManager"),
            "true"
        );
        assert_eq!(
            eval(&mut fx, "navigator.storage.constructor === StorageManager"),
            "true"
        );
        for name in ["estimate", "persisted", "persist", "getDirectory"] {
            assert_eq!(
                eval(&mut fx, &format!("typeof navigator.storage.{name}")),
                "function"
            );
        }
        assert_eq!(eval(&mut fx, "Object.keys(navigator.storage).length"), "0");
    }

    #[test]
    fn manager_is_stable_and_illegal_to_construct() {
        let mut fx = setup();
        assert_eq!(
            eval(&mut fx, "navigator.storage === navigator.storage"),
            "true"
        );
        assert_eq!(
            eval(
                &mut fx,
                "var r = 'none'; try { new StorageManager(); } catch (e) { r = e.name; } r"
            ),
            "TypeError"
        );
        let g = match fx.vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            _ => unreachable!(),
        };
        install_storage_manager(fx.vm.heap_mut(), g, fx.ctx).expect("idempotent");
        assert_eq!(
            eval(&mut fx, "navigator.storage === navigator.storage"),
            "true"
        );
    }

    #[test]
    fn estimate_resolves_zero_usage_and_a_bounded_quota() {
        let mut fx = setup();
        let src = r#"
            var seen = null;
            navigator.storage.estimate().then(function (d) { seen = d; });
            seen && seen.usage === 0 && seen.quota >= 1 &&
                typeof seen.usageDetails === "object" && seen.quota <= 1e15
        "#;
        assert!(eval_bool(&mut fx, src), "estimate shape");
    }

    #[test]
    fn persisted_and_persist_resolve_false() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx,
            "var seen = null; navigator.storage.persisted().then(function (v) { seen = v; }); seen === false"
        ));
        assert!(eval_bool(
            &mut fx,
            "var seen = null; navigator.storage.persist().then(function (v) { seen = v; }); seen === false"
        ));
    }

    #[test]
    fn get_directory_rejects_with_not_supported_error() {
        let mut fx = setup();
        let src = r#"
            var seen = null;
            navigator.storage.getDirectory().then(function () { seen = "ok"; }, function (e) { seen = e; });
            typeof seen === "string" && seen.indexOf("NotSupportedError") >= 0
        "#;
        assert!(eval_bool(&mut fx, src));
    }

    #[test]
    fn methods_brand_check_the_receiver() {
        let mut fx = setup();
        for name in ["estimate", "persisted", "persist", "getDirectory"] {
            let src = format!(
                "var r = 'none'; try {{ navigator.storage.{name}.call({{}}) }} catch (e) {{ r = e.name; }} r"
            );
            assert_eq!(eval(&mut fx, &src), "TypeError", "{name}");
        }
    }

    #[test]
    fn thenable_rejects_non_callable_arguments_but_never_throws_for_null() {
        let mut fx = setup();
        assert_eq!(
            eval(
                &mut fx,
                "var seen = null; navigator.storage.persisted().then(null); 'ok'"
            ),
            "ok"
        );
        assert_eq!(
            eval(
                &mut fx,
                "var r = 'none'; try { navigator.storage.persisted().then(1); } catch (e) { r = e.name; } r"
            ),
            "TypeError"
        );
    }

    #[test]
    fn no_host_state_survives_context_removal() {
        let mut fx = setup();
        remove_storage_manager_context(fx.ctx);
        let g = match fx.vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            _ => unreachable!(),
        };
        install_storage_manager(fx.vm.heap_mut(), g, fx.ctx).expect("reinstall");
        assert_eq!(eval(&mut fx, "typeof navigator.storage"), "object");
    }
}
