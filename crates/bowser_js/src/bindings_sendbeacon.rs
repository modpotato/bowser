//! `navigator.sendBeacon()` for page VMs.
//!
//! Beacon bodies use the existing `fetch()` RequestInit path rather than a
//! second network stack: `sendBeacon(url, data)` is a `POST` whose body is
//! `data` and whose request carries the `keepalive` hint. The body may be a
//! string, a `Blob`, a `BufferSource`, or `FormData`; `fetch()` already owns
//! all four body conversions (including Blob type and multipart boundaries),
//! so this module adds no payload serializer and no new transport.
//!
//! The realm's `fetch` native is captured at install time and stored in a
//! hidden slot on `navigator`, so the binding works without a global lookup
//! at call time and stays bound to the same realm even if page script later
//! replaces `globalThis.fetch`. No `Gc` handle is kept in a Rust-side table;
//! the captured native stays reachable through the navigator object.
//!
//! # Divergences
//!
//! * `sendBeacon` returns `true` once the request is queued, without waiting
//!   for the promise that the wrapped `fetch` returns. That matches the
//!   browser boolean return, but network errors are not observable here.
//! * Chrome's 64 KiB beacon body limit is not enforced; the engine's generic
//!   32 MiB fetch body cap applies instead. A beacon's response is never
//!   observable, so the shared completed-response cache is FIFO-bounded to
//!   64 entries to stop repeated beacons retaining 32 MiB bodies forever.
//! * Non-buffer values stringify (BodyInit's USVString arm), but a
//!   `ReadableStream` is rejected: Chrome does not allow streams in beacons.
//! * `init.keepalive` is passed as a property of the synthetic RequestInit,
//!   but the current `n_fetch` does not read it (the engine has no separate
//!   unload-cancellation path). It is harmless and retained for parity.
//!
//! # Wiring
//!
//! Install from `install_web_apis_inner`, immediately after the global
//! `fetch` native is defined, with `(heap, global, ContextId(id))`.

use crate::bindings::{ApiError, ContextId, arg_to_string, with_temp_root};
use crate::builtin_object_array::call_function;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

const BEACON_CTX_KEY: &str = "\u{0}bowser:sendbeacon:ctx";
const BEACON_FETCH_KEY: &str = "\u{0}bowser:sendbeacon:fetch";
const BEACON_GLOBAL_KEY: &str = "\u{0}bowser:sendbeacon:global";
const ILLEGAL_RECEIVER: &str = "Illegal invocation";
const RS_HANDLE_KEY: &str = "\u{0}bowser:rs-handle";

fn hidden_data(v: Value) -> Property {
    Property {
        writable: false,
        enumerable: false,
        configurable: false,
        ..Property::data(v)
    }
}

fn type_error(msg: &str) -> NativeError {
    NativeError::TypeError(msg.to_owned())
}

fn navigator_of(heap: &Heap, this: Value) -> Result<(Gc<Object>, Gc<Object>), NativeError> {
    let Value::Object(o) = this else {
        return Err(type_error(ILLEGAL_RECEIVER));
    };
    let (Some(_), Some(Value::Object(global))) = (
        heap.get_property(o, Wtf8::from_str(BEACON_CTX_KEY)),
        heap.get_property(o, Wtf8::from_str(BEACON_GLOBAL_KEY))
            .map(|p| p.value),
    ) else {
        return Err(type_error(ILLEGAL_RECEIVER));
    };
    Ok((o, global))
}

fn fetch_of(heap: &Heap, nav: Gc<Object>) -> Result<Value, NativeError> {
    match heap.get_property(nav, Wtf8::from_str(BEACON_FETCH_KEY)) {
        Some(Property {
            value: v @ Value::Object(f),
            ..
        }) if matches!(crate::gc::object_kind(f), ObjectKind::NativeFunction(_)) => Ok(v),
        _ => Err(type_error("sendBeacon: fetch is unavailable")),
    }
}

fn native_body_value(heap: &Heap, v: Value) -> bool {
    match v {
        Value::Object(o) => {
            // A ReadableStream is a BodyInit in modern browsers but beacon
            // explicitly rejects it. The brand is an unforgeable hidden slot.
            if heap
                .get_property(o, Wtf8::from_str(RS_HANDLE_KEY))
                .is_some()
            {
                return false;
            }
            matches!(
                crate::gc::object_kind(o),
                ObjectKind::ArrayBuffer
                    | ObjectKind::TypedArrayView { .. }
                    | ObjectKind::DataView { .. }
            ) || crate::bindings_form_data::is_form_data_value(heap, v)
                || crate::bindings_blob::is_blob_value(heap, v)
        }
        Value::Str(_) => true,
        _ => false,
    }
}

/// BodyInit's USVString arm: values that are not a buffer/blob/FormData
/// stringify, as Chrome does for numbers, booleans and ordinary objects.
fn normalize_body(heap: &mut Heap, v: Value) -> Result<Value, NativeError> {
    if matches!(v, Value::Undefined | Value::Null) {
        return Ok(Value::Undefined);
    }
    if native_body_value(heap, v) {
        return Ok(v);
    }
    // A ReadableStream is deliberately not stringified.
    if let Value::Object(o) = v
        && heap
            .get_property(o, Wtf8::from_str(RS_HANDLE_KEY))
            .is_some()
    {
        return Err(type_error("sendBeacon cannot have a ReadableStream body"));
    }
    let text = arg_to_string(heap, v)?;
    Ok(Value::Str(heap.alloc_str(&text)?))
}

fn n_send_beacon(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    if args.is_empty() {
        return Err(type_error(
            "Failed to execute 'sendBeacon' on 'Navigator': 1 argument required, but only 0 present",
        ));
    }
    let (nav, global) = navigator_of(heap, this)?;
    let url = arg_to_string(heap, args[0])?;
    if let Some(i) = url.find(':') {
        let scheme = &url[..i];
        if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
            return Err(type_error("Beacons are only supported over HTTP(S)."));
        }
    }
    let data = normalize_body(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;

    // The synthetic RequestInit is an ordinary object: n_fetch reads its own
    // data properties, so no prototype chain is needed.
    let init = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(init), |heap| {
        for (name, value) in [
            ("method", Value::Str(heap.alloc_str("POST")?)),
            ("keepalive", Value::Bool(true)),
            ("body", data),
        ] {
            heap.define_property_str(init, name, Property::data(value))?;
        }
        let fetch = fetch_of(heap, nav)?;
        let url_val = Value::Str(heap.alloc_str(&url)?);
        // `call_function` roots the callee and arguments internally.
        call_function(
            heap,
            fetch,
            Value::Object(global),
            &[url_val, Value::Object(init)],
        )?;
        Ok(Value::Bool(true))
    })
}

/// Install `navigator.sendBeacon`. The global `fetch` native, when present,
/// is captured into a hidden slot on the existing (or freshly created)
/// `navigator` object.
pub fn install_send_beacon(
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
        BEACON_CTX_KEY,
        hidden_data(Value::Int(ctx.0 as i32)),
    )?;
    heap.define_property_str(
        navigator,
        BEACON_GLOBAL_KEY,
        hidden_data(Value::Object(global)),
    )?;
    if let Some(Property {
        value: v @ Value::Object(fetch),
        ..
    }) = heap.get_property(global, Wtf8::from_str("fetch"))
    {
        let _ = fetch;
        heap.define_property_str(navigator, BEACON_FETCH_KEY, hidden_data(v))?;
    }
    with_temp_root(heap, Value::Object(navigator), |heap| {
        let native =
            new_native_function(heap, "sendBeacon", n_send_beacon, 1).map_err(|_| AllocError)?;
        heap.define_property_str(
            navigator,
            "sendBeacon",
            Property::data(Value::Object(native)),
        )?;
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct Record {
        url: String,
        method: String,
        body: String,
        keepalive: bool,
        body_ptr: Option<usize>,
    }

    thread_local! {
        static CALLS: RefCell<Vec<Record>> = const { RefCell::new(Vec::new()) };
    }

    fn calls() -> Vec<Record> {
        CALLS.with(|c| c.borrow().clone())
    }

    fn prop(heap: &Heap, o: Gc<Object>, name: &str) -> Option<Value> {
        heap.get_property(o, Wtf8::from_str(name)).map(|p| p.value)
    }

    fn str_value(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => format!("{other:?}"),
        }
    }

    fn capture_fetch(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let url = args.first().copied().map(str_value).unwrap_or_default();
        let init = match args.get(1) {
            Some(Value::Object(o)) => Some(*o),
            _ => None,
        };
        let method = init
            .and_then(|o| prop(heap, o, "method"))
            .map(str_value)
            .unwrap_or_default();
        let keepalive = matches!(
            init.and_then(|o| prop(heap, o, "keepalive")),
            Some(Value::Bool(true))
        );
        let (body, body_ptr) = match init.and_then(|o| prop(heap, o, "body")) {
            Some(Value::Str(s)) => (s.as_wtf8().to_string(), None),
            Some(Value::Object(o)) => {
                let kind = match crate::gc::object_kind(o) {
                    ObjectKind::TypedArrayView { .. } => "typedarray",
                    ObjectKind::ArrayBuffer => "arraybuffer",
                    _ => "object",
                };
                (kind.to_owned(), Some(o.as_ptr() as usize))
            }
            Some(Value::Undefined | Value::Null) | None => (String::new(), None),
            Some(_) => ("other".to_owned(), None),
        };
        CALLS.with(|c| {
            c.borrow_mut().push(Record {
                url,
                method,
                body,
                keepalive,
                body_ptr,
            })
        });
        Ok(Value::Bool(true))
    }

    struct Fx {
        vm: Vm,
    }

    fn setup(with_fetch: bool) -> Fx {
        CALLS.with(|c| c.borrow_mut().clear());
        let mut vm = Vm::new();
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        crate::bindings_form_data::install_form_data(vm.heap_mut(), global).expect("FormData");
        if with_fetch {
            let stub =
                new_native_function(vm.heap_mut(), "fetch", capture_fetch, 0).expect("fetch stub");
            vm.heap_mut()
                .define_property_str(global, "fetch", Property::data(Value::Object(stub)))
                .expect("install fetch");
        } else {
            vm.heap_mut()
                .delete_property(global, Wtf8::from_str("fetch"));
        }
        install_send_beacon(vm.heap_mut(), global, ContextId(1)).expect("install");
        Fx { vm }
    }

    fn eval(fx: &mut Fx, src: &str) -> Value {
        fx.vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval {src:?}: {e:?}"))
    }

    fn eval_str(fx: &mut Fx, src: &str) -> String {
        str_value(eval(fx, src))
    }

    fn eval_err(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Ok(v) => panic!("expected error for {src:?}, got {v:?}"),
            Err(e) => format!("{e:?}"),
        }
    }

    fn global_object(fx: &mut Fx) -> Gc<Object> {
        match eval(fx, "globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        }
    }

    #[test]
    fn surface_is_a_one_argument_native_method() {
        let mut fx = setup(true);
        assert_eq!(eval_str(&mut fx, "typeof navigator.sendBeacon"), "function");
        assert_eq!(eval(&mut fx, "navigator.sendBeacon.length"), Value::Int(1));
        assert_eq!(eval_str(&mut fx, "navigator.sendBeacon.name"), "sendBeacon");
    }

    #[test]
    fn string_body_uses_a_keepalive_post() {
        let mut fx = setup(true);
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x', 'abc')"),
            Value::Bool(true)
        );
        assert_eq!(
            calls(),
            vec![Record {
                url: "/x".to_owned(),
                method: "POST".to_owned(),
                body: "abc".to_owned(),
                keepalive: true,
                body_ptr: None,
            }]
        );
    }

    #[test]
    fn illegal_receiver_and_missing_arguments_throw() {
        let mut fx = setup(true);
        let e = eval_err(&mut fx, "navigator.sendBeacon.call({}, '/x', 'a')");
        assert!(e.contains("Illegal invocation"), "{e}");
        let e = eval_err(&mut fx, "navigator.sendBeacon()");
        assert!(e.contains("1 argument required"), "{e}");
    }

    #[test]
    fn omitted_data_succeeds_with_no_body() {
        let mut fx = setup(true);
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x')"),
            Value::Bool(true)
        );
        assert_eq!(calls()[0].body, "");
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x', null)"),
            Value::Bool(true)
        );
        assert_eq!(calls()[1].body, "");
    }

    #[test]
    fn scalar_bodies_stringify_and_symbols_throw() {
        let mut fx = setup(true);
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x', 123)"),
            Value::Bool(true)
        );
        assert_eq!(calls()[0].body, "123");
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x', true)"),
            Value::Bool(true)
        );
        assert_eq!(calls()[1].body, "true");
        let e = eval_err(&mut fx, "navigator.sendBeacon('/x', Symbol())");
        assert!(e.contains("TypeError"), "{e}");
        assert_eq!(calls().len(), 2);
    }

    #[test]
    fn non_http_scheme_is_rejected_before_the_body() {
        let mut fx = setup(true);
        let e = eval_err(&mut fx, "navigator.sendBeacon('ftp://example.com/x', 123)");
        assert!(e.contains("HTTP(S)"), "{e}");
        assert!(calls().is_empty());
    }

    #[test]
    fn buffer_source_body_is_passed_through_unchanged() {
        let mut fx = setup(true);
        eval(&mut fx, "globalThis.u8 = new Uint8Array([1,2,3])");
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/u8', u8)"),
            Value::Bool(true)
        );
        let recorded = calls();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].body, "typedarray");
        let global = global_object(&mut fx);
        let u8 = match prop(fx.vm.heap_mut(), global, "u8") {
            Some(Value::Object(o)) => o,
            _ => panic!("u8 missing"),
        };
        assert_eq!(recorded[0].body_ptr, Some(u8.as_ptr() as usize));
    }

    #[test]
    fn form_data_body_is_passed_through_unchanged() {
        let mut fx = setup(true);
        eval(
            &mut fx,
            "globalThis.fd = new FormData(); fd.append('k','v')",
        );
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/fd', fd)"),
            Value::Bool(true)
        );
        let recorded = calls();
        assert_eq!(recorded.len(), 1);
        let global = global_object(&mut fx);
        let fd = match prop(fx.vm.heap_mut(), global, "fd") {
            Some(Value::Object(o)) => o,
            _ => panic!("fd missing"),
        };
        assert_eq!(recorded[0].body_ptr, Some(fd.as_ptr() as usize));
    }

    #[test]
    fn missing_fetch_reports_a_type_error() {
        let mut fx = setup(false);
        let e = eval_err(&mut fx, "navigator.sendBeacon('/x', 'a')");
        assert!(e.contains("TypeError"), "{e}");
    }

    /// The orchestrator's wiring call in `install_web_apis_inner` must be
    /// present: a real page VM exposes the method on its `navigator`.
    #[test]
    fn page_realm_exposes_the_method() {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("https://example.com/", None).unwrap();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "Test/1.0")
            .expect("install page APIs");
        let e = match vm.eval("typeof navigator.sendBeacon") {
            Ok(Value::Str(s)) => s.as_wtf8().to_string(),
            other => panic!("typeof navigator.sendBeacon: {other:?}"),
        };
        assert_eq!(e, "function");
        let e = match vm.eval("navigator.sendBeacon.length") {
            Ok(Value::Int(n)) => n,
            other => panic!("navigator.sendBeacon.length: {other:?}"),
        };
        assert_eq!(e, 1);
        // Symbol conversion throws before `fetch` is reached, proving the
        // realm's binding runs without touching the network.
        assert!(
            format!(
                "{:?}",
                vm.eval("navigator.sendBeacon('/x', Symbol())").unwrap_err()
            )
            .contains("TypeError")
        );
        crate::bindings::remove_context(ContextId(ctx));
    }

    fn throwing_fetch(
        _heap: &mut Heap,
        _this: Value,
        _args: &[Value],
    ) -> Result<Value, NativeError> {
        Err(type_error("replacement fetch must not be called"))
    }

    /// The synthetic init routes through the captured native, not a property
    /// lookup on the global, so later page code cannot hijack beacon traffic.
    #[test]
    fn later_fetch_override_does_not_affect_beacon() {
        RECEIVERS.with(|r| r.borrow_mut().clear());
        let mut fx = setup(true);
        let global = global_object(&mut fx);
        let f = new_native_function(fx.vm.heap_mut(), "fetch", throwing_fetch, 0).unwrap();
        fx.vm
            .heap_mut()
            .define_property_str(global, "fetch", Property::data(Value::Object(f)))
            .unwrap();
        assert_eq!(
            eval(&mut fx, "navigator.sendBeacon('/x', 'abc')"),
            Value::Bool(true)
        );
        assert_eq!(calls().len(), 1);
    }

    thread_local! {
        static RECEIVERS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    fn recording_fetch(
        heap: &mut Heap,
        this: Value,
        _args: &[Value],
    ) -> Result<Value, NativeError> {
        let ptr = match this {
            Value::Object(o) => o.as_ptr() as usize,
            _ => 0,
        };
        RECEIVERS.with(|r| r.borrow_mut().push(ptr));
        Ok(Value::Str(heap.alloc_str("")?))
    }

    /// The original bug: `fetch` was called with `this === undefined`, so a
    /// receiver-sensitive native inside the engine (the fetch/Response
    /// machinery lives on the global) broke. The synthetic init also has to
    /// be routed through the realm's captured native after
    /// `install_storage` has wrapped `global.fetch`.
    #[test]
    fn fetch_is_called_with_the_global_as_receiver() {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("https://example.com/", None).unwrap();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "Test/1.0")
            .expect("install page APIs");
        RECEIVERS.with(|r| r.borrow_mut().clear());
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        let fetch = new_native_function(vm.heap_mut(), "fetch", recording_fetch, 2).unwrap();
        vm.heap_mut()
            .define_property_str(global, "fetch", Property::data(Value::Object(fetch)))
            .unwrap();
        install_send_beacon(vm.heap_mut(), global, ContextId(ctx)).expect("reinstall");
        assert_eq!(
            vm.eval("navigator.sendBeacon('/x', 'abc')")
                .expect("beacon"),
            Value::Bool(true)
        );
        let receivers = RECEIVERS.with(|r| r.borrow().clone());
        assert_eq!(receivers, vec![global.as_ptr() as usize]);
        crate::bindings::remove_context(ContextId(ctx));
    }
}
