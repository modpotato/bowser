//! Static `Response` factories: `Response.error()`, `Response.json(data, init?)`
//! and `Response.redirect(url, status?)`.
//!
//! The engine's fetch path already creates response wrappers and stores their
//! raw bytes in `WebApis.responses`; this module adds the three static
//! constructors on top of that shared seam. Every returned object has the
//! ordinary fetch response surface (including `text`, `json`, `arrayBuffer`,
//! `body` and `headers`), so callers cannot tell a synthetic response from a
//! fetched one except through `type`, `url`, `status` and the headers.
//!
//! # Wiring
//!
//! In `bindings.rs::install_web_apis_inner`, after `install_storage`:
//!
//! ```ignore
//! crate::bindings_response_static::install_response_static(
//!     heap, global, ContextId(id),
//! )?;
//! ```
//!
//! No teardown hook is needed: the host table only stores the context's
//! prototype handle, which stays rooted through `global.Response.prototype`.

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, mint_static_response, web_apis, with_temp_root,
};
use crate::builtin_object_array::call_function;
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

const RESPONSE_GLOBAL: &str = "Response";

struct StaticHost {
    /// Prototype for every synthetic response. Kept in a Rust table as a Gc
    /// handle, but rooted independently by `global.Response.prototype`.
    proto: Gc<Object>,
    /// Page global, used to reach `JSON.stringify`. Rooted by the VM.
    global: Gc<Object>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, StaticHost>> = RefCell::new(HashMap::new());
}

fn type_err(label: &str, msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(format!(
        "Failed to execute '{label}' on 'Response': {}",
        msg.into()
    ))
}

fn range_err(label: &str, msg: impl Into<String>) -> NativeError {
    NativeError::RangeError(format!(
        "Failed to execute '{label}' on 'Response': {}",
        msg.into()
    ))
}

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

/// Define a writable/enumerable/configurable own data property, overwriting an
/// accessor where necessary (the engine's internal define path ignores the old
/// attribute bits).
fn overwrite(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(obj, name, Property::data(value))
        .map_err(|_| oom())
}

fn own_prop(heap: &Heap, obj: Gc<Object>, name: &str) -> Option<Value> {
    heap.get_property(obj, Wtf8::from_str(name))
        .map(|p| p.value)
}

fn proto_of(ctx: ContextId) -> Option<Gc<Object>> {
    HOSTS.with(|h| h.borrow().get(&ctx.0).map(|host| host.proto))
}

/// Install the `Response` global with its three static factories. If a later
/// wave installs a full `Response` constructor, this patches the existing
/// object in place and preserves the constructor's other members.
pub fn install_response_static(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let ctor = match own_prop(heap, global, RESPONSE_GLOBAL) {
        Some(Value::Object(o)) => o,
        Some(_) => return Err(ApiError::MissingGlobal),
        None => {
            let f = new_native_function(heap, "Response", n_response_ctor, 1)
                .map_err(|_| ApiError::OutOfMemory)?;
            heap.define_property_str(global, RESPONSE_GLOBAL, Property::data(Value::Object(f)))
                .map_err(|_| ApiError::OutOfMemory)?;
            f
        }
    };

    // The engine's native-function template marks `prototype` enumerable;
    // Chrome's interface objects do not. Canonicalize it here.
    heap.define_property_str(
        ctor,
        "prototype",
        Property {
            value: own_prop(heap, ctor, "prototype").unwrap_or(Value::Undefined),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| ApiError::OutOfMemory)?;
    let proto = match own_prop(heap, ctor, "prototype") {
        Some(Value::Object(p)) => p,
        _ => {
            let p = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .map_err(|_| ApiError::OutOfMemory)?;
            heap.define_property_str(
                ctor,
                "prototype",
                Property {
                    value: Value::Object(p),
                    writable: true,
                    enumerable: false,
                    configurable: false,
                },
            )
            .map_err(|_| ApiError::OutOfMemory)?;
            p
        }
    };
    // Response objects minted by the fetch pipeline currently inherit from
    // Object.prototype; the new synthetic ones use this prototype so static
    // factories can be distinguished with `instanceof Response`.
    heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
        .map_err(|_| ApiError::OutOfMemory)?;
    HOSTS.with(|h| {
        h.borrow_mut().insert(ctx.0, StaticHost { proto, global });
    });

    install_static(heap, ctor, "error", n_response_error, 0)?;
    install_static(heap, ctor, "json", n_response_json, 1)?;
    install_static(heap, ctor, "redirect", n_response_redirect, 1)?;

    let proto_val = Value::Object(proto);
    with_temp_root(heap, proto_val, |heap| {
        let ctor_val = Value::Object(ctor);
        heap.define_property_str(proto, "constructor", Property::data(ctor_val))
            .map_err(|_| ApiError::OutOfMemory)?;
        Ok::<(), ApiError>(())
    })?;
    Ok(())
}

pub fn remove_response_static_context(ctx: ContextId) {
    HOSTS.with(|h| {
        h.borrow_mut().remove(&ctx.0);
    });
}

fn install_static(
    heap: &mut Heap,
    ctor: Gc<Object>,
    name: &'static str,
    f: NativeFn,
    length: u32,
) -> Result<(), ApiError> {
    let value = new_native_function(heap, name, f, length).map_err(|_| ApiError::OutOfMemory)?;
    heap.define_property_str(
        ctor,
        name,
        Property {
            value: Value::Object(value),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )
    .map_err(|_| ApiError::OutOfMemory)?;
    Ok(())
}

/// Minimal `Response` constructor. Chrome accepts a body/init pair, but this
/// wave only promises the static factories; use one of those instead.
fn n_response_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(type_err(
        "Response",
        "the Response constructor is not implemented; use Response.error/json/redirect",
    ))
}

fn ctx_from_this(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    let Value::Object(o) = this else {
        return Err(type_err("Response", "Illegal invocation"));
    };
    match own_prop(heap, o, CTX_KEY) {
        Some(Value::Int(id)) => Ok(ContextId(id as u32)),
        _ => Err(type_err("Response", "Illegal invocation")),
    }
}

/// Resolve the realm of a static call: static natives receive `this == the
/// Response constructor`, which carries the engine `CTX_KEY` stamp.
fn static_ctx(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    if !matches!(this, Value::Object(_)) {
        return Err(type_err("Response", "Illegal invocation"));
    }
    let ctx = ctx_from_this(heap, this)?;
    if proto_of(ctx).is_none() {
        return Err(type_err("Response", "Illegal invocation"));
    }
    Ok(ctx)
}

fn parse_headers_init(heap: &mut Heap, value: Value) -> Result<Vec<(String, String)>, NativeError> {
    let Value::Object(o) = value else {
        return Err(type_err("Response", "init.headers must be an object"));
    };
    // A real `Headers` object carries a hidden snapshot of its pairs. Read it
    // directly; the public iteration API is a thenable-free JS iterator that
    // would need a microtask checkpoint to drive from Rust.
    // Sequence-of-pairs form accepted by the Fetch spec (`[['a','b']]`).
    if matches!(heap.get(o).kind, ObjectKind::Array) {
        let mut out = Vec::new();
        for i in 0..1024 {
            let Some(pair) = heap
                .get_property(o, Wtf8::from_str(&i.to_string()))
                .map(|p| p.value)
            else {
                break;
            };
            let Value::Object(pair) = pair else { break };
            let Some(a) = heap
                .get_property(pair, Wtf8::from_str("0"))
                .map(|p| p.value)
            else {
                break;
            };
            let Some(b) = heap
                .get_property(pair, Wtf8::from_str("1"))
                .map(|p| p.value)
            else {
                break;
            };
            out.push((
                crate::bindings::arg_to_string(heap, a)?,
                crate::bindings::arg_to_string(heap, b)?,
            ));
        }
        return Ok(out);
    }
    let snapshot_key = Wtf8::from_str("\u{0}bowser:storage:headers-snapshot");
    if let Some(snapshot) = heap.get_property(o, snapshot_key).map(|p| p.value)
        && let Value::Object(arr) = snapshot
    {
        let mut out = Vec::new();
        for i in 0..1024 {
            let Some(pair) = heap
                .get_property(arr, Wtf8::from_str(&i.to_string()))
                .map(|p| p.value)
            else {
                break;
            };
            let Value::Object(pair) = pair else { break };
            let Some(a) = heap
                .get_property(pair, Wtf8::from_str("0"))
                .map(|p| p.value)
            else {
                break;
            };
            let Some(b) = heap
                .get_property(pair, Wtf8::from_str("1"))
                .map(|p| p.value)
            else {
                break;
            };
            let name = crate::bindings::arg_to_string(heap, a)?;
            let value = crate::bindings::arg_to_string(heap, b)?;
            out.push((name, value));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for key in heap.own_property_keys(o) {
        let name = key.as_wtf8().to_utf8_lossy().into_owned();
        let Some(value) = heap.get_property(o, Wtf8::from_str(&name)).map(|p| p.value) else {
            continue;
        };
        let value = crate::bindings::arg_to_string(heap, value)?;
        out.push((name, value));
    }
    Ok(out)
}

type InitParts = (u16, String, Vec<(String, String)>);

fn init_status_and_headers(
    heap: &mut Heap,
    init: Value,
    label: &str,
) -> Result<InitParts, NativeError> {
    match init {
        Value::Undefined | Value::Null => Ok((200, String::new(), Vec::new())),
        Value::Object(o) => {
            let status = match own_prop(heap, o, "status") {
                None | Some(Value::Undefined) => 200,
                Some(v) => {
                    let n = crate::builtin_object_array::to_number(v)?;
                    if !n.is_finite() || n.fract() != 0.0 || !(200.0..=599.0).contains(&n) {
                        return Err(range_err(
                            label,
                            "init.status must be in the range [200, 599]",
                        ));
                    }
                    n as u16
                }
            };
            let status_text = match own_prop(heap, o, "statusText") {
                None | Some(Value::Undefined) => String::new(),
                Some(v) => crate::bindings::arg_to_string(heap, v)?,
            };
            let headers = match own_prop(heap, o, "headers") {
                None | Some(Value::Undefined) | Some(Value::Null) => Vec::new(),
                Some(v) => parse_headers_init(heap, v)?,
            };
            Ok((status, status_text, headers))
        }
        _ => Err(type_err(label, "init must be an object")),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    heap: &mut Heap,
    ctx: ContextId,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
    status: u16,
    status_text: &str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    url: &str,
    ty: &'static str,
) -> Result<Value, NativeError> {
    let parsed =
        bowser_url::parse("https://example.invalid/", None).expect("valid placeholder URL");
    let value = mint_static_response(heap, rc, status, headers, body, parsed)?;
    let Value::Object(obj) = value else {
        unreachable!()
    };
    let proto = proto_of(ctx).ok_or_else(|| type_err("Response", "context is gone"))?;
    heap.set_prototype(obj, Value::Object(proto));
    let url_val = Value::Str(heap.alloc_str(url).map_err(|_| oom())?);
    let status_val = Value::Str(heap.alloc_str(status_text).map_err(|_| oom())?);
    let type_val = Value::Str(heap.alloc_str(ty).map_err(|_| oom())?);
    with_temp_root(heap, Value::Object(obj), |heap| {
        overwrite(heap, obj, "url", url_val)?;
        overwrite(heap, obj, "statusText", status_val)?;
        overwrite(heap, obj, "type", type_val)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

fn make_error_response(
    heap: &mut Heap,
    ctx: ContextId,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
) -> Result<Value, NativeError> {
    let value = finish(heap, ctx, rc, 0, "", Vec::new(), Vec::new(), "", "error")?;
    let Value::Object(obj) = value else {
        unreachable!()
    };
    // Error responses have no body at all (not even a closed stream).
    null_body(heap, obj)?;
    Ok(Value::Object(obj))
}

/// Remove the stream synthesized by the enricher for an empty byte snapshot.
/// `Response.error()` and `Response.redirect()` have no body at all.
fn null_body(heap: &mut Heap, obj: Gc<Object>) -> Result<(), NativeError> {
    with_temp_root(heap, Value::Object(obj), |heap| {
        overwrite(heap, obj, "body", Value::Null)
    })
}

fn n_response_error(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = static_ctx(heap, this)?;
    let rc = web_apis(ctx).ok_or_else(|| type_err("Response", "context is gone"))?;
    make_error_response(heap, ctx, &rc)
}

fn json_stringify(heap: &mut Heap, ctx: ContextId, data: Value) -> Result<Value, NativeError> {
    let global = proto_of(ctx)
        .map(|_| ())
        .and_then(|_| HOSTS.with(|h| h.borrow().get(&ctx.0).map(|host| host.global)));
    let Some(global) = global else {
        return Err(type_err("Response.json", "context is gone"));
    };
    let Some(json) = own_prop(heap, global, "JSON") else {
        return Err(type_err("Response.json", "JSON.stringify is unavailable"));
    };
    let Value::Object(json) = json else {
        return Err(type_err("Response.json", "JSON.stringify is unavailable"));
    };
    let Some(stringify) = own_prop(heap, json, "stringify") else {
        return Err(type_err("Response.json", "JSON.stringify is unavailable"));
    };
    call_function(heap, stringify, Value::Undefined, &[data])
}

fn n_response_json(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = static_ctx(heap, this)?;
    let data = *args
        .first()
        .ok_or_else(|| type_err("Response.json", "data is not JSON serializable"))?;
    let encoded = json_stringify(heap, ctx, data)?;
    let Value::Str(s) = encoded else {
        return Err(type_err("Response.json", "data is not JSON serializable"));
    };
    let text = s.as_wtf8().to_utf8_lossy().into_owned();
    let init = args.get(1).copied().unwrap_or(Value::Undefined);
    let (status, status_text, mut headers) = init_status_and_headers(heap, init, "Response.json")?;
    let lower_name = |s: &str| s.to_ascii_lowercase();
    if !headers
        .iter()
        .any(|(name, _)| lower_name(name) == "content-type")
    {
        headers.push(("content-type".to_string(), "application/json".to_string()));
    }
    let rc = web_apis(ctx).ok_or_else(|| type_err("Response.json", "context is gone"))?;
    finish(
        heap,
        ctx,
        &rc,
        status,
        &status_text,
        headers,
        text.into_bytes(),
        "",
        "default",
    )
}

fn n_response_redirect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = static_ctx(heap, this)?;
    let Some(url_value) = args.first().copied() else {
        return Err(type_err(
            "Response.redirect",
            "1 argument required, but only 0 present",
        ));
    };
    let input = arg_to_string(heap, url_value)?;
    let status = match args.get(1).copied() {
        None | Some(Value::Undefined) => 302,
        Some(value) => {
            let n = crate::builtin_object_array::to_number(value)?;
            if !n.is_finite() || n.fract() != 0.0 {
                return Err(range_err("Response.redirect", "status must be an integer"));
            }
            n as u16
        }
    };
    if !matches!(status, 301 | 302 | 303 | 307 | 308) {
        return Err(range_err("Response.redirect", "Invalid status code"));
    }
    let rc = web_apis(ctx).ok_or_else(|| type_err("Response.redirect", "context is gone"))?;
    let base = { rc.borrow().base_url.clone() };
    let parsed = bowser_url::parse(&input, Some(&base)).map_err(|_| {
        type_err(
            "Response.redirect",
            format!("Failed to parse URL from {input}"),
        )
    })?;
    let location = parsed.serialize();
    let value = finish(
        heap,
        ctx,
        &rc,
        status,
        "",
        vec![("location".to_string(), location)],
        Vec::new(),
        "",
        "default",
    )?;
    let Value::Object(obj) = value else {
        unreachable!()
    };
    null_body(heap, obj)?;
    Ok(Value::Object(obj))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use bowser_dom::Document;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.test/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("page web apis"),
        );
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        install_response_static(vm.heap_mut(), global, ctx).expect("install");
        Fx { vm, doc, ctx }
    }

    fn eval_str(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn static_factories_obey_response_retention_cap() {
        let mut fx = setup();
        let ctx = fx.ctx;
        for _ in 0..70 {
            let _ = eval_str(&mut fx, "Response.json({a:1}); 'x'");
        }
        let n = web_apis(ctx)
            .expect("context")
            .borrow()
            .retained_response_count();
        assert!(n <= 64, "static factories retained {n} response bodies");
    }

    #[test]
    fn static_factory_surface() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "[typeof Response,\
             Object.keys(Response).filter(function(k){return k.charCodeAt(0)!==0;}).sort().join(','),\
             Response.error.length,\
             Response.json.length,\
             Response.redirect.length].join('|')",
        );
        assert_eq!(out, "function||0|1|1");
    }

    #[test]
    fn response_prototype_descriptor_is_non_writable() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "(function(){var d=Object.getOwnPropertyDescriptor(Response,'prototype');\
             return [d.writable,d.enumerable,d.configurable].join('|');})()",
        );
        assert_eq!(out, "false|false|false");
    }

    #[test]
    fn error_response_shape() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "var r=Response.error();\
             [r.status,r.statusText,r.type,r.url,r.ok,r.body,r.bodyUsed,r.headers.get('x'),\
             typeof r.text,typeof r.json,typeof r.arrayBuffer,r instanceof Response].join('|')",
        );
        assert_eq!(
            out,
            "0||error||false||false||function|function|function|true"
        );
    }

    #[test]
    fn json_response_roundtrip() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "(function(){var r=Response.json({a:1,b:[2,3]},{status:201,statusText:'Made'});\
             var v=r.json(); return [r.status,r.statusText,r.type,\
             r.headers.get('content-type'),v.a,v.b[1]].join('|');})()",
        );
        // `Response.json()` is synchronous in this engine, like the existing
        // `Response.text()`; no `.then()` exists yet.
        assert_eq!(out, "201|Made|default|application/json|1|3");
    }

    #[test]
    fn body_used_is_set_by_body_readers() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "(function(){var r=Response.json({a:1}); var before=r.bodyUsed;\
             r.body.getReader(); return [before,r.bodyUsed,typeof r.body.getReader].join('|');})()",
        );
        assert_eq!(out, "false|true|function");
    }

    #[test]
    fn json_content_type_can_be_overridden() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "var r=Response.json({a:1},{\
             headers:[['Content-Type','application/vnd.test+json']]});\
             [r.status,r.headers.get('content-type')].join('|')",
        );
        assert_eq!(out, "200|application/vnd.test+json");
    }

    #[test]
    fn invalid_init_is_rejected_synchronously() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "function err(f){try{f();return 'ok';}catch(e){return e.name+':'+(e.message||'');}}\
             [err(function(){Response.json({}, {status:99});}),\
              err(function(){Response.redirect('/x',200);}),\
              err(function(){Response.redirect();})].join('|')",
        );
        assert_eq!(
            out,
            "RangeError:Failed to execute 'Response.json' on 'Response': init.status must be in the range [200, 599]|\
             RangeError:Failed to execute 'Response.redirect' on 'Response': Invalid status code|\
             TypeError:Failed to execute 'Response.redirect' on 'Response': 1 argument required, but only 0 present"
        );
    }

    #[test]
    fn redirect_response() {
        let mut fx = setup();
        let out = eval_str(
            &mut fx,
            "var r=Response.redirect('/next',301);\
             [r.status,r.headers.get('location'),r.url,String(r.body)].join('|')",
        );
        assert_eq!(out, "301|http://example.test/next||null");
    }
}
