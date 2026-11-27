//! `createImageBitmap()` and the `ImageBitmap` interface.
//!
//! This binding reuses `bowser_paint::images::decode_image`, so every format
//! the layout engine can decode (PNG, GIF, JPEG, WebP) is accepted here too.
//! It is synchronous and allocation-bounded; no worker realm is needed.
//!
//! Deliberate divergences from a full browser:
//! - `createImageBitmap()` returns the bitmap object directly rather than a
//!   real `Promise`. `await createImageBitmap(blob)` still works, but
//!   `.then(...)` on the return value does not.
//! - HTML image/canvas elements, `ImageData`, and `OffscreenCanvas` are not
//!   accepted; `Blob`-like objects and existing `ImageBitmap`s are.
//! - Cropping an `ImageBitmap` source is not applied; the new bitmap gets the
//!   source's full dimensions.
//! - `resizeWidth`/`resizeHeight` resize the reported dimensions only; the
//!   shared decoder's pixels are discarded because this engine's canvas has
//!   no `drawImage(imageBitmap)` seam yet. `resizeQuality` is accepted but
//!   ignored.
//! - `imageOrientation`, `premultiplyAlpha` and `colorSpaceConversion` are
//!   enum-validated but ignored: the shared decoder already produces
//!   upright, straight-alpha, sRGB pixels.
//! - `close()` clears the stored dimensions and reports a zero-sized bitmap,
//!   matching the observable part of Chrome's detached state.
//!
//! Installed from `install_web_apis_inner` in `bindings.rs`; no task runner
//! hook is needed.

use bowser_paint::images::decode_image;

use crate::bindings::{ApiError, CTX_KEY, ContextId, err_type, with_temp_root};
use crate::builtin_string_number::{js_number_to_string, new_native_function};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{AccessorProp, NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

const IB_CTX_KEY: &str = "\u{0}bowser:image-bitmap-ctx";
const IB_WIDTH_KEY: &str = "\u{0}bowser:image-bitmap-width";
const IB_HEIGHT_KEY: &str = "\u{0}bowser:image-bitmap-height";
const IB_CLOSED_KEY: &str = "\u{0}bowser:image-bitmap-closed";
const IB_PROTO_KEY: &str = "\u{0}bowser:image-bitmap-proto";
const IB_ILLEGAL_RECEIVER: &str = "Illegal invocation";

/// Cap a single decoded image at 4096 x 4096 pixels (Chrome's long edge is
/// larger, but this is already 64 MiB of RGBA — enough for a page island).
const MAX_DIM: u32 = 4096;

fn alloc_ordinary(heap: &mut Heap) -> Result<Gc<Object>, AllocError> {
    heap.alloc_object(Object::new(ObjectKind::Ordinary))
}

fn stamp(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), AllocError> {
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
}

fn define_to_string_tag(heap: &mut Heap, obj: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let val = heap.alloc_str(tag)?;
    heap.define_property_key(
        obj,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(val),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

fn own_int(heap: &Heap, obj: Gc<Object>, name: &str) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(name)) {
        Some(p) => match p.value {
            Value::Int(i) if i >= 0 => Some(i as u32),
            Value::Float(f) if f >= 0.0 && f <= u32::MAX as f64 && f.fract() == 0.0 => {
                Some(f as u32)
            }
            _ => None,
        },
        None => None,
    }
}

fn own_bool(heap: &Heap, obj: Gc<Object>, name: &str) -> bool {
    matches!(
        heap.get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value),
        Some(Value::Bool(true))
    )
}

fn bitmap_of(heap: &Heap, value: Value) -> Result<Gc<Object>, NativeError> {
    let Value::Object(obj) = value else {
        return Err(err_type(IB_ILLEGAL_RECEIVER));
    };
    if heap.get_property(obj, Wtf8::from_str(IB_CTX_KEY)).is_none() {
        return Err(err_type(IB_ILLEGAL_RECEIVER));
    }
    Ok(obj)
}

fn dict_get(heap: &Heap, v: Value, name: &str) -> Option<Value> {
    let Value::Object(obj) = v else {
        return None;
    };
    heap.get_property(obj, Wtf8::from_str(name))
        .map(|p| p.value)
}

fn opt_dim(heap: &Heap, v: Value, name: &str) -> Result<Option<u32>, NativeError> {
    let Some(value) = dict_get(heap, v, name) else {
        return Ok(None);
    };
    if matches!(value, Value::Undefined | Value::Null) {
        return Ok(None);
    }
    let n = match value {
        Value::Int(i) => i as f64,
        Value::Float(f) => f,
        Value::Bool(b) => {
            if b {
                1.0
            } else {
                0.0
            }
        }
        Value::Str(s) => match s.as_wtf8().to_string().trim().parse::<f64>() {
            Ok(n) => n,
            Err(_) => return Err(err_type(format!("createImageBitmap: invalid {name}"))),
        },
        _ => return Err(err_type(format!("createImageBitmap: invalid {name}"))),
    };
    if !n.is_finite() || n.fract() != 0.0 || n < 0.0 {
        return Err(err_type(format!("createImageBitmap: invalid {name}")));
    }
    Ok(Some((n as u64).min(MAX_DIM as u64) as u32))
}

fn opt_enum(heap: &Heap, v: Value, name: &str, allowed: &[&str]) -> Result<(), NativeError> {
    let Some(value) = dict_get(heap, v, name) else {
        return Ok(());
    };
    if matches!(value, Value::Undefined | Value::Null) {
        return Ok(());
    }
    let text = arg_to_string_plain(heap, value)?;
    if !allowed.iter().any(|a| text.eq_ignore_ascii_case(a)) {
        return Err(err_type(format!(
            "createImageBitmap: invalid {name} value '{text}'"
        )));
    }
    Ok(())
}

fn arg_to_string_plain(_heap: &Heap, v: Value) -> Result<String, NativeError> {
    match v {
        Value::Str(s) => Ok(s.as_wtf8().to_string()),
        Value::Int(i) => Ok(i.to_string()),
        Value::Float(f) => Ok(js_number_to_string(f)),
        Value::Bool(b) => Ok(if b { "true" } else { "false" }.to_string()),
        Value::Null => Ok("null".to_string()),
        Value::Undefined => Ok("undefined".to_string()),
        _ => Err(err_type("createImageBitmap: expected a string")),
    }
}

fn n_image_bitmap_ctor(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Err(err_type(
        "Failed to construct 'ImageBitmap': Illegal constructor",
    ))
}

fn n_image_bitmap_close(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let obj = bitmap_of(heap, this)?;
    if !own_bool(heap, obj, IB_CLOSED_KEY) {
        stamp(heap, obj, IB_CLOSED_KEY, Value::Bool(true))?;
        stamp(heap, obj, IB_WIDTH_KEY, Value::Int(0))?;
        stamp(heap, obj, IB_HEIGHT_KEY, Value::Int(0))?;
    }
    Ok(Value::Undefined)
}

fn n_image_bitmap_width(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let obj = bitmap_of(heap, this)?;
    Ok(Value::Int(
        own_int(heap, obj, IB_WIDTH_KEY).unwrap_or(0) as i32
    ))
}

fn n_image_bitmap_height(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let obj = bitmap_of(heap, this)?;
    Ok(Value::Int(
        own_int(heap, obj, IB_HEIGHT_KEY).unwrap_or(0) as i32
    ))
}

fn n_ib_readonly_set(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn proto_of(heap: &Heap, ctor: Gc<Object>) -> Result<Gc<Object>, NativeError> {
    match heap
        .get_property(ctor, Wtf8::from_str(IB_PROTO_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(err_type("ImageBitmap: context is gone")),
    }
}

fn n_create_image_bitmap(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(global) = this else {
        return Err(err_type("createImageBitmap: Illegal invocation"));
    };
    let ctx_value = heap
        .get_property(global, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
        .ok_or_else(|| err_type("createImageBitmap: Illegal invocation"))?;
    let Value::Int(ctx_i) = ctx_value else {
        return Err(err_type("createImageBitmap: Illegal invocation"));
    };
    let ctx = ContextId(ctx_i as u32);
    let source = args
        .first()
        .copied()
        .ok_or_else(|| err_type("Failed to execute 'createImageBitmap' on 'Window': 1 argument required, but only 0 present."))?;
    let options = args.get(1).copied().unwrap_or(Value::Undefined);
    let bytes = match crate::bindings_blob::fetch_body_bytes_of(heap, source) {
        Some(body) => {
            let (bytes, _) = body?;
            bytes
        }
        None => {
            // An already-created bitmap is also a legal source in Chrome.
            let source_is_bitmap = match source {
                Value::Object(o) => heap.get_property(o, Wtf8::from_str(IB_CTX_KEY)).is_some(),
                _ => false,
            };
            if source_is_bitmap {
                return clone_bitmap(heap, global, source, ctx);
            }
            return Err(err_type(
                "createImageBitmap: source must be a Blob or ImageBitmap",
            ));
        }
    };
    let decoded = decode_image(&bytes)
        .map_err(|_| err_type("createImageBitmap: the source image could not be decoded"))?;
    let sw = decoded.width;
    let sh = decoded.height;
    let dw = opt_dim(heap, options, "resizeWidth")?.unwrap_or(sw);
    let dh = opt_dim(heap, options, "resizeHeight")?.unwrap_or(sh);
    opt_enum(
        heap,
        options,
        "resizeQuality",
        &["low", "medium", "high", "pixelated"],
    )?;
    opt_enum(
        heap,
        options,
        "imageOrientation",
        &["none", "flipY", "from-image"],
    )?;
    opt_enum(
        heap,
        options,
        "premultiplyAlpha",
        &["none", "premultiply", "default"],
    )?;
    opt_enum(heap, options, "colorSpaceConversion", &["none", "default"])?;
    make_bitmap(heap, global, ctx, dw.max(1), dh.max(1))
}

fn clone_bitmap(
    heap: &mut Heap,
    global: Gc<Object>,
    source: Value,
    ctx: ContextId,
) -> Result<Value, NativeError> {
    let obj = bitmap_of(heap, source)?;
    if own_bool(heap, obj, IB_CLOSED_KEY) {
        return Err(err_type("createImageBitmap: the source bitmap is closed"));
    }
    let w = own_int(heap, obj, IB_WIDTH_KEY).unwrap_or(0).max(1);
    let h = own_int(heap, obj, IB_HEIGHT_KEY).unwrap_or(0).max(1);
    make_bitmap(heap, global, ctx, w, h)
}

fn make_bitmap(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    width: u32,
    height: u32,
) -> Result<Value, NativeError> {
    let ctor = heap
        .get_property(global, Wtf8::from_str("ImageBitmap"))
        .map(|p| p.value)
        .and_then(|v| match v {
            Value::Object(o) => Some(o),
            _ => None,
        })
        .ok_or_else(|| err_type("ImageBitmap: context is gone"))?;
    let proto = proto_of(heap, ctor)?;
    let obj = alloc_ordinary(heap)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.set_prototype(obj, Value::Object(proto));
        stamp(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        stamp(heap, obj, IB_CTX_KEY, Value::Int(ctx.0 as i32))?;
        stamp(heap, obj, IB_WIDTH_KEY, Value::Int(width as i32))?;
        stamp(heap, obj, IB_HEIGHT_KEY, Value::Int(height as i32))?;
        stamp(heap, obj, IB_CLOSED_KEY, Value::Bool(false))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

/// Install the `ImageBitmap` constructor and `window.createImageBitmap`.
pub fn install_image_bitmap(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let proto = alloc_ordinary(heap)?;
    let ctor = new_native_function(heap, "ImageBitmap", n_image_bitmap_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    heap.mark_native_constructor(n_image_bitmap_ctor);
    with_temp_root(heap, Value::Object(proto), |heap| {
        define_to_string_tag(heap, proto, "ImageBitmap").map_err(|_| ApiError::OutOfMemory)?;
        let wg = Value::Object(
            new_native_function(heap, "get width", n_image_bitmap_width, 0)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        let ws = Value::Object(
            new_native_function(heap, "set width", n_ib_readonly_set, 1)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        heap.define_accessor_str(proto, "width", AccessorProp::new(wg, ws))?;
        let hg = Value::Object(
            new_native_function(heap, "get height", n_image_bitmap_height, 0)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        let hs = Value::Object(
            new_native_function(heap, "set height", n_ib_readonly_set, 1)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        heap.define_accessor_str(proto, "height", AccessorProp::new(hg, hs))?;
        let close = Value::Object(
            new_native_function(heap, "close", n_image_bitmap_close, 0)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        stamp(heap, ctor, IB_PROTO_KEY, Value::Object(proto))?;
        stamp(heap, ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
        heap.define_property_str(
            ctor,
            "prototype",
            Property {
                value: Value::Object(proto),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )?;
        heap.define_property_str(
            proto,
            "close",
            Property {
                value: close,
                writable: true,
                enumerable: true,
                configurable: true,
            },
        )?;
        heap.define_property_str(
            global,
            "ImageBitmap",
            Property {
                value: Value::Object(ctor),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )?;
        let create = Value::Object(
            new_native_function(heap, "createImageBitmap", n_create_image_bitmap, 1)
                .map_err(|_| ApiError::OutOfMemory)?,
        );
        heap.define_property_str(
            global,
            "createImageBitmap",
            Property {
                value: create,
                writable: true,
                enumerable: true,
                configurable: true,
            },
        )?;
        Ok::<(), ApiError>(())
    })
}

/// No per-context state is kept in Rust tables; this is a no-op hook.
pub fn remove_image_bitmap_context(_ctx: ContextId) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::remove_context;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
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
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object")
        };
        install_image_bitmap(vm.heap_mut(), g, ctx).expect("install image bitmap");
        Fx { vm, doc, ctx }
    }

    fn snap_str(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string, got {other:?}"),
        }
    }

    fn snap_bool(fx: &mut Fx, src: &str) -> bool {
        matches!(fx.vm.eval(src).expect("eval"), Value::Bool(true))
    }

    fn eval_err(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Err(e) => format!("{e:?}"),
            Ok(v) => panic!("expected error, got {v:?}"),
        }
    }

    const GIF: &[u8] = &[
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xff, 0xff, 0xff, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3b,
    ];

    fn gif_script() -> String {
        let bytes = GIF
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "var bytes = new Uint8Array([{bytes}]); var blob = new Blob([bytes], {{type:'image/gif'}});"
        )
    }

    #[test]
    fn surface_shapes_match_chrome() {
        let mut fx = setup();
        assert_eq!(
            snap_str(
                &mut fx,
                "[typeof ImageBitmap, ImageBitmap.name, ImageBitmap.length, createImageBitmap.name, createImageBitmap.length].join(',')"
            ),
            "function,ImageBitmap,0,createImageBitmap,1"
        );
        assert_eq!(
            snap_str(
                &mut fx,
                "Object.prototype.toString.call(ImageBitmap.prototype)"
            ),
            "[object ImageBitmap]"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn decode_gif_from_blob() {
        let mut fx = setup();
        let src = format!(
            "{} var ib = createImageBitmap(blob); [ib.width, ib.height, ib instanceof ImageBitmap].join(',')",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "1,1,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn resize_options_are_honored() {
        let mut fx = setup();
        let src = format!(
            "{} var ib = createImageBitmap(blob, {{resizeWidth: 2, resizeHeight: 3}}); [ib.width, ib.height].join(',')",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "2,3");
        remove_context(fx.ctx);
    }

    #[test]
    fn close_zeroes_dimensions_and_is_idempotent() {
        let mut fx = setup();
        let src = format!(
            "{} var ib = createImageBitmap(blob); ib.close(); ib.close(); [ib.width, ib.height].join(',')",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "0,0");
        remove_context(fx.ctx);
    }

    #[test]
    fn bad_source_throws_type_error() {
        let mut fx = setup();
        let err = eval_err(&mut fx, "createImageBitmap(1)");
        assert!(err.contains("TypeError"), "{err}");
        remove_context(fx.ctx);
    }

    #[test]
    fn bad_enum_throws_type_error() {
        let mut fx = setup();
        let src = format!(
            "{} (()=>{{try{{createImageBitmap(blob,{{resizeQuality:'bogus'}}); return 'no';}}catch(e){{return e.name;}}}})()",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "TypeError");
        remove_context(fx.ctx);
    }

    #[test]
    fn constructor_is_illegal() {
        let mut fx = setup();
        let src = "(()=>{try{new ImageBitmap(); return 'no';}catch(e){return e.name;}})()";
        assert_eq!(snap_str(&mut fx, src), "TypeError");
        assert!(snap_bool(&mut fx, "typeof ImageBitmap === 'function'"));
        remove_context(fx.ctx);
    }

    #[test]
    fn bitmap_source_is_cloned() {
        let mut fx = setup();
        let src = format!(
            "{} var ib = createImageBitmap(blob); var ib2 = createImageBitmap(ib); [ib2.width, ib2.height, ib2 !== ib, ib2 instanceof ImageBitmap].join(',')",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "1,1,true,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn unreadable_blob_is_rejected() {
        let mut fx = setup();
        let src = "var b = new Blob([new Uint8Array([1,2,3])]); (()=>{try{createImageBitmap(b); return 'no';}catch(e){return e.name;}})()";
        assert_eq!(snap_str(&mut fx, src), "TypeError");
        remove_context(fx.ctx);
    }

    #[test]
    fn resize_width_only_preserves_height() {
        let mut fx = setup();
        let src = format!(
            "{} var ib = createImageBitmap(blob, {{resizeWidth: 5}}); [ib.width, ib.height].join(',')",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "5,1");
        remove_context(fx.ctx);
    }

    #[test]
    fn negative_resize_dimension_throws() {
        let mut fx = setup();
        let src = format!(
            "{} (()=>{{try{{createImageBitmap(blob,{{resizeHeight:-1}}); return 'no';}}catch(e){{return e.name;}}}})()",
            gif_script()
        );
        assert_eq!(snap_str(&mut fx, &src), "TypeError");
        remove_context(fx.ctx);
    }
}
