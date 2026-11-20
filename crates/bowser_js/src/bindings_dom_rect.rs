//! `DOMRectReadOnly` and `DOMRect` for page VMs.
//!
//! The geometry is stored in four hidden numeric slots on an ordinary
//! object. `x`, `y`, `width` and `height` are prototype accessors, so a
//! forged receiver throws `TypeError` instead of silently reading zeroes;
//! the four derived edges are always computed from the current slots.
//!
//! `DOMRect.prototype` chains from `DOMRectReadOnly.prototype`, mirroring
//! the platform interface inheritance. Both constructors mint their own
//! instance from `new.target.prototype`, so subclassing and
//! `Reflect.construct` keep honest prototypes.
//!
//! Deliberate v1 boundaries:
//! * `DOMRect.fromRect()` accepts an object dictionary; `null`/`undefined`
//!   (including an omitted argument) produce an all-zero rect, matching
//!   Chrome. Primitive arguments throw `TypeError`.
//! * `fromRect()` resolves the prototype from its receiver. Chrome always
//!   uses `DOMRect.prototype`; subclass calls are the documented v1
//!   divergence (ordinary calls and `DOMRectReadOnly.fromRect` agree).
//! * `toJSON()` builds a fresh ordinary object with the eight fields.
//! * No `DOMQuad` or `DOMMatrix`; this module is deliberately limited to
//!   the two rectangle interfaces.
//!
//! # Wiring
//!
//! `install_dom_rect(heap, global, ctx)` belongs in
//! `install_web_apis_inner`. There is no host table, timer or teardown.

use crate::bindings::{ApiError, ContextId, def_accessor, def_native, err_type};
use crate::builtin_object_array::spec_get;
use crate::builtin_reflect_proxy::{js_num, new_native_constructor};
use crate::gc::{AllocError, Gc, Heap, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::vm::active_new_target;
use crate::wtf8::Wtf8;

/// Hidden geometry slots. Their presence is also the instance brand.
const X_KEY: &str = "\u{0}bowser:domrect:x";
const Y_KEY: &str = "\u{0}bowser:domrect:y";
const WIDTH_KEY: &str = "\u{0}bowser:domrect:width";
const HEIGHT_KEY: &str = "\u{0}bowser:domrect:height";

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl Rect {
    fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        }
    }

    fn field(self, key: &str) -> f64 {
        match key {
            "x" => self.x,
            "y" => self.y,
            "width" => self.width,
            "height" => self.height,
            "top" => {
                if self.height.is_nan() {
                    f64::NAN
                } else if self.height >= 0.0 {
                    self.y
                } else {
                    self.y + self.height
                }
            }
            "bottom" => {
                if self.height.is_nan() {
                    f64::NAN
                } else if self.height >= 0.0 {
                    self.y + self.height
                } else {
                    self.y
                }
            }
            "left" => {
                if self.width.is_nan() {
                    f64::NAN
                } else if self.width >= 0.0 {
                    self.x
                } else {
                    self.x + self.width
                }
            }
            "right" => {
                if self.width.is_nan() {
                    f64::NAN
                } else if self.width >= 0.0 {
                    self.x + self.width
                } else {
                    self.x
                }
            }
            _ => 0.0,
        }
    }
}

/// Read one stored `f64`. Values are written only by this module, as
/// `Value::Int` or `Value::Float`, so a page cannot forge a non-number
/// slot without using the hidden NUL key directly.
fn slot_as_f64(heap: &Heap, obj: Gc<Object>, key: &str) -> f64 {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Int(n)) => n as f64,
        Some(Value::Float(n)) => n,
        _ => 0.0,
    }
}

fn rect_of(heap: &Heap, obj: Gc<Object>) -> Rect {
    Rect {
        x: slot_as_f64(heap, obj, X_KEY),
        y: slot_as_f64(heap, obj, Y_KEY),
        width: slot_as_f64(heap, obj, WIDTH_KEY),
        height: slot_as_f64(heap, obj, HEIGHT_KEY),
    }
}

fn branded(heap: &Heap, this: Value) -> Result<Gc<Object>, NativeError> {
    if let Value::Object(obj) = this
        && heap.get_property(obj, Wtf8::from_str(X_KEY)).is_some()
    {
        return Ok(obj);
    }
    Err(err_type("get x: Illegal invocation"))
}

fn write_slots(heap: &mut Heap, obj: Gc<Object>, rect: Rect) -> Result<(), NativeError> {
    for (key, value) in [
        (X_KEY, rect.x),
        (Y_KEY, rect.y),
        (WIDTH_KEY, rect.width),
        (HEIGHT_KEY, rect.height),
    ] {
        heap.define_property_str(obj, key, Property::data(js_num(value)))?;
    }
    Ok(())
}

/// Base prototype for `Reflect.construct` with no usable `new.target`.
fn fallback_proto(heap: &Heap) -> Value {
    heap.object_prototype
        .map(Value::Object)
        .unwrap_or(Value::Null)
}

fn constructor_proto(heap: &Heap) -> Value {
    if let Some(Value::Object(target)) = active_new_target()
        && let Some(p) = heap.get_property(target, Wtf8::from_str("prototype"))
        && matches!(p.value, Value::Object(_))
    {
        return p.value;
    }
    fallback_proto(heap)
}

use crate::builtin_object_array::to_number;

fn rect_from_args(_heap: &mut Heap, args: &[Value]) -> Result<Rect, NativeError> {
    let mut out = Rect::zero();
    for (index, (target, _key)) in [
        (&mut out.x, X_KEY),
        (&mut out.y, Y_KEY),
        (&mut out.width, WIDTH_KEY),
        (&mut out.height, HEIGHT_KEY),
    ]
    .into_iter()
    .enumerate()
    {
        if let Some(value) = args.get(index)
            && !value.is_undefined()
        {
            *target = to_number(*value)?;
        }
    }
    Ok(out)
}

fn rect_from_dict(heap: &mut Heap, dict: Gc<Object>) -> Result<Rect, NativeError> {
    let mut out = Rect::zero();
    for (key, target) in [
        ("x", &mut out.x),
        ("y", &mut out.y),
        ("width", &mut out.width),
        ("height", &mut out.height),
    ] {
        let value = spec_get(heap, dict, Wtf8::from_str(key))?;
        if !value.is_undefined() {
            *target = to_number(value)?;
        }
    }
    Ok(out)
}

fn construct_with_proto(
    heap: &mut Heap,
    rect: Rect,
    proto: Value,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    let root = heap.protect(Value::Object(obj));
    let built = {
        heap.set_prototype(obj, proto);
        write_slots(heap, obj, rect)
    };
    heap.release_temp(root);
    built?;
    Ok(obj)
}

fn construct(heap: &mut Heap, args: &[Value]) -> Result<Gc<Object>, NativeError> {
    if active_new_target().is_none() {
        return Err(err_type(
            "Failed to construct 'DOMRect': Please use the 'new' operator",
        ));
    }
    let rect = rect_from_args(heap, args)?;
    let proto = constructor_proto(heap);
    construct_with_proto(heap, rect, proto)
}

fn n_readonly_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    construct(heap, args).map(Value::Object)
}

fn n_mutable_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    construct(heap, args).map(Value::Object)
}

fn from_rect_proto(heap: &Heap, this: Value) -> Value {
    if let Value::Object(ctor) = this
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && matches!(p.value, Value::Object(_))
    {
        return p.value;
    }
    fallback_proto(heap)
}

fn n_from_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let rect = match args.first().copied() {
        None | Some(Value::Null) | Some(Value::Undefined) => Rect::zero(),
        Some(Value::Object(dict)) => rect_from_dict(heap, dict)?,
        Some(_) => return Err(err_type("DOMRect.fromRect: dictionary argument required")),
    };
    let proto = from_rect_proto(heap, this);
    construct_with_proto(heap, rect, proto).map(Value::Object)
}

macro_rules! rect_getter {
    ($name:ident, $field:literal) => {
        fn $name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
            let obj = branded(heap, this)?;
            Ok(js_num(rect_of(heap, obj).field($field)))
        }
    };
}

macro_rules! rect_setter {
    ($name:ident, $slot:expr) => {
        fn $name(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let obj = branded(heap, this)?;
            let value = args
                .first()
                .copied()
                .map(to_number)
                .transpose()?
                .unwrap_or(f64::NAN);
            heap.define_property_str(obj, $slot, Property::data(js_num(value)))?;
            Ok(Value::Undefined)
        }
    };
}

rect_getter!(n_x_get, "x");
rect_getter!(n_y_get, "y");
rect_getter!(n_width_get, "width");
rect_getter!(n_height_get, "height");
rect_getter!(n_top_get, "top");
rect_getter!(n_right_get, "right");
rect_getter!(n_bottom_get, "bottom");
rect_getter!(n_left_get, "left");

rect_setter!(n_x_set, X_KEY);
rect_setter!(n_y_set, Y_KEY);
rect_setter!(n_width_set, WIDTH_KEY);
rect_setter!(n_height_set, HEIGHT_KEY);

fn n_to_json(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let obj = branded(heap, this)?;
    let rect = rect_of(heap, obj);
    let out = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    let root = heap.protect(Value::Object(out));
    let built: Result<(), NativeError> = {
        for field in [
            "x", "y", "width", "height", "top", "right", "bottom", "left",
        ] {
            heap.define_property_str(out, field, Property::data(js_num(rect.field(field))))?;
        }
        Ok(())
    };
    heap.release_temp(root);
    built?;
    Ok(Value::Object(out))
}

fn noop_setter(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn define_tag(heap: &mut Heap, proto: Gc<Object>, name: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let value = heap.alloc_str(name)?;
    heap.define_property_key(
        proto,
        crate::gc::PropKey::Symbol(sym),
        Property {
            value: Value::Str(value),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

fn build_readonly_proto(heap: &mut Heap, proto: Gc<Object>) -> Result<(), AllocError> {
    if let Some(parent) = heap.object_prototype {
        heap.set_prototype(proto, Value::Object(parent));
    }
    for (name, getter) in [
        (
            "x",
            n_x_get as fn(&mut Heap, Value, &[Value]) -> Result<Value, NativeError>,
        ),
        ("y", n_y_get),
        ("width", n_width_get),
        ("height", n_height_get),
        ("top", n_top_get),
        ("right", n_right_get),
        ("bottom", n_bottom_get),
        ("left", n_left_get),
    ] {
        def_accessor(heap, proto, name, getter, noop_setter)?;
    }
    def_native(heap, proto, "toJSON", n_to_json)?;
    define_tag(heap, proto, "DOMRectReadOnly")
}

fn build_mutable_proto(
    heap: &mut Heap,
    proto: Gc<Object>,
    parent: Gc<Object>,
) -> Result<(), AllocError> {
    heap.set_prototype(proto, Value::Object(parent));
    for (name, getter, setter) in [
        (
            "x",
            n_x_get as fn(&mut Heap, Value, &[Value]) -> Result<Value, NativeError>,
            n_x_set as fn(&mut Heap, Value, &[Value]) -> Result<Value, NativeError>,
        ),
        ("y", n_y_get, n_y_set),
        ("width", n_width_get, n_width_set),
        ("height", n_height_get, n_height_set),
    ] {
        def_accessor(heap, proto, name, getter, setter)?;
    }
    define_tag(heap, proto, "DOMRect")
}

/// Web IDL constructor `prototype` properties are locked data properties.
fn locked_prototype(proto: Gc<Object>) -> Property {
    Property {
        value: Value::Object(proto),
        writable: false,
        enumerable: false,
        configurable: false,
    }
}

fn define_global(
    heap: &mut Heap,
    global: Gc<Object>,
    name: &str,
    ctor: Gc<Object>,
) -> Result<(), AllocError> {
    heap.define_property_str(
        global,
        name,
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Install both rectangle interfaces on a page global.
pub fn install_dom_rect(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    // Web IDL constructors with four optional arguments still report length 0.
    let readonly_ctor = new_native_constructor(heap, "DOMRectReadOnly", n_readonly_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    let ctor = new_native_constructor(heap, "DOMRect", n_mutable_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    let readonly_proto = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(ApiError::from)?;
    let proto = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(ApiError::from)?;
    let r0 = heap.protect(Value::Object(readonly_ctor));
    let r1 = heap.protect(Value::Object(ctor));
    let r2 = heap.protect(Value::Object(readonly_proto));
    let r3 = heap.protect(Value::Object(proto));
    let built: Result<(), AllocError> = {
        build_readonly_proto(heap, readonly_proto)?;
        build_mutable_proto(heap, proto, readonly_proto)?;
        heap.define_property_str(readonly_ctor, "prototype", locked_prototype(readonly_proto))?;
        heap.define_property_str(ctor, "prototype", locked_prototype(proto))?;
        def_native(heap, readonly_ctor, "fromRect", n_from_rect)?;
        def_native(heap, ctor, "fromRect", n_from_rect)?;
        define_global(heap, global, "DOMRectReadOnly", readonly_ctor)?;
        define_global(heap, global, "DOMRect", ctor)?;
        Ok(())
    };
    heap.release_temp(r0);
    heap.release_temp(r1);
    heap.release_temp(r2);
    heap.release_temp(r3);
    built.map_err(ApiError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: crate::vm::Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
    }

    fn setup() -> Fx {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install web apis"),
        );
        let Value::Object(global) = vm.eval("globalThis").expect("globalThis") else {
            panic!("globalThis is not an object");
        };
        install_dom_rect(vm.heap_mut(), global, ctx).expect("install DOMRect");
        Fx { vm, doc }
    }

    fn log(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string for {src:?}, got {v:?}"),
        }
    }

    fn err(fx: &mut Fx, src: &str) -> String {
        fx.vm
            .eval(src)
            .expect_err(&format!("{src} must throw"))
            .to_string()
    }

    #[test]
    fn constructor_shape_and_interface_inheritance() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "[typeof DOMRect, DOMRect.length, DOMRect.name, \
                  typeof DOMRectReadOnly, DOMRectReadOnly.length, DOMRectReadOnly.name, \
                  DOMRect.prototype instanceof DOMRectReadOnly, \
                  new DOMRect() instanceof DOMRectReadOnly].join(',');"
            ),
            "function,0,DOMRect,function,0,DOMRectReadOnly,true,true"
        );
    }

    #[test]
    fn defaults_and_derived_edges() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRect(1, 2, 10, 20); \
                 [r.x, r.y, r.width, r.height, r.top, r.right, r.bottom, r.left].join(',');"
            ),
            "1,2,10,20,2,11,22,1"
        );
    }

    #[test]
    fn negative_extents_swap_the_edges() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRect(5, 7, -4, -6); \
                 [r.top, r.right, r.bottom, r.left].join(',');"
            ),
            "1,5,7,1"
        );
    }

    #[test]
    fn mutable_setters_update_derived_edges() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRect(); r.x = 3; r.y = 4; r.width = 5; r.height = 6; \
                 [r.x, r.y, r.right, r.bottom].join(',');"
            ),
            "3,4,8,10"
        );
    }

    #[test]
    fn readonly_setters_do_not_mutate() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRectReadOnly(1, 2, 3, 4); \
                 r.x = 99; r.width = 99; [r.x, r.width].join(',');"
            ),
            "1,3"
        );
    }

    #[test]
    fn from_rect_reads_a_dictionary() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = DOMRect.fromRect({x: 1, y: 2, width: 3, height: 4}); \
                 [r.x, r.y, r.width, r.height, r.right].join(',') + '|' + \
                 String(r instanceof DOMRect);"
            ),
            "1,2,3,4,4|true"
        );
    }

    #[test]
    fn from_rect_honours_the_receiver_prototype() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "class MyRect extends DOMRect {}; \
                 var r = DOMRect.fromRect.call(MyRect, {x: 1}); \
                 [String(r instanceof MyRect), r.x, r.y].join(',');"
            ),
            "true,1,0"
        );
    }

    #[test]
    fn json_and_string_tag() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRect(1, 2, 3, 4); \
                 Object.keys(r.toJSON()).join(',') + '|' + \
                 r.toJSON().bottom + '|' + Object.prototype.toString.call(r) + '|' + \
                 Object.prototype.toString.call(new DOMRectReadOnly());"
            ),
            "x,y,width,height,top,right,bottom,left|6|[object DOMRect]|[object DOMRectReadOnly]"
        );
    }

    #[test]
    fn plain_calls_and_forged_receivers_throw() {
        let mut fx = setup();
        assert!(err(&mut fx, "DOMRect(1, 2, 3, 4);").contains("TypeError"));
        assert!(err(&mut fx, "DOMRect.fromRect(42);").contains("TypeError"));
        assert_eq!(
            log(
                &mut fx,
                "[DOMRect.fromRect().width, DOMRect.fromRect(null).height,                  String(DOMRect.fromRect(undefined) instanceof DOMRect)].join(',');"
            ),
            "0,0,true"
        );
        assert!(
            err(
                &mut fx,
                "Object.getOwnPropertyDescriptor(DOMRect.prototype, 'x').get.call({});"
            )
            .contains("TypeError")
        );
    }

    #[test]
    fn reflect_construct_honours_new_target() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "function F() {}; \
                 F.prototype = Object.create(DOMRect.prototype); \
                 var r = Reflect.construct(DOMRect, [1, 2, 3, 4], F); \
                 [String(r instanceof F), String(r instanceof DOMRect), r.right].join(',');"
            ),
            "true,true,4"
        );
    }

    #[test]
    fn constructor_arguments_are_coerced_to_numbers() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var r = new DOMRect('2', true, null, '6'); \
                 [r.x, r.y, r.width, r.height].join(',');"
            ),
            "2,1,0,6"
        );
    }
}
