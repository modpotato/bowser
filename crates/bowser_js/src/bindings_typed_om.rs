//! CSS Typed OM on the realm's `CSS` namespace object.
//!
//! `bowser_css::typed_om` is the pure-logic core (tokenizer + value parser
//! driven, no DOM); this module is its page-facing shape:
//!
//! * `CSS.CSSUnitValue` — `new CSSUnitValue(value, unit)`, read-only
//!   `value`/`unit`, `to(unit)`, `type()`, `toString()`.
//! * `CSS.CSSKeywordValue` — `new CSSKeywordValue(text)`, read-only `value`,
//!   `toString()`.
//! * `CSS.CSSUnparsedValue` — `new CSSUnparsedValue(cssText)` (v1 shape:
//!   takes the raw text, not a token list), read-only `cssText`,
//!   `toString()`.
//! * `CSS.CSSStyleValue.parse(property, cssText)` — the spec entry point;
//!   returns one of the three kinds above.
//! * `CSS.CSSNumericValue.parse(cssText)` — the numeric-only entry point.
//!
//! # No duplicated math
//!
//! Every parse and every conversion is the core's:
//! [`typed_om::parse`] (which funnels through the crate's tokenizer and the
//! same declaration validation `CSS.supports` uses), `CssUnitValue::to`
//! (exact rational factors), and each kind's `to_css_string`, so a typed
//! value and the cascade can never disagree about what a value means.
//!
//! # State
//!
//! Instances keep *all* their state in hidden slots on the object itself
//! ([`BRAND_KEY`], [`UNIT_VALUE_KEY`], [`UNIT_UNIT_KEY`], [`KEYWORD_KEY`],
//! [`UNPARSED_KEY`]) — no per-instance Rust bookkeeping. The only Rust
//! table is [`PROTOS`], one entry per installed context (the same shape as
//! `bindings_xml`'s `XML_PROTOS`), dropped by [`remove_typed_om_context`].
//! The prototypes stay reachable through `CSS.<Class>.prototype`, so the
//! borrowed handles cannot dangle.
//!
//! # Divergences from Chromium 141
//!
//! * Only the core's three value kinds exist. `CSSNumericArray`,
//!   `CSSMathSum`, `CSSVariableReferenceValue`, `CSSNumericValue.type()`
//!   dictionaries and the arithmetic operators (`add`/`sub`/`mul`/`div`,
//!   `toSum`) are absent, so a multi-component value (`margin: 1px 2px`)
//!   or a math function (`calc(1px + 2px)`) is a `CSSUnparsedValue` whose
//!   text survives intact — Chrome returns structured numeric values.
//! * `CSSNumericValue.parse(text)` has no property to validate against, so
//!   it probes a fixed ladder of properties ([`NUMERIC_PROBES`]: length,
//!   time, angle, then `color` for the unparsed fallback) and reports:
//!   a `CSSUnitValue` when a probe yields a unit, a `CSSUnparsedValue` when
//!   a probe parses it as something else, and `null` when no probe parses
//!   it at all. Chrome throws a `SyntaxError` for the `null` case and
//!   returns a `CSSMathSum` for math. `null` is the deliberate v1 choice:
//!   it keeps the common `if (v)` guard working without a throw.
//! * A CSS-wide keyword (`inherit`, `initial`, …) parses to a
//!   `CSSKeywordValue`; Chrome reports an unparsed value there. Both are
//!   inert strings.
//! * `CSSUnitValue.to()` and `CSSNumericValue.parse()` conversions into or
//!   out of a relative length (`em`, `vw`, …) throw a `TypeError` rather
//!   than inventing a font/viewport factor — same refusal as the core, with
//!   the DOM exception *name* ("NotSupportedError") folded into the
//!   message instead of the error's class. The engine has no
//!   `DOMException`, so the closest matching `Error` subclass is used
//!   everywhere (`SyntaxError` for the core's syntax failures, `TypeError`
//!   otherwise) and messages drop the core's `Name: ` prefix so they read
//!   like Chrome's — except the `NotSupportedError` case above, where the
//!   name is the only thing that distinguishes it.
//! * The value constructors resolve their realm from `new.target`, so a
//!   subclass construction fails closed with a `TypeError` (the subclass
//!   constructor carries no realm stamp) — the same rule the `Event` /
//!   `KeyboardEvent` islands follow. A plain `CSSUnitValue(1, 'px')` call
//!   (no `new`) resolves through the sole installed context and therefore
//!   *succeeds* where Chrome throws "requires 'new'": a browser-parity
//!   divergence, not a safety one, since the result is a normal instance.
//!   `CSSStyleValue` / `CSSNumericValue` are interface objects:
//!   `new CSSStyleValue()` throws `TypeError`.
//! * `new CSSKeywordValue('')` is a `TypeError` (Chrome's WebIDL keyword
//!   conversion), while `CSSStyleValue.parse` reports the same empty text
//!   as a `SyntaxError` — two different spec paths, both honoured. An
//!   unknown unit string (`new CSSUnitValue(1, 'furlong')`) is a
//!   `TypeError`, again Chrome's class, even though the core reports a
//!   syntax failure for it internally.
//! * A *detached* static call (`var p = CSSStyleValue.parse; p(…)`) has no
//!   receiver to read the realm from; it resolves only while exactly one
//!   typed-OM context is installed in the process, otherwise it throws
//!   `TypeError`. Method-style calls always work.
//! * The class chain is the spec's for `instanceof`: `CSSUnitValue` chains
//!   through `CSSNumericValue` to `CSSStyleValue`, and the keyword/unparsed
//!   kinds chain straight to `CSSStyleValue`. `CSSNumericValue`'s own
//!   prototype carries only `parse`'s interface (no `add`/`sub`/… — see the
//!   missing-arithmetic bullet above).
//! * `CSSUnparsedValue` takes an authored CSS text string instead of a
//!   `CSSUnparsedSegment` sequence; `CSSUnparsedValue.prototype.length`,
//!   indexing and the `CSSVariableReferenceValue` bridge are absent.
//! * `CSS.px()` / `CSS.number()` / the other unit shorthands are not
//!   installed; `new CSSUnitValue(v, 'px')` is the equivalent.
//!
//! # Wiring
//!
//! `bindings.rs`'s `install_web_apis_inner` calls
//! `install_typed_om(heap, global, ctx)` — after the CSS parse shim has
//! created the namespace object, so `support`/`escape` are kept — and
//! `remove_context` calls `remove_typed_om_context(id)`. No task-runner
//! hook: every native here is synchronous.

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_css::typed_om::{
    self, CssKeywordValue, CssStyleValue, CssUnitValue, CssUnparsedValue, TypedOmError, Unit,
};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, def_accessor, def_native, err_type, with_temp_root,
};
use crate::builtin_object_array::{PrimitiveHint, to_number, to_primitive_with_hint};
use crate::builtin_reflect_proxy::js_num;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// The namespace object's global name (installed by the parse shim and
/// extended — never replaced — here).
const CSS_GLOBAL: &str = "CSS";

/// Hidden `value` slot of a `CSSUnitValue`: a `Float`.
const UNIT_VALUE_KEY: &str = "\u{0}bowser:typed-om:value";
/// Hidden `unit` slot of a `CSSUnitValue`: the unit's spec spelling.
const UNIT_UNIT_KEY: &str = "\u{0}bowser:typed-om:unit";
/// Hidden keyword text of a `CSSKeywordValue`.
const KEYWORD_KEY: &str = "\u{0}bowser:typed-om:keyword";
/// Hidden authored text of a `CSSUnparsedValue`.
const UNPARSED_KEY: &str = "\u{0}bowser:typed-om:css-text";
/// Hidden type brand, so a method called on a foreign object fails closed
/// instead of reading whatever shape happens to be there.
const BRAND_KEY: &str = "\u{0}bowser:typed-om:brand";

const BRAND_UNIT: i32 = 1;
const BRAND_KEYWORD: i32 = 2;
const BRAND_UNPARSED: i32 = 3;

/// Properties `CSSNumericValue.parse` probes, in order: a length/number
/// property, then time, then angle, then an unconstrained one for the
/// unparsed fallback. See the module docs for why there is a ladder at all.
const NUMERIC_PROBES: [&str; 4] = ["width", "transition-duration", "rotate", "color"];

/// One realm's prototypes. Rooted through `CSS.<Class>.prototype` (see the
/// module docs); dropped by [`remove_typed_om_context`].
#[derive(Clone, Copy)]
struct ProtoSet {
    unit: Gc<Object>,
    keyword: Gc<Object>,
    unparsed: Gc<Object>,
}

thread_local! {
    static PROTOS: RefCell<HashMap<u32, ProtoSet>> = RefCell::new(HashMap::new());
}

fn protos_of(ctx: u32) -> Option<ProtoSet> {
    PROTOS.with(|m| m.borrow().get(&ctx).copied())
}

/// The single installed context, when there is exactly one.
fn sole_installed_context() -> Option<u32> {
    PROTOS.with(|m| {
        let m = m.borrow();
        if m.len() == 1 {
            m.keys().next().copied()
        } else {
            None
        }
    })
}

/// Read a stamped context id off an object.
fn ctx_stamp(heap: &Heap, obj: Gc<Object>) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY))?.value {
        Value::Int(i) if i >= 0 => Some(i as u32),
        _ => None,
    }
}

/// Resolve the calling realm.
///
/// Under `new` the realm comes from `new.target` and *only* from there: a
/// subclass's constructor carries no stamp, and silently borrowing the base
/// class's realm would hand back an instance that is not `instanceof` the
/// subclass. A plain call falls back to the receiver's stamp (the interface
/// objects are installed with one, so `CSSStyleValue.parse(…)` resolves),
/// then to the sole installed context when a detached call left no
/// receiver.
fn resolve_ctx(heap: &Heap, this: Value) -> Option<u32> {
    if let Some(Value::Object(nt)) = crate::vm::active_new_target() {
        return ctx_stamp(heap, nt);
    }
    if let Value::Object(obj) = this
        && let Some(ctx) = ctx_stamp(heap, obj)
    {
        return Some(ctx);
    }
    sole_installed_context()
}

/// The calling realm's prototypes, or a closed `TypeError`.
fn protos_for(heap: &Heap, this: Value) -> Result<(u32, ProtoSet), NativeError> {
    let ctx = resolve_ctx(heap, this)
        .ok_or_else(|| err_type("CSS Typed OM: cannot resolve the calling realm"))?;
    let protos = protos_of(ctx).ok_or_else(|| err_type("CSS Typed OM: context is gone"))?;
    Ok((ctx, protos))
}

/// Read the type brand off a receiver.
fn brand_of(heap: &Heap, obj: Gc<Object>) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(BRAND_KEY))?.value {
        Value::Int(i) => Some(i),
        _ => None,
    }
}

/// The engine's `%Object.prototype%`, or `null` on a bare heap.
fn object_proto_value(heap: &Heap) -> Value {
    heap.object_prototype
        .map(Value::Object)
        .unwrap_or(Value::Null)
}

/// Define a locked (non-writable, non-enumerable, non-configurable) data
/// property, holding `value` across the define's own allocations.
fn stamp_locked(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), AllocError> {
    let base = heap.protect(value);
    let r = heap.define_property_str(
        obj,
        name,
        Property {
            value,
            writable: false,
            enumerable: false,
            configurable: false,
        },
    );
    heap.release_temp(base);
    r
}

/// `Symbol.toStringTag` on a prototype (configurable, per the spec).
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

/// Read-only attribute setter: a silent no-op, the codebase-wide convention
/// for read-only attributes (`n_readonly_set` in `bindings.rs`).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// Map the core's error onto the closest engine error class, dropping the
/// core's `Name: ` prefix (see the module docs).
fn from_typed_om(e: TypedOmError) -> NativeError {
    let msg = e.message();
    let body = ["SyntaxError: ", "TypeError: ", "NotSupportedError: "]
        .iter()
        .find_map(|prefix| msg.strip_prefix(*prefix))
        .unwrap_or(&msg)
        .to_string();
    match e {
        // The core's syntax failures are the spec's `SyntaxError`s.
        TypedOmError::UnknownProperty(_) | TypedOmError::InvalidValue { .. } => {
            NativeError::SyntaxError(body)
        }
        // The relative-unit refusal keeps its DOM exception name: it is the
        // only `NotSupportedError` here, and the engine has no `DOMException`
        // to carry it, so the message is the only place it survives.
        TypedOmError::RelativeUnit { .. } => NativeError::TypeError(e.message()),
        // Unit/arithmetic failures are `TypeError`s (WebIDL conversion and
        // `to()` failures).
        TypedOmError::UnknownUnit(_)
        | TypedOmError::NonFiniteValue(_)
        | TypedOmError::CategoryMismatch { .. } => NativeError::TypeError(body),
    }
}

/// The `i`th argument, or `undefined`.
fn arg(args: &[Value], i: usize) -> Value {
    args.get(i).copied().unwrap_or(Value::Undefined)
}

/// WebIDL "N arguments required" failure.
fn arity_error(interface: &str, required: usize, got: usize) -> NativeError {
    err_type(format!(
        "Failed to construct '{interface}': {required} arguments required, but only {got} present"
    ))
}

/// ECMAScript `ToNumber` with object coercion (`@@toPrimitive` /
/// `valueOf` hooks run first). The engine's own `to_number_full` is private
/// to `builtin_reflect_proxy`, so this mirrors it — the same three lines
/// `bindings_dataview` needs.
fn to_number_arg(heap: &mut Heap, v: Value) -> Result<f64, NativeError> {
    match v {
        Value::Object(o) => {
            let prim = to_primitive_with_hint(heap, o, PrimitiveHint::Number)?;
            to_number(prim)
        }
        other => to_number(other),
    }
}
/// Build an instance of `proto` and return it. `stamp` fills the hidden
/// slots; the object is rooted across it because the allocations inside
/// could collect an unreachable object.
fn mint(
    heap: &mut Heap,
    proto: Gc<Object>,
    build: impl FnOnce(&mut Heap, Gc<Object>) -> Result<(), NativeError>,
) -> Result<Value, NativeError> {
    let mut obj = Object::new(ObjectKind::Ordinary);
    obj.prototype = Value::Object(proto);
    let obj = heap.alloc_object(obj)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build(heap, obj)?;
        Ok(Value::Object(obj))
    })
}

/// `CSSUnitValue(value, unit)`.
fn new_unit_value(
    heap: &mut Heap,
    proto: Gc<Object>,
    value: f64,
    unit: Unit,
) -> Result<Value, NativeError> {
    // The core validates and normalizes (`%` → `percent`, NaN/∞ rejected).
    let v = CssUnitValue::new(value, unit).map_err(from_typed_om)?;
    mint(heap, proto, |heap, obj| {
        stamp_locked(heap, obj, BRAND_KEY, Value::Int(BRAND_UNIT))?;
        stamp_locked(heap, obj, UNIT_VALUE_KEY, Value::Float(v.value()))?;
        let unit_str = heap.alloc_str(v.unit().as_str())?;
        stamp_locked(heap, obj, UNIT_UNIT_KEY, Value::Str(unit_str))?;
        Ok(())
    })
}

/// `CSSKeywordValue(text)`.
fn new_keyword_value(heap: &mut Heap, proto: Gc<Object>, text: &str) -> Result<Value, NativeError> {
    if text.trim().is_empty() {
        // Chrome's `new CSSKeywordValue('')` is a TypeError (the WebIDL
        // keyword conversion), where `CSSStyleValue.parse` reports the same
        // empty text as a SyntaxError. Keep both classes honest.
        return Err(err_type(
            "Failed to construct 'CSSKeywordValue': the provided value is not a valid keyword",
        ));
    }
    let v = CssKeywordValue::new(text).map_err(from_typed_om)?;
    mint(heap, proto, |heap, obj| {
        stamp_locked(heap, obj, BRAND_KEY, Value::Int(BRAND_KEYWORD))?;
        let s = heap.alloc_str(v.value())?;
        stamp_locked(heap, obj, KEYWORD_KEY, Value::Str(s))?;
        Ok(())
    })
}

/// `CSSUnparsedValue(cssText)` (see the module docs for the v1 shape).
fn new_unparsed_value(
    heap: &mut Heap,
    proto: Gc<Object>,
    css_text: &str,
) -> Result<Value, NativeError> {
    let v = CssUnparsedValue::new(css_text);
    mint(heap, proto, |heap, obj| {
        stamp_locked(heap, obj, BRAND_KEY, Value::Int(BRAND_UNPARSED))?;
        let s = heap.alloc_str(v.css_text())?;
        stamp_locked(heap, obj, UNPARSED_KEY, Value::Str(s))?;
        Ok(())
    })
}

/// Materialize a core value as the matching page object.
fn wrap_style_value(
    heap: &mut Heap,
    protos: ProtoSet,
    value: &CssStyleValue,
) -> Result<Value, NativeError> {
    match value {
        CssStyleValue::Unit(v) => new_unit_value(heap, protos.unit, v.value(), v.unit()),
        CssStyleValue::Keyword(v) => new_keyword_value(heap, protos.keyword, v.value()),
        CssStyleValue::Unparsed(v) => new_unparsed_value(heap, protos.unparsed, v.css_text()),
    }
}

/// The `CssUnitValue` a receiver carries, or a closed `TypeError`.
fn unit_value_of(heap: &Heap, this: Value) -> Result<CssUnitValue, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("CSSUnitValue: invalid receiver"));
    };
    if brand_of(heap, obj) != Some(BRAND_UNIT) {
        return Err(err_type("CSSUnitValue: invalid receiver"));
    }
    let value = match heap.get_property(obj, Wtf8::from_str(UNIT_VALUE_KEY)) {
        Some(Property {
            value: Value::Float(f),
            ..
        }) => f,
        Some(Property {
            value: Value::Int(i),
            ..
        }) => f64::from(i),
        _ => return Err(err_type("CSSUnitValue: invalid receiver")),
    };
    let unit = match heap.get_property(obj, Wtf8::from_str(UNIT_UNIT_KEY)) {
        Some(Property {
            value: Value::Str(s),
            ..
        }) => Unit::parse(&s.as_wtf8().to_string())
            .ok_or_else(|| err_type("CSSUnitValue: invalid receiver"))?,
        _ => return Err(err_type("CSSUnitValue: invalid receiver")),
    };
    CssUnitValue::new(value, unit).map_err(from_typed_om)
}

/// The keyword text a `CSSKeywordValue` receiver carries.
fn keyword_value_of(heap: &Heap, this: Value) -> Result<String, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("CSSKeywordValue: invalid receiver"));
    };
    if brand_of(heap, obj) != Some(BRAND_KEYWORD) {
        return Err(err_type("CSSKeywordValue: invalid receiver"));
    }
    match heap.get_property(obj, Wtf8::from_str(KEYWORD_KEY)) {
        Some(Property {
            value: Value::Str(s),
            ..
        }) => Ok(s.as_wtf8().to_string()),
        _ => Err(err_type("CSSKeywordValue: invalid receiver")),
    }
}

/// The authored text a `CSSUnparsedValue` receiver carries.
fn unparsed_value_of(heap: &Heap, this: Value) -> Result<String, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("CSSUnparsedValue: invalid receiver"));
    };
    if brand_of(heap, obj) != Some(BRAND_UNPARSED) {
        return Err(err_type("CSSUnparsedValue: invalid receiver"));
    }
    match heap.get_property(obj, Wtf8::from_str(UNPARSED_KEY)) {
        Some(Property {
            value: Value::Str(s),
            ..
        }) => Ok(s.as_wtf8().to_string()),
        _ => Err(err_type("CSSUnparsedValue: invalid receiver")),
    }
}

// -- CSSUnitValue -----------------------------------------------------------

fn n_unit_value_ctor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, protos) = protos_for(heap, this)?;
    if args.len() < 2 {
        return Err(arity_error("CSSUnitValue", 2, args.len()));
    }
    // WebIDL `unrestricted double`: the finiteness check is the core's.
    let value = to_number_arg(heap, args[0])?;
    let unit_text = arg_to_string(heap, args[1])?;
    let unit = Unit::parse(&unit_text)
        .ok_or_else(|| from_typed_om(TypedOmError::UnknownUnit(unit_text)))?;
    new_unit_value(heap, protos.unit, value, unit)
}

fn n_unit_value_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = unit_value_of(heap, this)?;
    // WebIDL `double`: the hidden slot stores the number already; formatting
    // belongs to `toString()` only.
    Ok(js_num(v.value()))
}

fn n_unit_unit_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = unit_value_of(heap, this)?;
    let s = heap.alloc_str(v.unit().as_str())?;
    Ok(Value::Str(s))
}

/// `CSSUnitValue.prototype.to(unit)`.
fn n_unit_to(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let value = unit_value_of(heap, this)?;
    let (_, protos) = protos_for(heap, this)?;
    let unit_text = arg_to_string(heap, arg(args, 0))?;
    let to = Unit::parse(&unit_text)
        .ok_or_else(|| from_typed_om(TypedOmError::UnknownUnit(unit_text)))?;
    let converted = value.to(to).map_err(from_typed_om)?;
    new_unit_value(heap, protos.unit, converted.value(), converted.unit())
}

/// `CSSUnitValue.prototype.type()` (`CSSNumericValue.type()`'s string form).
fn n_unit_type(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = unit_value_of(heap, this)?;
    let s = heap.alloc_str(v.type_name())?;
    Ok(Value::Str(s))
}

fn n_unit_to_string(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = unit_value_of(heap, this)?;
    let s = heap.alloc_str(&v.to_css_string())?;
    Ok(Value::Str(s))
}

// -- CSSKeywordValue --------------------------------------------------------

fn n_keyword_ctor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, protos) = protos_for(heap, this)?;
    if args.is_empty() {
        return Err(arity_error("CSSKeywordValue", 1, 0));
    }
    let text = arg_to_string(heap, args[0])?;
    new_keyword_value(heap, protos.keyword, &text)
}

fn n_keyword_value_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let text = keyword_value_of(heap, this)?;
    let s = heap.alloc_str(&text)?;
    Ok(Value::Str(s))
}

fn n_keyword_to_string(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let text = keyword_value_of(heap, this)?;
    let s = heap.alloc_str(&text)?;
    Ok(Value::Str(s))
}

// -- CSSUnparsedValue -------------------------------------------------------

fn n_unparsed_ctor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, protos) = protos_for(heap, this)?;
    if args.is_empty() {
        return Err(arity_error("CSSUnparsedValue", 1, 0));
    }
    let text = arg_to_string(heap, args[0])?;
    new_unparsed_value(heap, protos.unparsed, &text)
}

fn n_unparsed_text_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let text = unparsed_value_of(heap, this)?;
    let s = heap.alloc_str(&text)?;
    Ok(Value::Str(s))
}

fn n_unparsed_to_string(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let text = unparsed_value_of(heap, this)?;
    let s = heap.alloc_str(&text)?;
    Ok(Value::Str(s))
}
// -- parse entry points -----------------------------------------------------

/// `CSSStyleValue.parse(property, cssText)`.
fn n_style_value_parse(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, protos) = protos_for(heap, this)?;
    if args.len() < 2 {
        return Err(err_type(
            "CSSStyleValue.parse: 2 arguments required, but fewer present",
        ));
    }
    let property = arg_to_string(heap, args[0])?;
    let css_text = arg_to_string(heap, args[1])?;
    let value = typed_om::parse(&property, &css_text).map_err(from_typed_om)?;
    wrap_style_value(heap, protos, &value)
}

/// `CSSNumericValue.parse(cssText)`: probe the property ladder (see the
/// module docs) and report the first hit.
fn n_numeric_value_parse(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let (_, protos) = protos_for(heap, this)?;
    if args.is_empty() {
        return Err(err_type(
            "CSSNumericValue.parse: 1 argument required, but only 0 present",
        ));
    }
    let css_text = arg_to_string(heap, args[0])?;
    for property in NUMERIC_PROBES {
        let Ok(value) = typed_om::parse(property, &css_text) else {
            // The text is not a value for this property; try the next.
            continue;
        };
        // Any probe that parses at all settles the answer: a unit value
        // reports itself, anything else is the unparsed wrapper (the last
        // probe is unconstrained, so this arm is reached for every
        // parseable text).
        return wrap_style_value(heap, protos, &value);
    }
    // Nothing parsed: `null` rather than a throw (documented divergence).
    Ok(Value::Null)
}

// -- install ----------------------------------------------------------------

/// Build one value class: its prototype (chained onto `base`, returned to
/// the caller), the members `fill` defines, and the constructor function
/// (marked as a native constructor) published on the namespace under
/// `name`.
fn install_class(
    heap: &mut Heap,
    css: Gc<Object>,
    name: &str,
    base: Value,
    ctx: ContextId,
    ctor: NativeFn,
    fill: impl FnOnce(&mut Heap, Gc<Object>) -> Result<(), AllocError>,
) -> Result<Gc<Object>, ApiError> {
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.set_prototype(proto, base);
    with_temp_root(
        heap,
        Value::Object(proto),
        |heap| -> Result<Gc<Object>, ApiError> {
            fill(heap, proto)?;
            define_to_string_tag(heap, proto, name)?;
            let ctor_obj =
                new_native_function(heap, name, ctor, 1).map_err(|_| ApiError::OutOfMemory)?;
            with_temp_root(
                heap,
                Value::Object(ctor_obj),
                |heap| -> Result<(), ApiError> {
                    // `prototype` is non-writable/non-enumerable/non-configurable
                    // on every builtin constructor.
                    heap.define_property_str(
                        ctor_obj,
                        "prototype",
                        Property {
                            value: Value::Object(proto),
                            writable: false,
                            enumerable: false,
                            configurable: false,
                        },
                    )?;
                    // Stamp the realm on the constructor too: `def_native`-style
                    // publication below hands page script this exact object, so a
                    // method-style static call (`CSSUnitValue.call(...)`) and the
                    // test harness both resolve the realm from it.
                    stamp_locked(heap, ctor_obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
                    // Publish the object itself (not a second native wrapper for the
                    // same `NativeFn`): page script must reach the one whose
                    // `prototype` link and stamps live here.
                    heap.define_property_str(css, name, Property::data(Value::Object(ctor_obj)))?;
                    Ok(())
                },
            )?;
            // The PROTOTYPE is what the caller wants back: it is the instance
            // [[Prototype]], the `ProtoSet` entry and the `instanceof` target.
            // The constructor is reachable through `css[name].prototype`.
            Ok(proto)
        },
    )
}

/// An interface object: a native function that is *not* a constructor (so
/// `new CSSStyleValue()` throws `TypeError`, as in a browser), with a
/// `prototype` object of its own and the static methods `fill` defines.
fn install_interface(
    heap: &mut Heap,
    css: Gc<Object>,
    name: &str,
    fill: impl FnOnce(&mut Heap, Gc<Object>) -> Result<(), AllocError>,
) -> Result<Gc<Object>, ApiError> {
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.set_prototype(proto, object_proto_value(heap));
    with_temp_root(
        heap,
        Value::Object(proto),
        |heap| -> Result<Gc<Object>, ApiError> {
            define_to_string_tag(heap, proto, name)?;
            // Interface prototype objects are not constructible either; a
            // non-constructor native is the cheapest way to say that.
            let iface = new_native_function(heap, name, n_illegal_ctor, 0)
                .map_err(|_| ApiError::OutOfMemory)?;
            with_temp_root(heap, Value::Object(iface), |heap| -> Result<(), ApiError> {
                heap.define_property_str(
                    iface,
                    "prototype",
                    Property {
                        value: Value::Object(proto),
                        writable: false,
                        enumerable: false,
                        configurable: false,
                    },
                )?;
                fill(heap, iface)?;
                heap.define_property_str(css, name, Property::data(Value::Object(iface)))?;
                Ok(())
            })?;
            Ok(proto)
        },
    )
}

/// Reaching a browser-only interface object's constructor (`new
/// CSSStyleValue()` / `new CSSNumericValue()`).
fn n_illegal_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type("Illegal constructor"))
}

/// Install the Typed OM surface onto the realm's `CSS` namespace object,
/// keeping `CSS.supports` and `CSS.escape` untouched.
pub fn install_typed_om(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    // The namespace object normally exists already: the parse shim creates
    // it (with `supports`) and `install_css_escape` extends it. Create one
    // only for a realm that has none, exactly like `install_css_escape`.
    let css = match heap
        .get_property(global, Wtf8::from_str(CSS_GLOBAL))
        .map(|p| p.value)
    {
        Some(Value::Object(css)) => css,
        _ => {
            let css = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            heap.set_prototype(css, object_proto_value(heap));
            with_temp_root(heap, Value::Object(css), |heap| -> Result<(), ApiError> {
                heap.define_property_str(global, CSS_GLOBAL, Property::data(Value::Object(css)))?;
                Ok(())
            })?;
            css
        }
    };
    with_temp_root(heap, Value::Object(css), |heap| -> Result<(), ApiError> {
        heap.mark_native_constructor(n_unit_value_ctor as NativeFn);
        heap.mark_native_constructor(n_keyword_ctor as NativeFn);
        heap.mark_native_constructor(n_unparsed_ctor as NativeFn);

        // `CSSStyleValue` is the root of the chain and `CSSNumericValue`
        // sits between it and `CSSUnitValue`, so `instanceof` holds for all
        // three kinds exactly as in a browser.
        let style_proto = install_interface(heap, css, "CSSStyleValue", |heap, iface| {
            stamp_locked(heap, iface, CTX_KEY, Value::Int(ctx.0 as i32))?;
            def_native(heap, iface, "parse", n_style_value_parse)
        })?;
        let numeric_proto = install_interface(heap, css, "CSSNumericValue", |heap, iface| {
            stamp_locked(heap, iface, CTX_KEY, Value::Int(ctx.0 as i32))?;
            def_native(heap, iface, "parse", n_numeric_value_parse)
        })?;
        // Re-parent the numeric interface prototype onto the style one.
        heap.set_prototype(numeric_proto, Value::Object(style_proto));

        let unit = install_class(
            heap,
            css,
            "CSSUnitValue",
            Value::Object(numeric_proto),
            ctx,
            n_unit_value_ctor,
            |heap, proto| {
                def_accessor(heap, proto, "value", n_unit_value_get, n_readonly_set)?;
                def_accessor(heap, proto, "unit", n_unit_unit_get, n_readonly_set)?;
                def_native(heap, proto, "to", n_unit_to)?;
                def_native(heap, proto, "type", n_unit_type)?;
                def_native(heap, proto, "toString", n_unit_to_string)
            },
        )?;
        let keyword = install_class(
            heap,
            css,
            "CSSKeywordValue",
            Value::Object(style_proto),
            ctx,
            n_keyword_ctor,
            |heap, proto| {
                def_accessor(heap, proto, "value", n_keyword_value_get, n_readonly_set)?;
                def_native(heap, proto, "toString", n_keyword_to_string)
            },
        )?;
        let unparsed = install_class(
            heap,
            css,
            "CSSUnparsedValue",
            Value::Object(style_proto),
            ctx,
            n_unparsed_ctor,
            |heap, proto| {
                def_accessor(heap, proto, "cssText", n_unparsed_text_get, n_readonly_set)?;
                def_native(heap, proto, "toString", n_unparsed_to_string)
            },
        )?;

        PROTOS.with(|m| {
            m.borrow_mut().insert(
                ctx.0,
                ProtoSet {
                    unit,
                    keyword,
                    unparsed,
                },
            );
        });
        Ok(())
    })
}

/// Drop the realm's prototype table.
pub fn remove_typed_om_context(ctx: ContextId) {
    PROTOS.with(|m| {
        m.borrow_mut().remove(&ctx.0);
    });
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{install_page_web_apis, remove_context};
    use crate::vm::{Vm, set_new_target};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// `true` when `target` appears in `instance`'s prototype chain
    /// (`instanceof`, without needing the constructor object at hand).
    fn has_proto_in_chain(heap: &Heap, instance: Value, target: Gc<Object>) -> bool {
        let Value::Object(start) = instance else {
            return false;
        };
        let mut cur = start;
        for _ in 0..32 {
            match heap.get(cur).prototype {
                Value::Object(p) => {
                    if p == target {
                        return true;
                    }
                    cur = p;
                }
                _ => return false,
            }
        }
        false
    }

    /// Bare-heap fixture with a `CSS` object already carrying `supports`
    /// (the parse shim's shape), so the "patch in place" branch is the one
    /// under test and `supports` is proven to survive.
    struct Bare {
        heap: Heap,
        css: Gc<Object>,
        ctx: ContextId,
    }

    impl Bare {
        fn new() -> Self {
            let mut heap = Heap::new();
            let global = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .expect("alloc global");
            let css = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .expect("alloc css");
            let sentinel = Value::Str(heap.alloc_str("SUPPORTS-SENTINEL").expect("alloc"));
            heap.define_property_str(css, "supports", Property::data(sentinel))
                .expect("define supports");
            heap.define_property_str(global, CSS_GLOBAL, Property::data(Value::Object(css)))
                .expect("define CSS");
            install_typed_om(&mut heap, global, ContextId(1)).expect("install");
            Bare {
                heap,
                css,
                ctx: ContextId(1),
            }
        }

        /// `css.<name>` as an object (a constructor or interface object).
        fn member(&self, name: &str) -> Gc<Object> {
            match self
                .heap
                .get_property(self.css, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no member {name}"))
                .value
            {
                Value::Object(o) => o,
                other => panic!("{name} is not an object: {other:?}"),
            }
        }

        /// `css.<class>.prototype.<name>` where the member is a read-only
        /// ATTRIBUTE: accessor properties live in a separate table from data
        /// properties, so `get_property` cannot see them — `get_accessor`
        /// can, and the getter half is what a page read runs.
        fn getter(&self, class: &str, name: &str) -> NativeFn {
            let ctor = self.member(class);
            let proto = match self
                .heap
                .get_property(ctor, Wtf8::from_str("prototype"))
                .expect("prototype")
                .value
            {
                Value::Object(o) => o,
                other => panic!("{class}.prototype is not an object: {other:?}"),
            };
            let acc = self
                .heap
                .get_accessor(proto, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("{class}.prototype.{name} accessor missing"));
            let Value::Object(f) = acc.get else {
                panic!("{class}.prototype.{name} has no getter")
            };
            match self.heap.get(f).kind {
                ObjectKind::NativeFunction(nf) => nf,
                other => panic!("{class}.prototype.{name} getter is not native: {other:?}"),
            }
        }

        /// `css.<class>.prototype.<name>` as a callable native.
        fn method(&self, class: &str, name: &str) -> NativeFn {
            let ctor = self.member(class);
            let proto = match self
                .heap
                .get_property(ctor, Wtf8::from_str("prototype"))
                .expect("prototype")
                .value
            {
                Value::Object(o) => o,
                other => panic!("{class}.prototype is not an object: {other:?}"),
            };
            let f = match self
                .heap
                .get_property(proto, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("{class}.prototype.{name} missing"))
                .value
            {
                Value::Object(o) => o,
                other => panic!("{class}.prototype.{name} is not an object: {other:?}"),
            };
            match self.heap.get(f).kind {
                ObjectKind::NativeFunction(nf) => nf,
                other => panic!("{class}.prototype.{name} is not native: {other:?}"),
            }
        }

        /// `css.<interface>.<name>` (a STATIC, e.g. `CSSStyleValue.parse`):
        /// statics live on the interface object itself, not on its
        /// interface prototype.
        fn static_method(&self, class: &str, name: &str) -> NativeFn {
            let iface = self.member(class);
            let f = match self
                .heap
                .get_property(iface, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("{class}.{name} missing"))
                .value
            {
                Value::Object(o) => o,
                other => panic!("{class}.{name} is not an object: {other:?}"),
            };
            match self.heap.get(f).kind {
                ObjectKind::NativeFunction(nf) => nf,
                other => panic!("{class}.{name} is not native: {other:?}"),
            }
        }

        fn ctor_fn(&self, class: &str) -> NativeFn {
            match self.heap.get(self.member(class)).kind {
                ObjectKind::NativeFunction(nf) => nf,
                other => panic!("{class} is not native: {other:?}"),
            }
        }

        /// Call `css.<class>` as a constructor.
        fn construct(&mut self, class: &str, args: &[Value]) -> Result<Value, NativeError> {
            let ctor = self.member(class);
            let f = self.ctor_fn(class);
            let prev = set_new_target(Some(Value::Object(ctor)));
            let r = f(&mut self.heap, Value::Undefined, args);
            set_new_target(prev);
            r
        }

        /// Build a `CSSUnitValue` through the constructor.
        fn unit(&mut self, value: f64, unit: &str) -> Value {
            let unit_str = self.heap.alloc_str(unit).expect("alloc");
            self.construct("CSSUnitValue", &[Value::Float(value), Value::Str(unit_str)])
                .expect("CSSUnitValue ctor")
        }

        fn keyword(&mut self, text: &str) -> Value {
            let s = self.heap.alloc_str(text).expect("alloc");
            self.construct("CSSKeywordValue", &[Value::Str(s)])
                .expect("CSSKeywordValue ctor")
        }

        /// Call a native and read the string result.
        fn call_str(&mut self, this: Value, f: NativeFn, args: &[Value]) -> String {
            match f(&mut self.heap, this, args).expect("native call") {
                Value::Str(s) => s.as_wtf8().to_string(),
                other => panic!("expected string, got {other:?}"),
            }
        }

        /// Call a native and read the numeric result (`CSSUnitValue.value`).
        fn call_num(&mut self, this: Value, f: NativeFn, args: &[Value]) -> f64 {
            match f(&mut self.heap, this, args).expect("native call") {
                Value::Int(n) => n as f64,
                Value::Float(n) => n,
                other => panic!("expected number, got {other:?}"),
            }
        }

        /// `CSSStyleValue.parse` as a method-style call on the interface
        /// object (the realm comes from its stamp).
        fn style_parse(&mut self, property: &str, css_text: &str) -> Result<Value, NativeError> {
            let iface = self.member("CSSStyleValue");
            let f = self.static_method("CSSStyleValue", "parse");
            let p = self.heap.alloc_str(property).expect("alloc");
            let v = self.heap.alloc_str(css_text).expect("alloc");
            f(
                &mut self.heap,
                Value::Object(iface),
                &[Value::Str(p), Value::Str(v)],
            )
        }
    }

    impl Drop for Bare {
        fn drop(&mut self) {
            remove_typed_om_context(self.ctx);
        }
    }

    #[test]
    fn install_keeps_the_existing_supports_member() {
        let bare = Bare::new();
        match bare
            .heap
            .get_property(bare.css, Wtf8::from_str("supports"))
            .expect("supports survives")
            .value
        {
            Value::Str(s) => assert_eq!(s.as_wtf8().as_bytes(), b"SUPPORTS-SENTINEL"),
            other => panic!("supports changed: {other:?}"),
        }
        // ...and the typed-OM members sit next to it.
        for name in [
            "CSSStyleValue",
            "CSSNumericValue",
            "CSSUnitValue",
            "CSSKeywordValue",
            "CSSUnparsedValue",
        ] {
            assert!(
                bare.heap
                    .get_property(bare.css, Wtf8::from_str(name))
                    .is_some(),
                "{name} missing"
            );
        }
    }

    #[test]
    fn constructors_have_browser_function_attributes() {
        let bare = Bare::new();
        let ctor = bare.member("CSSUnitValue");
        let name = bare
            .heap
            .get_property(ctor, Wtf8::from_str("name"))
            .expect("name");
        match name.value {
            Value::Str(s) => assert_eq!(s.as_wtf8().as_bytes(), b"CSSUnitValue"),
            other => panic!("bad name {other:?}"),
        }
        assert!(!name.writable && !name.enumerable && name.configurable);
        let proto = bare
            .heap
            .get_property(ctor, Wtf8::from_str("prototype"))
            .expect("prototype");
        assert!(!proto.writable && !proto.enumerable && !proto.configurable);
        // The namespace binding itself is a normal writable property, like
        // the parse shim's `def` (and `install_css_escape`'s).
        let binding = bare
            .heap
            .get_property(bare.css, Wtf8::from_str("CSSUnitValue"))
            .expect("binding");
        assert!(binding.writable && binding.enumerable && binding.configurable);
    }

    #[test]
    fn unit_value_reads_back_value_unit_and_serialization() {
        let mut bare = Bare::new();
        let v = bare.unit(10.0, "px");
        let value_get = bare.getter("CSSUnitValue", "value");
        let unit_get = bare.getter("CSSUnitValue", "unit");
        let to_string = bare.method("CSSUnitValue", "toString");
        let type_fn = bare.method("CSSUnitValue", "type");
        assert_eq!(bare.call_num(v, value_get, &[]), 10.0);
        assert_eq!(bare.call_str(v, unit_get, &[]), "px");
        assert_eq!(bare.call_str(v, to_string, &[]), "10px");
        assert_eq!(bare.call_str(v, type_fn, &[]), "length");
    }

    #[test]
    fn unit_value_normalizes_percent_and_serializes_short_numbers() {
        let mut bare = Bare::new();
        // `%` reports the spec's `percent` spelling.
        let pct = bare.unit(50.0, "%");
        let unit_get = bare.getter("CSSUnitValue", "unit");
        let to_string = bare.method("CSSUnitValue", "toString");
        assert_eq!(bare.call_str(pct, unit_get, &[]), "percent");
        assert_eq!(bare.call_str(pct, to_string, &[]), "50%");
        // A unitless number serializes without a suffix.
        let n = bare.unit(3.0, "number");
        assert_eq!(bare.call_str(n, to_string, &[]), "3");
        // `0.25s` must not leak f32 noise.
        let t = bare.unit(0.25, "s");
        assert_eq!(bare.call_str(t, to_string, &[]), "0.25s");
    }

    #[test]
    fn unit_value_to_converts_with_the_core_factors() {
        let mut bare = Bare::new();
        let one_in = bare.unit(1.0, "in");
        let to = bare.method("CSSUnitValue", "to");
        let to_string = bare.method("CSSUnitValue", "toString");
        let cm = bare.heap.alloc_str("cm").expect("alloc");
        let conv = to(&mut bare.heap, one_in, &[Value::Str(cm)]).expect("to(cm)");
        // 96 * 127 / 4800 == 2.54 exactly: the core's rational table.
        assert_eq!(bare.call_str(conv, to_string, &[]), "2.54cm");
        // A time conversion goes through the core too.
        let ms = bare.unit(1500.0, "ms");
        let s = bare.heap.alloc_str("s").expect("alloc");
        let conv = to(&mut bare.heap, ms, &[Value::Str(s)]).expect("to(s)");
        assert_eq!(bare.call_str(conv, to_string, &[]), "1.5s");
    }

    #[test]
    fn unit_value_to_refuses_relative_units_with_type_error() {
        let mut bare = Bare::new();
        let em = bare.unit(2.0, "em");
        let to = bare.method("CSSUnitValue", "to");
        let px = bare.heap.alloc_str("px").expect("alloc");
        let err = to(&mut bare.heap, em, &[Value::Str(px)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        // The DOM exception name survives inside the message.
        assert!(format!("{err:?}").contains("NotSupportedError"), "{err:?}");
        // A category mismatch is a `TypeError` as well.
        let ten_px = bare.unit(10.0, "px");
        let s = bare.heap.alloc_str("s").expect("alloc");
        let err = to(&mut bare.heap, ten_px, &[Value::Str(s)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn unit_value_ctor_rejects_non_finite_and_unknown_units() {
        let mut bare = Bare::new();
        let err = bare
            .construct("CSSUnitValue", &[Value::Float(f64::NAN), Value::Undefined])
            .unwrap_err();
        // The arity/unit checks run in order: `undefined` is an unknown
        // unit, but the NaN is rejected first by the core.
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");

        let px = bare.heap.alloc_str("px").expect("alloc");
        let err = bare
            .construct(
                "CSSUnitValue",
                &[Value::Float(f64::INFINITY), Value::Str(px)],
            )
            .unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        assert!(
            format!("{err:?}").contains("not a finite number"),
            "{err:?}"
        );

        let furlong = bare.heap.alloc_str("furlong").expect("alloc");
        let err = bare
            .construct("CSSUnitValue", &[Value::Int(1), Value::Str(furlong)])
            .unwrap_err();
        // An unknown unit string is a `TypeError`, as in Chrome.
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        assert!(
            format!("{err:?}").contains("not a valid CSS unit"),
            "{err:?}"
        );

        // One argument is not enough.
        let err = bare
            .construct("CSSUnitValue", &[Value::Int(1)])
            .unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn interface_objects_are_not_constructible() {
        let bare = Bare::new();
        for name in ["CSSStyleValue", "CSSNumericValue"] {
            let iface = bare.member(name);
            assert!(
                !bare
                    .heap
                    .is_native_constructor(iface_native(&bare.heap, iface)),
                "{name} must not be constructible"
            );
        }
        for name in ["CSSUnitValue", "CSSKeywordValue", "CSSUnparsedValue"] {
            let ctor = bare.member(name);
            assert!(
                bare.heap
                    .is_native_constructor(iface_native(&bare.heap, ctor)),
                "{name} must be constructible"
            );
        }
    }

    fn iface_native(heap: &Heap, obj: Gc<Object>) -> NativeFn {
        match heap.get(obj).kind {
            ObjectKind::NativeFunction(nf) => nf,
            other => panic!("expected a native function, got {other:?}"),
        }
    }

    #[test]
    fn keyword_value_round_trips_and_folds_case() {
        let mut bare = Bare::new();
        let v = bare.keyword("  GRID  ");
        let value_get = bare.getter("CSSKeywordValue", "value");
        let to_string = bare.method("CSSKeywordValue", "toString");
        assert_eq!(bare.call_str(v, value_get, &[]), "grid");
        assert_eq!(bare.call_str(v, to_string, &[]), "grid");
        // An empty keyword is a `TypeError` (Chrome parity). `undefined`
        // stringifies to "undefined" — a perfectly good keyword — so the
        // empty case needs a real empty string.
        let blank = bare.heap.alloc_str("").expect("alloc");
        let err = bare
            .construct("CSSKeywordValue", &[Value::Str(blank)])
            .unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        // One argument is required.
        let err = bare.construct("CSSKeywordValue", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn style_value_parse_returns_the_right_kinds() {
        let mut bare = Bare::new();
        let unit = bare.style_parse("width", "10px").expect("parse width");
        assert_eq!(
            bare.call_str(unit, bare.method("CSSUnitValue", "toString"), &[]),
            "10px"
        );
        // The class chain holds: a unit value is a numeric value and a
        // style value.
        let protos = protos_of(bare.ctx.0).expect("protos");
        assert!(has_proto_in_chain(&bare.heap, unit, protos.unit));
        assert!(!has_proto_in_chain(&bare.heap, unit, protos.keyword));

        let kw = bare.style_parse("display", "grid").expect("parse display");
        assert_eq!(
            bare.call_str(kw, bare.method("CSSKeywordValue", "toString"), &[]),
            "grid"
        );
        assert!(has_proto_in_chain(&bare.heap, kw, protos.keyword));

        // A color is neither a number nor a keyword: unparsed, text intact.
        let un = bare
            .style_parse("color", "rgb(1, 2, 3)")
            .expect("parse color");
        assert_eq!(
            bare.call_str(un, bare.method("CSSUnparsedValue", "toString"), &[]),
            "rgb(1, 2, 3)"
        );
        assert_eq!(
            bare.call_str(un, bare.getter("CSSUnparsedValue", "cssText"), &[]),
            "rgb(1, 2, 3)"
        );

        // A multi-component value is unparsed too (documented divergence).
        let multi = bare
            .style_parse("margin", "1px   2px")
            .expect("parse margin");
        assert_eq!(
            bare.call_str(multi, bare.method("CSSUnparsedValue", "toString"), &[]),
            "1px 2px"
        );
    }

    #[test]
    fn style_value_parse_rejects_unknown_property_and_bad_value() {
        let mut bare = Bare::new();
        let err = bare.style_parse("bogus-prop", "1px").unwrap_err();
        assert!(matches!(err, NativeError::SyntaxError(_)), "{err:?}");
        // A value may not smuggle a second declaration.
        let err = bare.style_parse("width", "1px; color: red").unwrap_err();
        assert!(matches!(err, NativeError::SyntaxError(_)), "{err:?}");
        // A value invalid for a known property is a `SyntaxError` too.
        let err = bare.style_parse("display", "bogus").unwrap_err();
        assert!(matches!(err, NativeError::SyntaxError(_)), "{err:?}");
        // Missing arguments.
        let iface = Value::Object(bare.member("CSSStyleValue"));
        let f = bare.static_method("CSSStyleValue", "parse");
        let err = f(&mut bare.heap, iface, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn numeric_value_parse_reports_units_and_null_for_garbage() {
        let mut bare = Bare::new();
        let iface = Value::Object(bare.member("CSSNumericValue"));
        let parse = bare.static_method("CSSNumericValue", "parse");
        let to_string = bare.method("CSSUnitValue", "toString");

        let text = bare.heap.alloc_str("10px").expect("alloc");
        let v = parse(&mut bare.heap, iface, &[Value::Str(text)]).expect("parse");
        assert_eq!(bare.call_str(v, to_string, &[]), "10px");

        let text = bare.heap.alloc_str("100ms").expect("alloc");
        let v = parse(&mut bare.heap, iface, &[Value::Str(text)]).expect("parse");
        // The crate normalizes times to seconds; the typed view reports it.
        assert_eq!(bare.call_str(v, to_string, &[]), "0.1s");

        let text = bare.heap.alloc_str("nonsense~value").expect("alloc");
        let v = parse(&mut bare.heap, iface, &[Value::Str(text)]).expect("parse");
        assert_eq!(v, Value::Null, "garbage must report null, not throw");

        let err = parse(&mut bare.heap, iface, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn foreign_receivers_fail_closed() {
        let mut bare = Bare::new();
        let to = bare.method("CSSUnitValue", "to");
        let foreign = bare
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc");
        let px = bare.heap.alloc_str("px").expect("alloc");
        let err = to(&mut bare.heap, Value::Object(foreign), &[Value::Str(px)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        // A keyword value is not a unit value.
        let kw = bare.keyword("grid");
        let err = to(&mut bare.heap, kw, &[Value::Str(px)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        // Reading `value` off a unit-less object fails closed too.
        let value_get = bare.getter("CSSUnitValue", "value");
        let err = value_get(&mut bare.heap, kw, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn install_is_idempotent() {
        let mut bare = Bare::new();
        let global = bare
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc");
        // Re-install over the same namespace object.
        install_typed_om(&mut bare.heap, global, bare.ctx).expect("reinstall");
        let keys = bare.heap.own_property_keys(bare.css);
        let names: Vec<String> = keys
            .iter()
            .map(|k| k.as_wtf8().to_utf8_lossy().into_owned())
            .collect();
        // One own key per member: `define_property_str` overwrites, never
        // appends a duplicate.
        for name in [
            "supports",
            "CSSStyleValue",
            "CSSNumericValue",
            "CSSUnitValue",
            "CSSKeywordValue",
            "CSSUnparsedValue",
        ] {
            assert_eq!(
                names.iter().filter(|n| n.as_str() == name).count(),
                1,
                "{name} in {names:?}"
            );
        }
    }

    #[test]
    fn teardown_drops_the_proto_table() {
        let bare = Bare::new();
        let ctx = bare.ctx;
        assert!(protos_of(ctx.0).is_some());
        remove_typed_om_context(ctx);
        assert!(protos_of(ctx.0).is_none());
        // `Bare::drop` removes it a second time, which is a no-op.
    }

    #[test]
    fn install_creates_the_namespace_when_absent() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc");
        let ctx = ContextId(9);
        install_typed_om(&mut heap, global, ctx).expect("install");
        let css = match heap
            .get_property(global, Wtf8::from_str(CSS_GLOBAL))
            .expect("CSS created")
            .value
        {
            Value::Object(o) => o,
            other => panic!("CSS is not an object: {other:?}"),
        };
        assert!(
            heap.get_property(css, Wtf8::from_str("CSSUnitValue"))
                .is_some()
        );
        // `supports` is not this module's to install.
        assert!(heap.get_property(css, Wtf8::from_str("supports")).is_none());
        remove_typed_om_context(ctx);
    }

    // -- end-to-end through a real page VM ---------------------------------

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: `WebApis` holds only a `Weak` reference to
        // the document, so dropping it would strand every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_page_web_apis(&mut vm, doc.clone(), base, "Test/1.0").expect("install");
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        install_typed_om(vm.heap_mut(), global, ctx).expect("install typed om");
        Fx { vm, doc, ctx }
    }

    fn eval_str(vm: &mut Vm, src: &str) -> String {
        match vm.eval(src) {
            Ok(Value::Str(s)) => s.as_wtf8().to_utf8_lossy().into_owned(),
            Ok(other) => panic!("expected string, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    fn eval_bool(vm: &mut Vm, src: &str) -> bool {
        match vm.eval(src) {
            Ok(Value::Bool(b)) => b,
            Ok(other) => panic!("expected bool, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    #[test]
    fn page_script_sees_typed_om_and_keeps_css_escape() {
        let mut fx = setup();
        // The pre-existing namespace members are untouched.
        assert_eq!(eval_str(&mut fx.vm, "typeof CSS.escape"), "function");
        assert_eq!(eval_str(&mut fx.vm, "CSS.escape('1foo')"), "\\31 foo");
        assert_eq!(eval_str(&mut fx.vm, "typeof CSS.CSSUnitValue"), "function");
        assert_eq!(eval_str(&mut fx.vm, "typeof CSS.CSSStyleValue"), "function");
        assert_eq!(
            eval_str(&mut fx.vm, "typeof CSS.CSSNumericValue.parse"),
            "function"
        );

        match fx
            .vm
            .eval("new CSS.CSSUnitValue(10, 'px').value")
            .expect("eval")
        {
            Value::Int(n) => assert_eq!(n, 10),
            Value::Float(n) => assert_eq!(n, 10.0),
            other => panic!("value must be a number, got {other:?}"),
        }
        assert_eq!(
            eval_str(&mut fx.vm, "new CSS.CSSUnitValue(10, 'px').value + ''"),
            "10"
        );
        match fx
            .vm
            .eval("new CSS.CSSUnitValue(1, 'in').to('cm').value * 100")
            .expect("eval")
        {
            Value::Int(n) => assert!((254..255).contains(&n)),
            Value::Float(n) => assert!((254.0..255.0).contains(&n)),
            other => panic!("converted value must be a number, got {other:?}"),
        }
        assert_eq!(
            eval_str(&mut fx.vm, "new CSS.CSSUnitValue(10, 'px').unit"),
            "px"
        );
        assert_eq!(
            eval_str(&mut fx.vm, "new CSS.CSSUnitValue(10, 'px').toString()"),
            "10px"
        );
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "new CSS.CSSUnitValue(1, 'in').to('cm').toString()"
            ),
            "2.54cm"
        );
        assert_eq!(
            eval_str(&mut fx.vm, "new CSS.CSSKeywordValue('GRID') + ''"),
            "grid"
        );
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "CSS.CSSStyleValue.parse('width', '10px').toString()"
            ),
            "10px"
        );
        assert_eq!(
            eval_str(&mut fx.vm, "CSS.CSSNumericValue.parse('2em').toString()"),
            "2em"
        );
        assert!(eval_bool(
            &mut fx.vm,
            "CSS.CSSStyleValue.parse('width','10px') instanceof CSS.CSSUnitValue"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "CSS.CSSStyleValue.parse('width','10px') instanceof CSS.CSSStyleValue"
        ));
        // Serialization round-trips the authored text for unparsed values.
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "CSS.CSSStyleValue.parse('width','calc(1px + 2px)').toString()"
            ),
            "calc(1px + 2px)"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn page_script_errors_are_visible_and_closed() {
        let mut fx = setup();
        // Unknown property: a SyntaxError, catchable as one.
        assert!(eval_bool(
            &mut fx.vm,
            "(function(){ try { CSS.CSSStyleValue.parse('nope-prop','1px'); return false; } \
             catch (e) { return e instanceof SyntaxError; } })()"
        ));
        // Relative-unit conversion: a TypeError.
        assert!(eval_bool(
            &mut fx.vm,
            "(function(){ try { new CSS.CSSUnitValue(2,'em').to('px'); return false; } \
             catch (e) { return e instanceof TypeError; } })()"
        ));
        // The interface objects have no [[Construct]].
        assert!(eval_bool(
            &mut fx.vm,
            "(function(){ try { new CSS.CSSStyleValue(); return false; } \
             catch (e) { return e instanceof TypeError; } })()"
        ));
        // Read-only attributes ignore writes (`n_readonly_set` convention).
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "var v = new CSS.CSSUnitValue(1,'px'); v.value = 9; v.value + ''"
            ),
            "1"
        );
        remove_context(fx.ctx);
    }
}
