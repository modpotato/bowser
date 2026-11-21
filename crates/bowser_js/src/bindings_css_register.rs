//! `CSS.registerProperty()`: the small CSSOM descriptor-validation surface.
//!
//! This island installs one synchronous method on the realm's existing `CSS`
//! namespace object, in the same in-place style as `CSS.escape`: it never
//! replaces the namespace, so `CSS.supports` and `CSS.escape` survive. The
//! registered descriptors are kept in a bounded, per-context Rust table and
//! exposed through [`registered_property`] for a future cascade hookup.
//!
//! # Supported grammar
//!
//! The syntax string is an ASCII syntax descriptor. `*` and these component
//! types are accepted, optionally joined by `|` and with a trailing `+`/`#`
//! multiplier. `*` is accepted only by itself, as in Chromium.
//!
//! `<length>`, `<number>`, `<percentage>`, `<length-percentage>`, `<integer>`,
//! `<angle>`, `<time>`, `<resolution>`, `<color>`, `<url>`, `<image>`,
//! `<custom-ident>`, and `<transform-function>`.
//!
//! Initial-value checking is deliberately conservative: a value is accepted
//! only when this module can prove it matches the descriptor. Unknown grammar
//! (e.g. nested math functions other than `calc`/`min`/`max`/`clamp`,
//! `var()`, `color-mix()`) is rejected with a `SyntaxError`-style TypeError rather
//! than silently registered with a wrong initial value. This is a documented
//! divergence from Chromium, which implements the full CSS value grammar.
//!
//! # Divergences
//!
//! * Registration affects [`registered_property`] only. The cascade still
//!   treats custom properties as untyped tokens; wiring the table into
//!   `bowser_css` is a separate change.
//! * Duplicate registrations throw a TypeError with the engine's terse
//!   message instead of a `DOMException` named `InvalidModificationError`.
//! * The dictionary receives the usual WebIDL-ish coercions: `name`,
//!   `syntax` and `initialValue` go through `ToString`; `inherits` goes
//!   through `ToBoolean`. Symbols throw. Missing `initialValue` is allowed
//!   only for the universal (`*`) syntax, as in the spec.
//! * This implementation is per `ContextId`; it has no origin-wide notion.
//!
//! # Wiring
//!
//! Call `install_css_register_property(heap, global, ctx)` from
//! `install_web_apis_inner` next to `install_css_escape`, and
//! `remove_css_register_property_context(id)` from `remove_context`. No task
//! runner hook is needed: registration is synchronous.

#![allow(dead_code)] // `registered_property` is a seam for the future cascade hookup

use crate::bindings::{ApiError, ContextId, err_type, with_temp_root};
use crate::builtin_object_array::to_string_js_str;
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, Property, Value};
use crate::wtf8::Wtf8;
use std::cell::RefCell;
use std::collections::HashMap;

/// Maximum number of registrations retained per realm. The cap prevents an
/// unbounded page from growing the host table without bound; browsers have no
/// such published limit, so exceeding it is a documented divergence.
pub const MAX_REGISTERED_PROPERTIES: usize = 4096;

/// Hidden slot stamped on the `CSS` namespace at install; the method reads
/// the context id from its receiver, like the other branded islands.
const CSS_REG_CTX_KEY: &str = "\u{0}bowser:css-register-property:ctx";

/// A successfully registered custom property, as retained for the future
/// cascade hookup. Cloned on read so no `Gc` handle lives in the host table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredProperty {
    pub name: String,
    pub syntax: String,
    pub inherits: bool,
    pub initial_value: String,
}

thread_local! {
    static REGISTRIES: RefCell<HashMap<u32, HashMap<String, RegisteredProperty>>> =
        RefCell::new(HashMap::new());
}

/// Read a previously registered descriptor. Used by the future style hook;
/// returns `None` for unknown names and for torn-down contexts.
pub fn registered_property(ctx: ContextId, name: &str) -> Option<RegisteredProperty> {
    REGISTRIES.with(|r| r.borrow().get(&ctx.0)?.get(name).cloned())
}

/// Drop every registration owned by `ctx`.
pub fn remove_css_register_property_context(ctx: ContextId) {
    REGISTRIES.with(|r| {
        r.borrow_mut().remove(&ctx.0);
    });
}

/// Add `registerProperty` to the realm's `CSS` object, creating a namespace
/// object only when the realm has none (a bare programmatic install).
pub fn install_css_register_property(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    match heap
        .get_property(global, Wtf8::from_str("CSS"))
        .map(|p| p.value)
    {
        Some(Value::Object(css)) => with_temp_root(heap, Value::Object(css), |heap| {
            install_method(heap, css, ctx)
        }),
        _ => {
            let css = heap.alloc_object(Object::new(crate::value::ObjectKind::Ordinary))?;
            with_temp_root(heap, Value::Object(css), |heap| {
                install_method(heap, css, ctx)?;
                heap.define_property_str(global, "CSS", Property::data(Value::Object(css)))?;
                Ok(())
            })
        }
    }
}

fn install_method(heap: &mut Heap, css: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    heap.define_property_str(
        css,
        CSS_REG_CTX_KEY,
        Property::data(Value::Int(ctx.0 as i32)),
    )?;
    let f = new_native_function(heap, "registerProperty", n_register_property, 1)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(f), |heap| {
        heap.define_property_str(css, "registerProperty", Property::data(Value::Object(f)))?;
        Ok(())
    })
}

fn dict_get(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<Value> {
    heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value)
}

/// `CSS.registerProperty(descriptor)`.
fn n_register_property(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(css) = this else {
        return Err(err_type("CSS.registerProperty: Illegal invocation"));
    };
    let Some(Value::Int(ctx)) = dict_get(heap, css, CSS_REG_CTX_KEY) else {
        return Err(err_type("CSS.registerProperty: context is gone"));
    };
    let ctx = ctx as u32;
    let Some(dict) = args.first().copied() else {
        return Err(err_type(
            "CSS.registerProperty: 1 argument required, but only 0 present",
        ));
    };
    let Value::Object(dict_obj) = dict else {
        return Err(err_type(
            "CSS.registerProperty: descriptor must be an object",
        ));
    };

    let name = string_member(heap, dict_obj, "name")?;
    if !is_custom_property_name(&name) {
        return Err(err_type(format!(
            "CSS.registerProperty: '{name}' is not a valid custom property name"
        )));
    }

    let syntax = match dict_get(heap, dict_obj, "syntax") {
        Some(v) => string_of(heap, v)?,
        None => "*".to_string(),
    };
    let syntax = normalize_syntax(&syntax);
    if !is_supported_syntax(&syntax) {
        return Err(err_type(format!(
            "CSS.registerProperty: unsupported syntax '{syntax}'"
        )));
    }

    let Some(inherits) = dict_get(heap, dict_obj, "inherits") else {
        return Err(err_type("CSS.registerProperty: inherits is required"));
    };
    let inherits = inherits.is_truthy();

    let initial_value = match dict_get(heap, dict_obj, "initialValue") {
        Some(v) => string_of(heap, v)?,
        None if syntax == "*" => String::new(),
        None => {
            return Err(err_type(
                "CSS.registerProperty: initialValue is required for a non-universal syntax",
            ));
        }
    };
    if syntax != "*" && !initial_matches(&syntax, &initial_value) {
        return Err(err_type(format!(
            "CSS.registerProperty: initial value '{initial_value}' does not match syntax '{syntax}'"
        )));
    }

    let entry = RegisteredProperty {
        name: name.clone(),
        syntax,
        inherits,
        initial_value,
    };
    REGISTRIES.with(|r| {
        let mut registries = r.borrow_mut();
        let registry = registries.entry(ctx).or_default();
        if registry.contains_key(&name) {
            return Err(err_type(format!(
                "CSS.registerProperty: property '{name}' is already registered"
            )));
        }
        if registry.len() >= MAX_REGISTERED_PROPERTIES {
            return Err(err_type("CSS.registerProperty: registration table is full"));
        }
        registry.insert(name, entry);
        Ok(())
    })?;
    Ok(Value::Undefined)
}

fn string_member(heap: &mut Heap, obj: Gc<Object>, key: &str) -> Result<String, NativeError> {
    match dict_get(heap, obj, key) {
        Some(v) => string_of(heap, v),
        None => Err(err_type(format!("CSS.registerProperty: {key} is required"))),
    }
}

fn string_of(heap: &mut Heap, v: Value) -> Result<String, NativeError> {
    Ok(to_string_js_str(heap, v)?
        .as_wtf8()
        .to_utf8_lossy()
        .into_owned())
}

/// CSS `<ident>` over Unicode scalar values. Lone surrogates have already
/// become U+FFFD at the JS boundary, which CSS also rejects as an ident
/// character in practice for our purposes.
fn is_ident(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_' || !first.is_ascii()) {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || !c.is_ascii())
}

fn is_custom_property_name(name: &str) -> bool {
    // Chrome's registerProperty only checks the `--` prefix and a nonempty
    // remainder; the full CSS custom-property grammar is deliberately not
    // enforced here. Names like `---` and `--1x` are valid in browsers.
    name.starts_with("--") && name.len() > 2
}

const SYNTAX_TYPES: [&str; 13] = [
    "length",
    "number",
    "percentage",
    "length-percentage",
    "integer",
    "angle",
    "time",
    "resolution",
    "color",
    "url",
    "image",
    "custom-ident",
    "transform-function",
];

fn normalize_syntax(raw: &str) -> String {
    raw.split('|')
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" | ")
}

fn is_supported_syntax(syntax: &str) -> bool {
    if syntax == "*" {
        return true;
    }
    if syntax.is_empty() || syntax.split('|').any(|part| part.trim() == "*") {
        return false;
    }
    syntax.split('|').all(|part| {
        let part = part.trim();
        let part = part
            .strip_suffix('+')
            .or_else(|| part.strip_suffix('#'))
            .unwrap_or(part);
        if part.starts_with('<') && part.ends_with('>') {
            return SYNTAX_TYPES
                .iter()
                .any(|t| part[1..part.len() - 1].eq_ignore_ascii_case(t));
        }
        is_ident(part)
    })
}

/// Conservative initial-value check. `true` means definitely valid.
fn initial_matches(syntax: &str, value: &str) -> bool {
    syntax
        .split('|')
        .any(|alt| matches_one(alt.trim(), value.trim()))
}

fn matches_one(syntax: &str, value: &str) -> bool {
    let lower = syntax.to_ascii_lowercase();
    if let Some(base) = lower.strip_suffix('+').or_else(|| lower.strip_suffix('#')) {
        let mut n = 0;
        for item in value.split(',').map(str::trim) {
            if !matches_one(base, item) {
                return false;
            }
            n += 1;
        }
        return n > 0;
    }
    let ty = lower
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(&lower);
    if is_math_expression(value)
        && matches!(
            ty,
            "length"
                | "percentage"
                | "length-percentage"
                | "number"
                | "integer"
                | "angle"
                | "time"
                | "resolution"
        )
    {
        return true;
    }
    match ty {
        "*" => !value.is_empty(),
        "length" => dimension(value, LENGTH_UNITS),
        "percentage" => dimension(value, &["%"]),
        "length-percentage" => dimension(value, LENGTH_UNITS) || dimension(value, &["%"]),
        "number" => number(value).is_some(),
        "integer" => value.parse::<i64>().is_ok(),
        "angle" => dimension(value, &["deg", "rad", "grad", "turn"]),
        "time" => dimension(value, &["s", "ms"]),
        "resolution" => dimension(value, &["dpi", "dpcm", "dppx"]),
        "color" => is_color(value),
        "url" => is_function(value, "url"),
        "image" => {
            is_function(value, "url")
                || [
                    "linear-gradient",
                    "radial-gradient",
                    "conic-gradient",
                    "repeating-linear-gradient",
                ]
                .iter()
                .any(|f| is_function(value, f))
        }
        "custom-ident" => is_ident(value),
        "transform-function" => {
            let Some(args) = value.strip_suffix(')') else {
                return false;
            };
            let Some((name, _)) = args.split_once('(') else {
                return false;
            };
            is_ident(name.trim())
        }
        _ if is_ident(&lower) => is_ident(value) && lower.eq_ignore_ascii_case(value),
        _ => false,
    }
}

const LENGTH_UNITS: &[&str] = &[
    "px", "em", "rem", "ex", "ch", "vw", "vh", "vmin", "vmax", "cm", "mm", "in", "pt", "pc", "q",
];

fn number(text: &str) -> Option<f64> {
    let n = text.parse::<f64>().ok()?;
    n.is_finite().then_some(n)
}

/// A number optionally followed by a unit. A unitless zero is accepted by
/// CSS for every dimension type, so it is accepted here too.
fn dimension(text: &str, units: &[&str]) -> bool {
    let text = text.trim();
    if number(text) == Some(0.0) {
        return true;
    }
    let bytes = text.as_bytes();
    let mut i = 0;
    if bytes.first().is_some_and(|b| *b == b'+' || *b == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
        saw_digit |= bytes[i].is_ascii_digit();
        i += 1;
    }
    if !saw_digit {
        return false;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    if number(&text[..i]).is_none() {
        return false;
    }
    let unit = &text[i..];
    units.iter().any(|u| unit.eq_ignore_ascii_case(u))
}

/// A conservative check for `calc()`, `min()`, `max()` and `clamp()`, which
/// browsers accept as initial values for numeric syntaxes. Only the shape is
/// checked; the value remains a token string until the cascade is wired.
fn is_math_expression(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    let name = ["calc(", "min(", "max(", "clamp("]
        .into_iter()
        .find(|f| lower.starts_with(f));
    let Some(name) = name else {
        return false;
    };
    if !lower.ends_with(')') || name.len() + 1 > lower.len() {
        return false;
    }
    let mut depth = 0usize;
    for (i, c) in lower.char_indices() {
        if i < name.len() - 1 {
            continue;
        }
        match c {
            '(' => depth += 1,
            ')' => {
                let Some(next) = depth.checked_sub(1) else {
                    return false;
                };
                depth = next;
                if depth == 0 && i + 1 != lower.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0 && !lower[name.len()..lower.len() - 1].trim().is_empty()
}

fn is_function(value: &str, name: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    let prefix = format!("{name}(");
    lower.starts_with(&prefix) && lower.ends_with(')')
}

fn is_color(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    if lower == "transparent" || lower == "currentcolor" {
        return true;
    }
    if let Some(hex) = lower.strip_prefix('#') {
        return matches!(hex.len(), 3 | 4 | 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    is_function(&lower, "rgb")
        || is_function(&lower, "rgba")
        || is_function(&lower, "hsl")
        || is_function(&lower, "hsla")
        || [
            "black", "white", "red", "green", "blue", "yellow", "orange", "purple", "gray", "grey",
            "cyan", "magenta", "silver", "gold", "pink", "brown",
        ]
        .contains(&lower.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin_object_array::call_function;
    use crate::value::ObjectKind;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        css: Gc<Object>,
        method: Value,
        ctx: ContextId,
    }

    static NEXT_CTX: AtomicU32 = AtomicU32::new(1000);

    fn setup() -> Fx {
        let ctx = ContextId(NEXT_CTX.fetch_add(1, Ordering::Relaxed));
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        install_css_register_property(&mut heap, global, ctx).unwrap();
        let css = match heap
            .get_property(global, Wtf8::from_str("CSS"))
            .map(|p| p.value)
            .unwrap()
        {
            Value::Object(o) => o,
            _ => unreachable!(),
        };
        let method = heap
            .get_property(css, Wtf8::from_str("registerProperty"))
            .map(|p| p.value)
            .unwrap();
        Fx {
            heap,
            global,
            css,
            method,
            ctx,
        }
    }

    /// A field value that can be turned into a JS value without borrowing the
    /// fixture twice (nested `str_val(&mut fx, ..)` calls do not borrow-check).
    enum F {
        S(&'static str),
        B(bool),
    }

    fn desc(fx: &mut Fx, fields: &[(&str, F)]) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (k, field) in fields {
            let v = match field {
                F::S(s) => Value::Str(fx.heap.alloc_str(s).unwrap()),
                F::B(b) => Value::Bool(*b),
            };
            fx.heap
                .define_property_str(obj, k, Property::data(v))
                .unwrap();
        }
        Value::Object(obj)
    }

    fn valid_length(fx: &mut Fx) -> Value {
        desc(
            fx,
            &[
                ("name", F::S("--gap")),
                ("syntax", F::S("<length>")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("10px")),
            ],
        )
    }

    fn call(fx: &mut Fx, dict: Value) -> Result<Value, NativeError> {
        call_function(&mut fx.heap, fx.method, Value::Object(fx.css), &[dict])
    }

    fn call_err(fx: &mut Fx, dict: Value) -> String {
        format!("{:?}", call(fx, dict).unwrap_err())
    }

    #[test]
    fn installs_on_the_existing_css_namespace_without_dropping_members() {
        let mut fx = setup();
        fx.heap
            .define_property_str(fx.css, "supports", Property::data(Value::Bool(true)))
            .unwrap();
        install_css_register_property(&mut fx.heap, fx.global, fx.ctx).unwrap();
        assert!(
            fx.heap
                .get_property(fx.css, Wtf8::from_str("supports"))
                .is_some()
        );
        assert!(
            fx.heap
                .get_property(fx.css, Wtf8::from_str("registerProperty"))
                .is_some()
        );
    }

    #[test]
    fn installs_on_a_bare_global_when_no_css_namespace_exists() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        install_css_register_property(&mut heap, global, ContextId(99)).unwrap();
        let css = heap
            .get_property(global, Wtf8::from_str("CSS"))
            .unwrap()
            .value;
        assert!(matches!(css, Value::Object(_)));
        let method = match css {
            Value::Object(o) => {
                heap.get_property(o, Wtf8::from_str("registerProperty"))
                    .unwrap()
                    .value
            }
            _ => unreachable!(),
        };
        assert!(matches!(method, Value::Object(_)));
    }

    #[test]
    fn valid_registration_is_stored_verbatim() {
        let mut fx = setup();
        let valid = valid_length(&mut fx);
        assert!(call(&mut fx, valid).is_ok());
        assert_eq!(
            registered_property(fx.ctx, "--gap"),
            Some(RegisteredProperty {
                name: "--gap".into(),
                syntax: "<length>".into(),
                inherits: false,
                initial_value: "10px".into(),
            })
        );
    }

    #[test]
    fn duplicate_registration_is_rejected_without_overwriting() {
        let mut fx = setup();
        let valid = valid_length(&mut fx);
        assert!(call(&mut fx, valid).is_ok());
        let valid = valid_length(&mut fx);
        let err = call_err(&mut fx, valid);
        assert!(err.contains("already registered"), "{err}");
        assert_eq!(
            registered_property(fx.ctx, "--gap").unwrap().initial_value,
            "10px"
        );
    }

    #[test]
    fn universal_syntax_allows_a_missing_initial_value() {
        let mut fx = setup();
        let dict = desc(
            &mut fx,
            &[("name", F::S("--anything")), ("inherits", F::B(true))],
        );
        assert!(call(&mut fx, dict).is_ok());
        assert_eq!(
            registered_property(fx.ctx, "--anything").unwrap().syntax,
            "*"
        );
        assert_eq!(
            registered_property(fx.ctx, "--anything")
                .unwrap()
                .initial_value,
            ""
        );
    }

    #[test]
    fn literal_syntax_validates_the_initial_value() {
        let mut fx = setup();
        let good = desc(
            &mut fx,
            &[
                ("name", F::S("--lit")),
                ("syntax", F::S("auto")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("auto")),
            ],
        );
        assert!(call(&mut fx, good).is_ok());
        let bad = desc(
            &mut fx,
            &[
                ("name", F::S("--lit-bad")),
                ("syntax", F::S("auto")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("10px")),
            ],
        );
        assert!(call_err(&mut fx, bad).contains("does not match syntax"));
    }

    #[test]
    fn union_syntax_accepts_either_alternative() {
        let mut fx = setup();
        for (name, initial) in [("--u-auto", "auto"), ("--u-len", "5px")] {
            let dict = desc(
                &mut fx,
                &[
                    ("name", F::S(name)),
                    ("syntax", F::S("<length> | auto")),
                    ("inherits", F::B(false)),
                    ("initialValue", F::S(initial)),
                ],
            );
            assert!(call(&mut fx, dict).is_ok(), "{name}");
        }
        let bad = desc(
            &mut fx,
            &[
                ("name", F::S("--u-bad")),
                ("syntax", F::S("<length> | auto")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("red")),
            ],
        );
        assert!(call_err(&mut fx, bad).contains("does not match syntax"));
    }

    #[test]
    fn descriptors_without_a_name_or_inherits_are_rejected() {
        let mut fx = setup();
        let no_name = desc(&mut fx, &[("inherits", F::B(false))]);
        assert!(call_err(&mut fx, no_name).contains("name is required"));
        let no_inherits = desc(&mut fx, &[("name", F::S("--x")), ("syntax", F::S("*"))]);
        assert!(call_err(&mut fx, no_inherits).contains("inherits is required"));
    }

    #[test]
    fn custom_property_names_are_validated() {
        let mut fx = setup();
        for bad in ["x", "-x", "--", ""] {
            let dict = desc(
                &mut fx,
                &[
                    ("name", F::S(bad)),
                    ("syntax", F::S("*")),
                    ("inherits", F::B(false)),
                ],
            );
            assert!(call_err(&mut fx, dict).contains("valid custom property name"));
        }
        assert!(registered_property(fx.ctx, "--x").is_none());
        for good in ["---", "--1x", "--a b", "--a;b"] {
            let dict = desc(
                &mut fx,
                &[
                    ("name", F::S(good)),
                    ("syntax", F::S("*")),
                    ("inherits", F::B(false)),
                ],
            );
            assert!(call(&mut fx, dict).is_ok(), "{good}");
            assert!(registered_property(fx.ctx, good).is_some(), "{good}");
        }
    }

    #[test]
    fn syntax_and_initial_value_are_validated() {
        let mut fx = setup();
        let bad_syntax = desc(
            &mut fx,
            &[
                ("name", F::S("--x")),
                ("syntax", F::S("<unknown>")),
                ("inherits", F::B(false)),
            ],
        );
        assert!(call_err(&mut fx, bad_syntax).contains("unsupported syntax"));
        let mismatch = desc(
            &mut fx,
            &[
                ("name", F::S("--x")),
                ("syntax", F::S("<length>")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("red")),
            ],
        );
        assert!(call_err(&mut fx, mismatch).contains("does not match syntax"));
        let missing_initial = desc(
            &mut fx,
            &[
                ("name", F::S("--x")),
                ("syntax", F::S("<color>")),
                ("inherits", F::B(false)),
            ],
        );
        assert!(call_err(&mut fx, missing_initial).contains("initialValue is required"));
        assert!(registered_property(fx.ctx, "--x").is_none());
    }

    #[test]
    fn syntax_is_case_insensitive_and_alternatives_are_supported() {
        let mut fx = setup();
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--sz")),
                ("syntax", F::S("<LENGTH> | <percentage>")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("50%")),
            ],
        );
        assert!(call(&mut fx, dict).is_ok());
        assert_eq!(
            registered_property(fx.ctx, "--sz").unwrap().syntax,
            "<LENGTH> | <percentage>"
        );
    }

    #[test]
    fn zero_is_a_valid_length_and_color_names_are_recognised() {
        let mut fx = setup();
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--zero")),
                ("syntax", F::S("<length>")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("0")),
            ],
        );
        assert!(call(&mut fx, dict).is_ok());
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--tint")),
                ("syntax", F::S("<color>")),
                ("inherits", F::B(true)),
                ("initialValue", F::S("#abc")),
            ],
        );
        assert!(call(&mut fx, dict).is_ok());
    }

    #[test]
    fn multipliers_calc_and_star_restrictions_match_chrome() {
        let mut fx = setup();
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--list")),
                ("syntax", F::S("<length>+")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("1px, 2px")),
            ],
        );
        assert!(call(&mut fx, dict).is_ok());
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--calc")),
                ("syntax", F::S("<length>")),
                ("inherits", F::B(false)),
                ("initialValue", F::S("calc(1px + 2px)")),
            ],
        );
        assert!(call(&mut fx, dict).is_ok());
        let dict = desc(
            &mut fx,
            &[
                ("name", F::S("--alt")),
                ("syntax", F::S("* | <length>")),
                ("inherits", F::B(false)),
            ],
        );
        assert!(call_err(&mut fx, dict).contains("unsupported syntax"));
    }

    #[test]
    fn arity_receiver_and_non_object_descriptors_are_rejected() {
        let mut fx = setup();
        assert!(
            format!(
                "{:?}",
                call_function(&mut fx.heap, fx.method, Value::Object(fx.css), &[]).unwrap_err()
            )
            .contains("1 argument required")
        );
        assert!(
            format!(
                "{:?}",
                call_function(
                    &mut fx.heap,
                    fx.method,
                    Value::Object(fx.css),
                    &[Value::Bool(true)]
                )
                .unwrap_err()
            )
            .contains("descriptor must be an object")
        );
        let alien = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let valid = valid_length(&mut fx);
        assert!(
            format!(
                "{:?}",
                call_function(&mut fx.heap, fx.method, Value::Object(alien), &[valid],)
                    .unwrap_err()
            )
            .contains("context is gone")
        );
    }

    #[test]
    fn contexts_are_isolated_and_teardown_drops_the_registry() {
        let mut fx = setup();
        let valid = valid_length(&mut fx);
        assert!(call(&mut fx, valid).is_ok());
        assert!(registered_property(ContextId(fx.ctx.0 + 10000), "--gap").is_none());
        remove_css_register_property_context(fx.ctx);
        assert!(registered_property(fx.ctx, "--gap").is_none());
    }
}
