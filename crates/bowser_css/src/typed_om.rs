//! CSS Typed OM surface (CSS Typed OM Level 1 §4): a typed view of CSS
//! values instead of strings.
//!
//! This is the pure-logic core of the JS `CSSStyleValue` API — no DOM, no
//! `bowser_js` coupling, no allocation beyond what the value itself needs.
//! The entry point is [`parse`] (the spec's `CSSStyleValue.parse(property,
//! cssText)`); it funnels the value text through the crate's real tokenizer
//! and value parser, so a typed value and the declaration parser can never
//! disagree about what a value means.
//!
//! Three value kinds cover the subset implemented here:
//!
//! - [`CssUnitValue`] — a `<number>` with a unit (`10px`, `50%`, `0.25s`,
//!   `90deg`, bare `3`). Length units convert between each other when both
//!   sides are absolute (see [`CssUnitValue::to`]).
//! - [`CssKeywordValue`] — a bare CSS identifier (`grid`, `none`, `auto`).
//! - [`CssUnparsedValue`] — anything else, kept as its serialized token
//!   text: colors, functions, lists, `calc()` trees, custom-property
//!   token streams.
//!
//! # Reuse of the crate's parsers
//!
//! Nothing here re-implements CSS syntax. [`parse`] calls the crate's own
//! tokenizer (`token.rs`) and value parser (`value.rs`); the px factor table
//! this module converts with is pinned by
//! `absolute_factors_agree_with_the_crate_px_table` against the crate's
//! canonical `length_to_px` table, so the two cannot drift; property names are
//! validated against the engine's
//! own [`PropertyAtom`] table and values through the same declaration funnel
//! the CSSOM setters use.
//!
//! # Documented divergences from Chromium 141
//!
//! - Only the three value kinds above exist. The spec's `CSSNumericArray`
//!   / `CSSMathSum` / `CSSVariableReferenceValue` are absent, so a
//!   multi-component value (`margin: 1px 2px`) or a math function
//!   (`width: calc(1px + 2px)`) parses to [`CssStyleValue::Unparsed`]
//!   instead of a structured numeric value. The text survives intact.
//! - A CSS-wide keyword (`inherit`, `initial`, …) surfaces as a
//!   [`CssKeywordValue`]; a browser reports an unparsed value. Both are
//!   inert strings at this layer.
//! - Unit conversion is exact only for absolute lengths. `em`/`rem`/`ex`
//!   and the viewport units are *not* convertible without a font/viewport
//!   basis, so [`CssUnitValue::to`] fails with
//!   [`TypedOmError::RelativeUnit`] rather than inventing a factor (the
//!   spec's `to()` fails there too, for the same reason).
//! - Numbers are `f64` here (WebIDL `double`) while the rest of the crate
//!   is `f32` end to end; serialization therefore prefers the shortest form
//!   that round-trips through `f32` (see [`format_number`]), so a parsed
//!   `100ms` serializes back as `0.1s` and not `0.10000000149011612s`.
//! - `!important` in the value text is tolerated and stripped by the
//!   declaration funnel; a `;`/`{`/`}` token anywhere is rejected as a
//!   syntax error so a single value cannot smuggle a second declaration.

use crate::propatom::PropertyAtom;
use crate::token::{Token, serialize_tokens, tokenize};
use crate::value::{CssValue, LengthUnit, parse_value};

/// A Typed OM unit.
///
/// The spellings are the spec's (`CSSUnitValue.unit` strings), except that
/// `%` is normalized to `percent` exactly as the spec requires: a
/// `CSSUnitValue` built with `"%"` reports `"percent"` and serializes as
/// `50%`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unit {
    /// A unitless `<number>`.
    Number,
    /// A `<percentage>`, reported as `percent`.
    Percent,
    // Absolute lengths (CSS Values 4 §5.2: `96px = 1in`).
    Px,
    Cm,
    Mm,
    In,
    Pt,
    Pc,
    Q,
    // Relative lengths: no fixed px factor.
    Em,
    Rem,
    Ex,
    Vw,
    Vh,
    Vmin,
    Vmax,
    // Angles (CSS Values 4 §6.1).
    Deg,
    Grad,
    Rad,
    Turn,
    // Times (CSS Values 4 §6.2).
    S,
    Ms,
}

/// The conversion family of a [`Unit`]. Only units in the same family
/// convert into each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnitCategory {
    Number,
    Percent,
    Length,
    Angle,
    Time,
}

impl Unit {
    /// The spec's unit string (`CSSUnitValue.unit`).
    pub fn as_str(self) -> &'static str {
        match self {
            Unit::Number => "number",
            Unit::Percent => "percent",
            Unit::Px => "px",
            Unit::Cm => "cm",
            Unit::Mm => "mm",
            Unit::In => "in",
            Unit::Pt => "pt",
            Unit::Pc => "pc",
            Unit::Q => "q",
            Unit::Em => "em",
            Unit::Rem => "rem",
            Unit::Ex => "ex",
            Unit::Vw => "vw",
            Unit::Vh => "vh",
            Unit::Vmin => "vmin",
            Unit::Vmax => "vmax",
            Unit::Deg => "deg",
            Unit::Grad => "grad",
            Unit::Rad => "rad",
            Unit::Turn => "turn",
            Unit::S => "s",
            Unit::Ms => "ms",
        }
    }

    /// Parse a unit string, ASCII-case-insensitively. `"%"` and
    /// `"percent"` both name [`Unit::Percent`]; an empty string is
    /// [`Unit::Number`] (the spec leaves `unit` to the caller's string, but
    /// an empty suffix is exactly a unitless number).
    ///
    /// Named `parse` rather than `from_str` to avoid shadowing
    /// [`std::str::FromStr::from_str`]; the fallible-and-`None` shape is not
    /// `FromStr`'s, and this crate names such constructors `parse` (see
    /// `bowser_dom::PointerType::parse`).
    pub fn parse(name: &str) -> Option<Unit> {
        let lowered = name.trim().to_ascii_lowercase();
        Some(match lowered.as_str() {
            "" | "number" => Unit::Number,
            "%" | "percent" => Unit::Percent,
            "px" => Unit::Px,
            "cm" => Unit::Cm,
            "mm" => Unit::Mm,
            "in" => Unit::In,
            "pt" => Unit::Pt,
            "pc" => Unit::Pc,
            "q" => Unit::Q,
            "em" => Unit::Em,
            "rem" => Unit::Rem,
            "ex" => Unit::Ex,
            "vw" => Unit::Vw,
            "vh" => Unit::Vh,
            "vmin" => Unit::Vmin,
            "vmax" => Unit::Vmax,
            "deg" => Unit::Deg,
            "grad" => Unit::Grad,
            "rad" => Unit::Rad,
            "turn" => Unit::Turn,
            "s" => Unit::S,
            "ms" => Unit::Ms,
            _ => return None,
        })
    }

    /// The conversion family.
    pub fn category(self) -> UnitCategory {
        match self {
            Unit::Number => UnitCategory::Number,
            Unit::Percent => UnitCategory::Percent,
            Unit::Px
            | Unit::Cm
            | Unit::Mm
            | Unit::In
            | Unit::Pt
            | Unit::Pc
            | Unit::Q
            | Unit::Em
            | Unit::Rem
            | Unit::Ex
            | Unit::Vw
            | Unit::Vh
            | Unit::Vmin
            | Unit::Vmax => UnitCategory::Length,
            Unit::Deg | Unit::Grad | Unit::Rad | Unit::Turn => UnitCategory::Angle,
            Unit::S | Unit::Ms => UnitCategory::Time,
        }
    }

    /// Whether this is an absolute length: one with a fixed px factor, i.e.
    /// convertible without a font or viewport basis. `em`, `rem`, `ex` and
    /// the viewport units are *relative* and return `false`.
    pub fn is_absolute_length(self) -> bool {
        matches!(
            self,
            Unit::Px | Unit::Cm | Unit::Mm | Unit::In | Unit::Pt | Unit::Pc | Unit::Q
        )
    }

    /// The crate's length unit for this unit, if it is a length.
    pub fn to_length_unit(self) -> Option<LengthUnit> {
        Some(match self {
            Unit::Px => LengthUnit::Px,
            Unit::Cm => LengthUnit::Cm,
            Unit::Mm => LengthUnit::Mm,
            Unit::In => LengthUnit::In,
            Unit::Pt => LengthUnit::Pt,
            Unit::Pc => LengthUnit::Pc,
            Unit::Q => LengthUnit::Q,
            Unit::Em => LengthUnit::Em,
            Unit::Rem => LengthUnit::Rem,
            Unit::Ex => LengthUnit::Ex,
            Unit::Vw => LengthUnit::Vw,
            Unit::Vh => LengthUnit::Vh,
            Unit::Vmin => LengthUnit::Vmin,
            Unit::Vmax => LengthUnit::Vmax,
            _ => return None,
        })
    }

    /// The Typed OM unit for one of the crate's length units.
    pub fn from_length_unit(unit: &LengthUnit) -> Unit {
        match unit {
            LengthUnit::Px => Unit::Px,
            LengthUnit::Cm => Unit::Cm,
            LengthUnit::Mm => Unit::Mm,
            LengthUnit::In => Unit::In,
            LengthUnit::Pt => Unit::Pt,
            LengthUnit::Pc => Unit::Pc,
            LengthUnit::Q => Unit::Q,
            LengthUnit::Em => Unit::Em,
            LengthUnit::Rem => Unit::Rem,
            LengthUnit::Ex => Unit::Ex,
            LengthUnit::Vw => Unit::Vw,
            LengthUnit::Vh => Unit::Vh,
            LengthUnit::Vmin => Unit::Vmin,
            LengthUnit::Vmax => Unit::Vmax,
        }
    }
}

/// A Typed OM failure, with a message ready to become a JS `DOMException` /
/// `TypeError` text.
#[derive(Clone, Debug, PartialEq)]
pub enum TypedOmError {
    /// The property name is not one the engine knows (browsers: a
    /// `SyntaxError` from `CSSStyleValue.parse`).
    UnknownProperty(String),
    /// The value text did not parse as a value for that property.
    InvalidValue { property: String, value: String },
    /// The unit string is not a CSS unit.
    UnknownUnit(String),
    /// The number is `NaN` or infinite (WebIDL `unrestricted double` admits
    /// them for a `CSSUnitValue`, but a paint-time length must be finite;
    /// this layer rejects them up front so downstream math cannot poison).
    NonFiniteValue(f64),
    /// A conversion was requested between two different categories.
    CategoryMismatch { from: Unit, to: Unit },
    /// A conversion into or out of a relative length (`em`, `vw`, …), which
    /// needs a font/viewport basis that a bare unit value does not carry.
    RelativeUnit { from: Unit, to: Unit },
}

impl TypedOmError {
    /// The message text, prefixed with the DOM exception name a browser
    /// would use — the convention the crate's other error types follow
    /// (`SelectorParseError`, `RangeError`).
    pub fn message(&self) -> String {
        match self {
            TypedOmError::UnknownProperty(name) => {
                format!("SyntaxError: '{name}' is not a known CSS property")
            }
            TypedOmError::InvalidValue { property, value } => {
                format!("SyntaxError: '{value}' is not a valid value for '{property}'")
            }
            TypedOmError::UnknownUnit(unit) => {
                format!("SyntaxError: '{unit}' is not a valid CSS unit")
            }
            TypedOmError::NonFiniteValue(value) => {
                format!("TypeError: {value} is not a finite number")
            }
            TypedOmError::CategoryMismatch { from, to } => format!(
                "TypeError: cannot convert {} to {}",
                from.as_str(),
                to.as_str()
            ),
            TypedOmError::RelativeUnit { from, to } => format!(
                "NotSupportedError: cannot convert {} to {} without a font or viewport basis",
                from.as_str(),
                to.as_str()
            ),
        }
    }
}

impl std::fmt::Display for TypedOmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for TypedOmError {}

/// A `<number>` with a unit (`CSSUnitValue`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CssUnitValue {
    value: f64,
    unit: Unit,
}

impl CssUnitValue {
    /// Build a unit value. Fails for a non-finite number
    /// ([`TypedOmError::NonFiniteValue`]); `%` is accepted and normalized to
    /// [`Unit::Percent`].
    pub fn new(value: f64, unit: Unit) -> Result<Self, TypedOmError> {
        if !value.is_finite() {
            return Err(TypedOmError::NonFiniteValue(value));
        }
        Ok(CssUnitValue { value, unit })
    }

    /// Build a unit value from a unit string: `CssUnitValue::from_unit(10.0,
    /// "px")`. `"%"` and `"percent"` both work. Unknown units fail with
    /// [`TypedOmError::UnknownUnit`].
    pub fn from_unit(value: f64, unit: &str) -> Result<Self, TypedOmError> {
        let unit = Unit::parse(unit).ok_or_else(|| TypedOmError::UnknownUnit(unit.into()))?;
        Self::new(value, unit)
    }

    /// The numeric part.
    pub fn value(self) -> f64 {
        self.value
    }

    /// The unit.
    pub fn unit(self) -> Unit {
        self.unit
    }

    /// The spec's `CSSNumericValue.type()`: `"number"`, `"percent"`,
    /// `"length"`, `"angle"`, or `"time"`.
    pub fn type_name(self) -> &'static str {
        match self.unit.category() {
            UnitCategory::Number => "number",
            UnitCategory::Percent => "percent",
            UnitCategory::Length => "length",
            UnitCategory::Angle => "angle",
            UnitCategory::Time => "time",
        }
    }

    /// Convert into `to`, following the spec's `to()`:
    ///
    /// - same category, absolute lengths → exact rational factor conversion
    ///   (`1in -> cm` is exactly `2.54`);
    /// - times and angles likewise (times through seconds; `deg`/`grad`/`turn`
    ///   are an exact rational family, only `rad` needs π);
    /// - `number` → `number` and `percent` → `percent` are identity;
    /// - anything else fails: differing categories
    ///   ([`TypedOmError::CategoryMismatch`]), or a relative length on
    ///   either side ([`TypedOmError::RelativeUnit`]), which has no fixed
    ///   px factor.
    pub fn to(self, to: Unit) -> Result<CssUnitValue, TypedOmError> {
        if self.unit == to {
            return Ok(self);
        }
        if self.unit.category() != to.category() {
            return Err(TypedOmError::CategoryMismatch {
                from: self.unit,
                to,
            });
        }
        let converted = match to.category() {
            // `number`/`percent` cannot reach here (same unit handled
            // above, different units impossible within the category).
            UnitCategory::Number | UnitCategory::Percent => self.value,
            UnitCategory::Length => {
                let (a_num, a_den) =
                    absolute_px_factor(self.unit).ok_or(TypedOmError::RelativeUnit {
                        from: self.unit,
                        to,
                    })?;
                let (b_num, b_den) = absolute_px_factor(to).ok_or(TypedOmError::RelativeUnit {
                    from: self.unit,
                    to,
                })?;
                // `value * (a_num / a_den) / (b_num / b_den)`, rearranged so
                // the division happens once on exact integers: 1in -> cm is
                // `96 * 127 / 4800` = 2.54 to the last bit, where a px pivot
                // through `f32` yielded 2.5399999.
                self.value * a_num * b_den / (a_den * b_num)
            }
            UnitCategory::Angle => {
                // deg/grad/turn are an exact rational family; only `rad`
                // needs π, and it goes through the crate's own degree
                // conversion so both layers agree.
                let to_deg = |v: f64| match self.unit {
                    Unit::Grad => v * 9.0 / 10.0,
                    Unit::Turn => v * 360.0,
                    Unit::Rad => v * 180.0 / std::f64::consts::PI,
                    _ => v,
                };
                let deg = to_deg(self.value);
                match to {
                    Unit::Grad => deg * 10.0 / 9.0,
                    Unit::Turn => deg / 360.0,
                    Unit::Rad => deg * std::f64::consts::PI / 180.0,
                    _ => deg,
                }
            }
            UnitCategory::Time => match (self.unit, to) {
                (Unit::S, Unit::Ms) => self.value * 1000.0,
                (Unit::Ms, Unit::S) => self.value / 1000.0,
                _ => self.value,
            },
        };
        Self::new(converted, to)
    }

    /// Convert into px. Shorthand for `to(Unit::Px)`; fails for a relative
    /// unit.
    pub fn to_px(self) -> Result<CssUnitValue, TypedOmError> {
        self.to(Unit::Px)
    }

    /// The spec's `CSSStyleValue.toString()`: the number, then the unit
    /// suffix (nothing for [`Unit::Number`], `%` for [`Unit::Percent`]).
    pub fn to_css_string(self) -> String {
        let mut out = format_number(self.value);
        match self.unit {
            Unit::Number => {}
            Unit::Percent => out.push('%'),
            other => out.push_str(other.as_str()),
        }
        out
    }
}

/// Exact px factor for an absolute length unit, as `(numerator,
/// denominator)`.
///
/// CSS Values 4 §5.2 anchors every absolute unit to `96px = 1in`, which makes
/// them all rational multiples of a px: `1in = 96px`, `1cm = 4800/127px`,
/// `1mm = 120/127px`... Converting with those integers keeps `1in -> cm` at
/// exactly `2.54`; a `f32` px pivot does not (see [`CssUnitValue::to`]).
///
/// `None` for a relative length (`em`, `rem`, `ex`, the viewport units),
/// whose factor depends on a font or viewport basis, and for anything that is
/// not a length at all.
///
/// [`crate::value::length_to_px`] is the crate's canonical px table; the
/// `absolute_factors_agree_with_the_crate_px_table` test pins these integers
/// against it, so the two cannot drift.
fn absolute_px_factor(unit: Unit) -> Option<(f64, f64)> {
    Some(match unit {
        Unit::Px => (1.0, 1.0),
        Unit::In => (96.0, 1.0),
        Unit::Cm => (4800.0, 127.0),
        Unit::Mm => (480.0, 127.0),
        Unit::Pt => (4.0, 3.0),
        Unit::Pc => (16.0, 1.0),
        Unit::Q => (120.0, 127.0),
        _ => return None,
    })
}

/// Widen one of the crate's `f32` values to `f64` through its shortest
/// decimal form.
///
/// The crate parses CSS numbers as `f32`; copying that bit pattern into an
/// `f64` yields the binary expansion (`0.1f32` becomes
/// `0.10000000149011612`). Every `f32` in the crate came from a decimal
/// lexeme, so its shortest round-tripping decimal *is* the authored value:
/// this recovers `0.1`.
fn widen_authored(value: f32) -> f64 {
    value.to_string().parse::<f64>().unwrap_or(f64::from(value))
}

/// A bare CSS identifier (`CSSKeywordValue`): `grid`, `none`, `auto`.
///
/// The keyword is stored lowercased, per the spec's "as specified"
/// serialization for keywords; the engine folds keywords the same way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CssKeywordValue {
    value: String,
}

impl CssKeywordValue {
    /// Build a keyword value. An empty string fails (the spec throws a
    /// `TypeError` for `""` too).
    pub fn new(value: &str) -> Result<Self, TypedOmError> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err(TypedOmError::InvalidValue {
                property: "keyword".into(),
                value: value.into(),
            });
        }
        Ok(CssKeywordValue {
            value: trimmed.to_ascii_lowercase(),
        })
    }

    /// The keyword text (lowercased).
    pub fn value(&self) -> &str {
        &self.value
    }

    /// `toString()`: the keyword itself.
    pub fn to_css_string(&self) -> String {
        self.value.clone()
    }
}

/// A value this module does not model structurally (`CSSUnparsedValue`
/// stand-in): the serialized token text, whitespace-collapsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CssUnparsedValue {
    css_text: String,
}

impl CssUnparsedValue {
    /// Wrap already-serialized CSS text. Whitespace runs are collapsed and
    /// the ends trimmed, so the text round-trips through the tokenizer
    /// unchanged.
    pub fn new(css_text: &str) -> Self {
        CssUnparsedValue {
            css_text: normalize_whitespace(css_text),
        }
    }

    /// The serialized text.
    pub fn css_text(&self) -> &str {
        &self.css_text
    }

    /// `toString()`: the text.
    pub fn to_css_string(&self) -> String {
        self.css_text.clone()
    }
}

/// One parsed Typed OM value.
#[derive(Clone, Debug, PartialEq)]
pub enum CssStyleValue {
    /// A number with a unit.
    Unit(CssUnitValue),
    /// A bare identifier.
    Keyword(CssKeywordValue),
    /// Anything else, as text.
    Unparsed(CssUnparsedValue),
}

impl CssStyleValue {
    /// The spec's `constructor.name`-ish tag: `CSSUnitValue`,
    /// `CSSKeywordValue`, `CSSUnparsedValue`.
    pub fn class_name(&self) -> &'static str {
        match self {
            CssStyleValue::Unit(_) => "CSSUnitValue",
            CssStyleValue::Keyword(_) => "CSSKeywordValue",
            CssStyleValue::Unparsed(_) => "CSSUnparsedValue",
        }
    }

    /// `toString()`: the CSS serialization of the value.
    pub fn to_css_string(&self) -> String {
        match self {
            CssStyleValue::Unit(v) => v.to_css_string(),
            CssStyleValue::Keyword(v) => v.to_css_string(),
            CssStyleValue::Unparsed(v) => v.to_css_string(),
        }
    }

    /// The unit value inside, if this is one.
    pub fn as_unit(&self) -> Option<CssUnitValue> {
        match self {
            CssStyleValue::Unit(v) => Some(*v),
            _ => None,
        }
    }

    /// The keyword inside, if this is one.
    pub fn as_keyword(&self) -> Option<&CssKeywordValue> {
        match self {
            CssStyleValue::Keyword(v) => Some(v),
            _ => None,
        }
    }

    /// The unparsed payload, if this is one.
    pub fn as_unparsed(&self) -> Option<&CssUnparsedValue> {
        match self {
            CssStyleValue::Unparsed(v) => Some(v),
            _ => None,
        }
    }
}

/// Parse `css_text` as the value of `property`, the way the spec's
/// `CSSStyleValue.parse(property, cssText)` does.
///
/// The property name must be a name the engine knows (or a custom property
/// `--*`); the value must parse as a declaration value for it. The result is
/// then classified into the narrowest kind this module models:
///
/// - a single `<dimension>`/`<percentage>`/`<number>` → [`CssStyleValue::Unit`];
/// - a single identifier → [`CssStyleValue::Keyword`];
/// - everything else → [`CssStyleValue::Unparsed`], holding the
///   whitespace-collapsed token serialization.
///
/// The spec's "parse" also accepts `var()` values; those land in
/// [`CssStyleValue::Unparsed`] with their text intact (a browser returns a
/// `CSSUnparsedValue` too).
pub fn parse(property: &str, css_text: &str) -> Result<CssStyleValue, TypedOmError> {
    let property = property.trim();
    if property.is_empty() {
        return Err(TypedOmError::UnknownProperty(String::new()));
    }
    // Two token views are needed, so keep both:
    //
    // - `tokens` has whitespace removed for the grammar funnel (the
    //   declaration parser and `CSS.supports` read whitespace-free slices);
    // - `raw_tokens` keeps it, because serialization is *whitespace
    //   significant*: `calc(1px + 2px)` and `calc(1px+2px)` are different
    //   token streams (`+` glues onto the second dimension), and the first
    //   must not be reported as the second.
    let raw_tokens: Vec<Token> = tokenize(css_text);
    let tokens: Vec<Token> = raw_tokens
        .iter()
        .filter(|t| !matches!(t, Token::Whitespace | Token::Eof))
        .cloned()
        .collect();
    if tokens.is_empty() {
        return Err(TypedOmError::InvalidValue {
            property: property.to_ascii_lowercase(),
            value: css_text.trim().into(),
        });
    }
    // A single value cannot hold a declaration boundary: reject it before
    // the funnel below, which would otherwise happily read `1px; color: red`
    // as two valid declarations.
    if tokens
        .iter()
        .any(|t| matches!(t, Token::Semicolon | Token::LBrace | Token::RBrace))
    {
        return Err(TypedOmError::InvalidValue {
            property: property.to_ascii_lowercase(),
            value: normalize_whitespace(&serialize_tokens(&raw_tokens)),
        });
    }
    // `!important` is a declaration annotation, not value syntax; the
    // CSSOM setters tolerate it, so this entry point does too.
    let tokens = strip_important(tokens);

    // Custom properties are case-sensitive token streams with no grammar to
    // validate (CSS Custom Properties 1 §2), exactly as in the crate's
    // `CSS.supports` leaf.
    if property.starts_with("--") {
        return Ok(CssStyleValue::Unparsed(CssUnparsedValue::new(
            &serialize_tokens(&raw_tokens),
        )));
    }

    let lowered = property.to_ascii_lowercase();
    if PropertyAtom::lookup(&lowered).is_none() {
        return Err(TypedOmError::UnknownProperty(lowered));
    }
    // Validation serializes the tokens back to text, so it needs the
    // whitespace-preserving view: `calc(1px + 2px)` is valid while the
    // whitespace-free `calc(1px+2px)` is not.
    validate_for_property(&lowered, &raw_tokens).map_err(|()| TypedOmError::InvalidValue {
        property: lowered.clone(),
        value: normalize_whitespace(&serialize_tokens(&raw_tokens)),
    })?;

    // Classification uses the crate's real value parser, so the typed view
    // and the cascade can never disagree about a number's unit.
    if let Ok(value) = parse_value(&tokens) {
        match value {
            CssValue::Length(v, unit) => {
                return Ok(CssStyleValue::Unit(CssUnitValue::new(
                    widen_authored(v),
                    Unit::from_length_unit(&unit),
                )?));
            }
            CssValue::Percentage(v) => {
                return Ok(CssStyleValue::Unit(CssUnitValue::new(
                    widen_authored(v),
                    Unit::Percent,
                )?));
            }
            CssValue::Number(v) => {
                return Ok(CssStyleValue::Unit(CssUnitValue::new(
                    widen_authored(v),
                    Unit::Number,
                )?));
            }
            // `<time>` and `<angle>` are normalized to seconds/degrees by the
            // value parser; report the canonical unit (see the module docs).
            CssValue::Time(secs) => {
                return Ok(CssStyleValue::Unit(CssUnitValue::new(
                    widen_authored(secs),
                    Unit::S,
                )?));
            }
            CssValue::Angle(deg) => {
                return Ok(CssStyleValue::Unit(CssUnitValue::new(
                    widen_authored(deg),
                    Unit::Deg,
                )?));
            }
            CssValue::Keyword(k) => {
                return Ok(CssStyleValue::Keyword(CssKeywordValue::new(k.as_str())?));
            }
            _ => {}
        }
    }
    Ok(CssStyleValue::Unparsed(CssUnparsedValue::new(
        &serialize_tokens(&raw_tokens),
    )))
}

/// Build a unit value the way the `CSSUnitValue(value, unit)` constructor
/// does: `unit_value(10.0, "px")`.
pub fn unit_value(value: f64, unit: &str) -> Result<CssUnitValue, TypedOmError> {
    CssUnitValue::from_unit(value, unit)
}

/// Build a keyword value the way the `CSSKeywordValue(value)` constructor
/// does.
pub fn keyword_value(value: &str) -> Result<CssKeywordValue, TypedOmError> {
    CssKeywordValue::new(value)
}

/// Drop a trailing `!important` (the caller has already removed
/// whitespace, so the pair is adjacent).
fn strip_important(mut tokens: Vec<Token>) -> Vec<Token> {
    let important_tail = match tokens.as_slice() {
        [.., Token::Delim('!'), Token::Ident(word)] => word.eq_ignore_ascii_case("important"),
        _ => false,
    };
    if important_tail {
        tokens.truncate(tokens.len() - 2);
    }
    tokens
}

/// Run the value through the engine's declaration funnel — the same path the
/// CSSOM `style` setters and `CSS.supports` use — so "valid for this
/// property" means the same thing everywhere.
///
/// Shorthands expand to several longhands here, which is why the check is
/// "at least one declaration, all of them valid" rather than "exactly one".
///
/// `tokens` must keep its whitespace (see the call site): serialization is
/// whitespace-significant for math expressions.
fn validate_for_property(property: &str, tokens: &[Token]) -> Result<(), ()> {
    if tokens
        .iter()
        .all(|t| matches!(t, Token::Whitespace | Token::Eof))
    {
        return Err(());
    }
    let text = format!("{property}: {}", serialize_tokens(tokens));
    let decls = crate::parse::parse_declarations(&text);
    if decls.is_empty() {
        return Err(());
    }
    for d in &decls {
        if crate::cascade::is_css_wide_keyword(&d.value) {
            continue;
        }
        if !crate::cascade::is_valid_for_property(d.property.as_str(), &d.value) {
            return Err(());
        }
    }
    Ok(())
}

/// Serialize a CSS number the way a browser does: the shortest decimal that
/// round-trips through the crate's `f32` value pipeline.
///
/// The parser stores numbers as `f32`; a `f64` copy of such a value would
/// print its full binary expansion (`0.10000000149011612`), so this prefers
/// the `f32` rendering whenever it agrees to within a part per million. A
/// genuine `f64` value (from a unit conversion) that does not survive that
/// narrowing keeps full precision.
pub fn format_number(value: f64) -> String {
    if value == 0.0 {
        // Normalizes `-0.0` too: CSS has no signed zero.
        return "0".to_string();
    }
    let narrowed = value as f32;
    if narrowed.is_finite() {
        let back = f64::from(narrowed);
        if (back - value).abs() <= value.abs() * 1e-6 {
            return format!("{narrowed}");
        }
    }
    format!("{value}")
}

/// Collapse ASCII whitespace runs to one space and trim the ends.
fn normalize_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(property: &str, text: &str) -> CssStyleValue {
        parse(property, text).expect("value should parse")
    }

    fn unit_of(property: &str, text: &str) -> CssUnitValue {
        parsed(property, text)
            .as_unit()
            .expect("expected a unit value")
    }

    // -- unit table -----------------------------------------------------

    #[test]
    fn unit_spellings_round_trip() {
        for unit in [
            Unit::Number,
            Unit::Percent,
            Unit::Px,
            Unit::Cm,
            Unit::Em,
            Unit::Q,
            Unit::Vmin,
            Unit::Deg,
            Unit::Rad,
            Unit::Ms,
        ] {
            assert_eq!(Unit::parse(unit.as_str()), Some(unit));
        }
        assert_eq!(Unit::parse("%"), Some(Unit::Percent));
        assert_eq!(Unit::parse("PERCENT"), Some(Unit::Percent));
        assert_eq!(Unit::parse("PX"), Some(Unit::Px));
        assert_eq!(Unit::parse(""), Some(Unit::Number));
        assert_eq!(Unit::parse("furlong"), None);
    }

    #[test]
    fn unit_categories_and_absoluteness() {
        assert_eq!(Unit::Px.category(), UnitCategory::Length);
        assert_eq!(Unit::Em.category(), UnitCategory::Length);
        assert_eq!(Unit::Ms.category(), UnitCategory::Time);
        assert_eq!(Unit::Turn.category(), UnitCategory::Angle);
        assert_eq!(Unit::Percent.category(), UnitCategory::Percent);
        assert!(Unit::In.is_absolute_length());
        assert!(Unit::Q.is_absolute_length());
        assert!(!Unit::Rem.is_absolute_length());
        assert!(!Unit::Vw.is_absolute_length());
        assert!(!Unit::Deg.is_absolute_length());
    }

    // -- CSSStyleValue.parse -------------------------------------------

    #[test]
    fn parse_lengths_and_percentages() {
        let v = unit_of("width", "10px");
        assert_eq!((v.value(), v.unit()), (10.0, Unit::Px));
        assert_eq!(v.type_name(), "length");

        let v = unit_of("margin-top", "50%");
        assert_eq!((v.value(), v.unit()), (50.0, Unit::Percent));
        assert_eq!(v.type_name(), "percent");

        let v = unit_of("width", "2em");
        assert_eq!((v.value(), v.unit()), (2.0, Unit::Em));

        let v = unit_of("padding-left", "0");
        assert_eq!((v.value(), v.unit()), (0.0, Unit::Number));
    }

    #[test]
    fn parse_times_and_angles_normalize() {
        let v = unit_of("transition-duration", "100ms");
        // The crate normalizes times to seconds as `f32`; the f64 view is
        // widened through the shortest decimal, so the authored `0.1`
        // survives instead of `0.10000000149011612`.
        assert_eq!((v.value(), v.unit()), (0.1, Unit::S));
        assert_eq!(v.to_css_string(), "0.1s");

        let v = unit_of("rotate", "90deg");
        assert_eq!((v.value(), v.unit()), (90.0, Unit::Deg));

        let v = unit_of("rotate", "1turn");
        assert_eq!((v.value(), v.unit()), (360.0, Unit::Deg));
    }

    #[test]
    fn parse_keywords() {
        let v = parsed("display", "grid");
        assert_eq!(v.class_name(), "CSSKeywordValue");
        assert_eq!(v.as_keyword().unwrap().value(), "grid");
        assert_eq!(v.to_css_string(), "grid");

        // Keywords are folded to lowercase, per the specified-value
        // serialization rule.
        let v = parsed("display", "  GRID  ");
        assert_eq!(v.as_keyword().unwrap().value(), "grid");

        let v = parsed("width", "auto");
        assert_eq!(v.to_css_string(), "auto");
    }

    #[test]
    fn parse_unparsed_values_keep_text() {
        let v = parsed("color", "rgb(1, 2, 3)");
        assert_eq!(v.class_name(), "CSSUnparsedValue");
        // Unparsed text is the crate's token serialization of the AUTHORED
        // stream, so authored whitespace survives.
        assert_eq!(v.to_css_string(), "rgb(1, 2, 3)");

        // A multi-component value is not modelled structurally; the text
        // survives whitespace-collapsed.
        let v = parsed("margin", "1px   2px");
        assert_eq!(v.class_name(), "CSSUnparsedValue");
        assert_eq!(v.to_css_string(), "1px 2px");

        // Math trees keep their source text, and the spaces around the `+`
        // are load-bearing: `calc(1px+2px)` is a DIFFERENT (invalid) token
        // stream, so dropping them would misreport the value.
        let v = parsed("width", "calc(1px + 2px)");
        assert_eq!(v.to_css_string(), "calc(1px + 2px)");
        assert!(parse("width", "calc(1px+2px)").is_err());
    }

    /// The integer factor table in this module and the crate's canonical px
    /// table must agree, or typed conversions would disagree with layout.
    #[test]
    fn absolute_factors_agree_with_the_crate_px_table() {
        for unit in [
            Unit::Px,
            Unit::Cm,
            Unit::Mm,
            Unit::In,
            Unit::Pt,
            Unit::Pc,
            Unit::Q,
        ] {
            let (num, den) = absolute_px_factor(unit).expect("absolute factor");
            let ours = num / den;
            let crate_px = f64::from(crate::value::length_to_px(
                1.0,
                &unit.to_length_unit().unwrap(),
                1.0,
                1.0,
                0.0,
                0.0,
            ));
            assert!(
                (ours - crate_px).abs() <= crate_px * 1e-6,
                "{}: {ours} vs {crate_px}",
                unit.as_str()
            );
        }
        assert_eq!(absolute_px_factor(Unit::Em), None);
        assert_eq!(absolute_px_factor(Unit::Vmin), None);
        assert_eq!(absolute_px_factor(Unit::S), None);
    }

    #[test]
    fn parse_rejects_unknown_property_and_bad_value() {
        assert_eq!(
            parse("bogus-prop", "1px"),
            Err(TypedOmError::UnknownProperty("bogus-prop".into()))
        );
        assert_eq!(
            parse("-webkit-transform", "translateX(1px)"),
            Err(TypedOmError::UnknownProperty("-webkit-transform".into()))
        );
        // Known property, value invalid for its grammar.
        assert!(matches!(
            parse("display", "bogus"),
            Err(TypedOmError::InvalidValue { .. })
        ));
        assert!(matches!(
            parse("width", ""),
            Err(TypedOmError::InvalidValue { .. })
        ));
        // A value may not smuggle a second declaration.
        assert!(matches!(
            parse("width", "1px; color: red"),
            Err(TypedOmError::InvalidValue { .. })
        ));
    }

    #[test]
    fn parse_tolerates_important_and_custom_properties() {
        let v = unit_of("width", "10px !important");
        assert_eq!((v.value(), v.unit()), (10.0, Unit::Px));

        let v = parsed("--brand", "  red ")
            .as_unparsed()
            .unwrap()
            .css_text()
            .to_string();
        assert_eq!(v, "red");
        // Custom property names are case-sensitive and unknown to the atom
        // table; the value is whatever tokens were authored.
        let v = parsed("--Weird-Name", "1px 2px")
            .as_unparsed()
            .unwrap()
            .css_text()
            .to_string();
        assert_eq!(v, "1px 2px");
    }

    // -- conversions ---------------------------------------------------

    #[test]
    fn absolute_length_conversions_are_exact() {
        let one_in = unit_value(1.0, "in").unwrap();
        assert_eq!(one_in.to(Unit::Px).unwrap().value(), 96.0);
        assert_eq!(one_in.to(Unit::Cm).unwrap().value(), 2.54);
        assert_eq!(one_in.to(Unit::Mm).unwrap().value(), 25.4);
        assert_eq!(one_in.to(Unit::Q).unwrap().value(), 101.6);
        assert_eq!(one_in.to(Unit::Pt).unwrap().value(), 72.0);
        assert_eq!(one_in.to(Unit::Pc).unwrap().value(), 6.0);

        let px = unit_value(96.0, "px").unwrap().to_px().unwrap();
        assert_eq!(px.value(), 96.0);
        assert_eq!(px.unit(), Unit::Px);
    }

    #[test]
    fn time_and_angle_conversions() {
        let s = unit_value(1.5, "s").unwrap();
        assert_eq!(s.to(Unit::Ms).unwrap().value(), 1500.0);
        let ms = unit_value(1500.0, "ms").unwrap();
        assert_eq!(ms.to(Unit::S).unwrap().value(), 1.5);

        let half_turn = unit_value(0.5, "turn").unwrap();
        assert_eq!(half_turn.to(Unit::Deg).unwrap().value(), 180.0);
        assert_eq!(half_turn.to(Unit::Grad).unwrap().value(), 200.0);
        let deg = unit_value(180.0, "deg").unwrap().to(Unit::Rad).unwrap();
        assert!((deg.value() - std::f64::consts::PI).abs() < 1e-5);
    }

    #[test]
    fn conversions_reject_relative_and_mismatched_units() {
        let em = unit_value(2.0, "em").unwrap();
        assert_eq!(
            em.to(Unit::Px),
            Err(TypedOmError::RelativeUnit {
                from: Unit::Em,
                to: Unit::Px
            })
        );
        let px = unit_value(16.0, "px").unwrap();
        assert!(matches!(
            px.to(Unit::Rem),
            Err(TypedOmError::RelativeUnit { .. })
        ));
        assert_eq!(
            px.to(Unit::S),
            Err(TypedOmError::CategoryMismatch {
                from: Unit::Px,
                to: Unit::S
            })
        );
        let pct = unit_value(50.0, "%").unwrap();
        assert_eq!(pct.unit(), Unit::Percent);
        assert!(matches!(
            pct.to(Unit::Px),
            Err(TypedOmError::CategoryMismatch { .. })
        ));
        // Same-unit conversion is a no-op, even for a relative unit.
        assert_eq!(em.to(Unit::Em).unwrap().value(), 2.0);
    }

    // -- constructors and errors ---------------------------------------

    #[test]
    fn unit_value_constructors_validate() {
        assert_eq!(
            CssUnitValue::from_unit(1.0, "%").unwrap().unit(),
            Unit::Percent
        );
        assert_eq!(
            CssUnitValue::from_unit(1.0, "furlong"),
            Err(TypedOmError::UnknownUnit("furlong".into()))
        );
        assert!(matches!(
            CssUnitValue::new(f64::NAN, Unit::Px),
            Err(TypedOmError::NonFiniteValue(v)) if v.is_nan()
        ));
        assert_eq!(
            CssUnitValue::new(f64::INFINITY, Unit::S),
            Err(TypedOmError::NonFiniteValue(f64::INFINITY))
        );
        assert!(CssKeywordValue::new("").is_err());
        assert!(CssKeywordValue::new("   ").is_err());
        assert_eq!(CssKeywordValue::new("Auto").unwrap().value(), "auto");
    }

    #[test]
    fn error_messages_carry_the_dom_exception_name() {
        assert!(
            TypedOmError::UnknownProperty("bogus".into())
                .message()
                .starts_with("SyntaxError: ")
        );
        assert!(
            TypedOmError::RelativeUnit {
                from: Unit::Em,
                to: Unit::Px
            }
            .message()
            .contains("NotSupportedError: ")
        );
        assert!(
            TypedOmError::CategoryMismatch {
                from: Unit::Px,
                to: Unit::S
            }
            .to_string()
            .contains("px")
        );
        // `Display` and `message()` agree.
        let err = TypedOmError::UnknownUnit("zzz".into());
        assert_eq!(err.to_string(), err.message());
    }

    // -- serialization -------------------------------------------------

    #[test]
    fn serialization_uses_short_numbers() {
        assert_eq!(unit_value(0.0, "px").unwrap().to_css_string(), "0px");
        assert_eq!(unit_value(-0.0, "px").unwrap().to_css_string(), "0px");
        assert_eq!(unit_value(10.0, "px").unwrap().to_css_string(), "10px");
        assert_eq!(unit_value(50.0, "%").unwrap().to_css_string(), "50%");
        assert_eq!(unit_value(3.0, "number").unwrap().to_css_string(), "3");
        assert_eq!(
            unit_value(0.25, "s").unwrap().to_css_string(),
            "0.25s",
            "f32 noise must not leak into the serialization"
        );
        assert_eq!(format_number(1.0 / 3.0), "0.33333334");
    }

    #[test]
    fn class_names_match_the_typed_om_types() {
        assert_eq!(unit_of("width", "1px").type_name(), "length");
        assert_eq!(unit_of("rotate", "1deg").type_name(), "angle");
        assert_eq!(unit_of("transition-delay", "1s").type_name(), "time");
        assert_eq!(unit_of("z-index", "3").type_name(), "number");
        assert_eq!(parsed("display", "block").class_name(), "CSSKeywordValue");
        assert_eq!(parsed("color", "red").class_name(), "CSSUnparsedValue");
    }
}
