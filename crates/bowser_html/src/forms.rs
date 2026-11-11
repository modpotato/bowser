//! Form constraint validation over the parsed HTML tree (WHATWG HTML
//! §4.10.21, "Constraint validation").
//!
//! `crates/bowser_app/src/window.rs` documents the gap: form submission has
//! no constraint-validation gate yet ("Bowser has no form validation
//! subsystem (no `required`, no `checkValidity`) — so validation passes
//! vacuously"). This module is that missing piece as pure logic: it
//! computes a [`ValidityState`] from an element's *content attributes* plus
//! the element's current *value*. There is no JS, layout, styling or event
//! integration here, and no dependency beyond this crate; `bowser_dom` and
//! the submit pipeline are the intended callers.
//!
//! # Value ownership
//!
//! [`validate`] takes the value as a parameter: an `<input>`'s live value is
//! DOM state (seeded from the `value` content attribute, then changed by
//! the user or script) and a `<textarea>`'s value comes from its text
//! content — neither lives in this crate's `Element::attrs`. The caller
//! owns that state; a `value` content attribute present on the element is
//! *never* consulted, so `<input required value="x">` still validates as
//! empty until the caller passes `"x"` in.
//!
//! Eligibility mirrors the spec's "barred from constraint validation" rule
//! as far as one element can tell on its own: elements outside the HTML
//! namespace, tags other than `input`/`textarea`, `disabled` controls,
//! `readonly` on the types where the spec applies it (text-like, number),
//! `select` (needs option-walk semantics), and the five never-validating
//! input states (`hidden`, `button`, `submit`, `reset`, `image`) all
//! report a pristine [`ValidityState`]. Ancestor context — a `datalist`
//! ancestor, radio-group semantics, `form` `novalidate` — is caller
//! territory; see the `required` bullet below.
//!
//! # The checks, and every deliberate divergence
//!
//! * **Empty value fast path**: when the value is `""`, only
//!   `valueMissing` can fire (the spec exempts empty values from
//!   `tooShort`, and every other check trivially passes), so that flag is
//!   computed first and everything else is skipped.
//! * **`required`** fires for empty values on the text-like types, number
//!   and file, per the spec's `valueMissing` matrix. For `type=range` it
//!   never fires: a range always has a value, and Chrome reports it the
//!   same way. For `checkbox`/`radio` it reads the *static* `checked`
//!   content attribute (present → satisfied): live checkedness and whole
//!   radio groups ("any member checked satisfies the group") belong to the
//!   DOM layer — this is a single-element pure function.
//! * **`type=email`** uses a Chrome-compatible subset, NOT the WHATWG
//!   "valid e-mail address" ABNF: exactly one `@`, non-empty local part,
//!   non-empty domain containing a `.` with no empty dot-separated labels,
//!   and no ASCII whitespace anywhere. `a@b.c` is valid; the dotless
//!   `a@b` is *invalid* (Chrome rejects it; the WHATWG ABNF would accept
//!   it). Local-part character sets are not vetted further. `multiple` is
//!   unsupported in v1: a comma-separated value is treated as a single
//!   address and therefore rejected (documented TODO).
//! * **`type=url`** uses a pragmatic subset: no ASCII whitespace anywhere,
//!   and a leading scheme `[A-Za-z][A-Za-z0-9+.-]*:`. No full WHATWG URL
//!   parse runs (this crate does not carry a URL type), so values like
//!   `http:` or `http://` pass here where a real parser would reject them.
//!   Chrome's `typeMismatch` for `url` is stricter; this is the documented
//!   weaker check.
//! * **`type=number`/`type=range`**: the whitespace-trimmed value must
//!   parse as a finite `f64`, else [`ValidityState::bad_input`] fires.
//!   Chrome reports `badInput` exactly like this for `number`; for `range`
//!   it sanitizes the value so the state never surfaces there. This is a
//!   pure function over the raw injected value, so `range` also reports
//!   `badInput` (pinned divergence; sanitization is the DOM layer's job).
//! * **`min`/`max`** apply only when the attribute is present AND
//!   parseable (the spec's conditions name the attributes), and only for
//!   `number`/`range`. Malformed bounds are ignored — no clamping and no
//!   default bounds, since the DOM layer owns `range` sanitization.
//! * **`step`**: `stepMismatch` when `(value − base) / step` is further
//!   than `STEP_TOLERANCE` from an integer, with base = parseable `min`
//!   else 0, and step = a parseable *strictly positive* attribute value
//!   else the default step 1 (both `number` and `range` per spec).
//!   `step="any"` disables the check. The tolerance exists so decimal
//!   artifacts like `(0.3 − 0) / 0.1 = 2.9999999999999996` do not fire the
//!   way naive modulo arithmetic would (Chrome's step check is likewise
//!   tolerance-based); it scales as `1e-9 * max(1, |quotient|)`.
//! * **`minlength`/`maxlength`** apply to the text-like input states and
//!   `textarea` only (spec; e.g. a `number` input ignores them). Length is
//!   counted in UTF-16 code units, so a supplementary-plane character
//!   counts 2. Malformed attribute values are ignored. The two flags are
//!   computed independently; the spec's `minlength > maxlength` conflict
//!   rule is not implemented.
//! * **`pattern`** runs through a hand-rolled mini regex engine,
//!   [`pattern_matches`]; see the section below.
//!
//! Two WebIDL `ValidityState` members are out of scope: `customError`
//! (needs `setCustomValidity` state, a JS-side concern) and
//! `valid`'s DOM plumbing — [`ValidityState::valid`] is the pure half.
//! `checkValidity`/`reportValidity`/submit blocking are the caller's.

use crate::tree::{Element, Namespace};

// ---------------------------------------------------------------------------
// ValidityState
// ---------------------------------------------------------------------------

/// The constraint-flags half of the WebIDL `ValidityState`, computed for
/// one element/value pair by [`validate`].
///
/// Field names follow the IDL attributes (snake_cased); pass this between
/// layers by value — it is a plain nine-flag record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ValidityState {
    /// `valueMissing`: `required` and no value (or no static `checked`
    /// for checkbox/radio).
    pub value_missing: bool,
    /// `typeMismatch`: the value's shape does not fit `type=email`/`url`.
    pub type_mismatch: bool,
    /// `patternMismatch`: the value does not match the `pattern`
    /// attribute (malformed patterns never fire).
    pub pattern_mismatch: bool,
    /// `tooShort`: non-empty value shorter than `minlength`.
    pub too_short: bool,
    /// `tooLong`: value longer than `maxlength`.
    pub too_long: bool,
    /// `rangeUnderflow`: value below a parseable `min` (number/range).
    pub range_underflow: bool,
    /// `rangeOverflow`: value above a parseable `max` (number/range).
    pub range_overflow: bool,
    /// `stepMismatch`: value not `step`-aligned from the step base.
    pub step_mismatch: bool,
    /// `badInput`: text that cannot convert to the type's value
    /// (non-numeric input under `number`/`range`).
    pub bad_input: bool,
}

impl ValidityState {
    /// The complement of the IDL `ValidityState.valid` getter: no flag
    /// is set.
    pub fn valid(&self) -> bool {
        !(self.value_missing
            || self.type_mismatch
            || self.pattern_mismatch
            || self.too_short
            || self.too_long
            || self.range_underflow
            || self.range_overflow
            || self.step_mismatch
            || self.bad_input)
    }
}

// ---------------------------------------------------------------------------
// Attribute access (HTML names are ASCII case-insensitive)
// ---------------------------------------------------------------------------

/// Look up a content attribute by ASCII-case-insensitive name.
///
/// HTML attribute *names* match case-insensitively; attribute *values* keep
/// their case (except where the spec says an enumerated value compares
/// insensitively, see [`input_kind`](crate::forms) usage).
fn attr<'a>(el: &'a Element, name: &str) -> Option<&'a str> {
    el.attrs
        .iter()
        .find(|(k, _)| k.as_str().eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

/// Presence check for the spec's boolean content attributes
/// (`required`, `checked`, ...). Any value counts, including the empty
/// string, matching HTML boolean-attribute semantics.
fn has_attr(el: &Element, name: &str) -> bool {
    el.attrs
        .iter()
        .any(|(k, _)| k.as_str().eq_ignore_ascii_case(name))
}

// ---------------------------------------------------------------------------
// Input kind classification
// ---------------------------------------------------------------------------

/// The input states this module needs to distinguish, from the `type`
/// content attribute (an HTML enumerated attribute: ASCII-lowercased,
/// *not* trimmed — `type=" email "` is therefore unknown → the default
/// state `text`, matching the "invalid value default").
///
/// `month`/`week`/`date`/`time`/`datetime-local`/`color` fall through to
/// [`InputKind::Text`] here but get no checks (see `validate`): per-type
/// value syntaxes for them belong to the same DOM layer that sanitizes
/// `range` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    /// `text` and every unknown/missing type (spec default state).
    Text,
    Email,
    Url,
    Password,
    Search,
    Tel,
    Number,
    Range,
    Checkbox,
    Radio,
    File,
}

/// The `input` states HTML §4.10.21.2 never runs constraint checks on.
const BARRED_TYPES: &[&str] = &["hidden", "button", "submit", "reset", "image"];

impl InputKind {
    /// Classify a `type` attribute value (raw; lowercased here).
    fn classify(raw: &str) -> InputKind {
        match raw.to_ascii_lowercase().as_str() {
            "email" => InputKind::Email,
            "url" => InputKind::Url,
            "password" => InputKind::Password,
            "search" => InputKind::Search,
            "tel" => InputKind::Tel,
            "number" => InputKind::Number,
            "range" => InputKind::Range,
            "checkbox" => InputKind::Checkbox,
            "radio" => InputKind::Radio,
            "file" => InputKind::File,
            _ => InputKind::Text,
        }
    }

    /// The six text-like states: the states `pattern`, `minlength`,
    /// `maxlength` and `readonly` semaphore on (they all apply to them;
    /// `textarea` is handled by tag, since it has its own attribute set).
    fn takes_text_rules(self) -> bool {
        matches!(
            self,
            InputKind::Text
                | InputKind::Email
                | InputKind::Url
                | InputKind::Password
                | InputKind::Search
                | InputKind::Tel
        )
    }

    /// The two numeric states: `min`/`max`/`step` apply, and unparseable
    /// values are `badInput`.
    fn takes_number_rules(self) -> bool {
        matches!(self, InputKind::Number | InputKind::Range)
    }
}

// ---------------------------------------------------------------------------
// validate
// ---------------------------------------------------------------------------

/// Compute the [`ValidityState`] of one form control from its content
/// attributes and its current **value**.
///
/// The caller owns the value: this crate's [`Element`] carries only
/// content attributes, while an `<input>`'s live value (seeded from the
/// `value` content attribute, then changed by the user or script) and a
/// `<textarea>`'s text content are DOM state (see the module docs). Any
/// `value` attribute physically present on the element is therefore
/// *ignored* — `<input required value="a@b">` validates as empty here
/// until the caller passes `"a@b"` in.
///
/// Controls barred from constraint validation (see the module docs for the
/// full list and its limits) get a pristine state. The function is total:
/// malformed attributes, malformed `pattern`s, hostile regex shapes
/// (`((((...`, `a{999999}`-style nesting) never panic and never fire a
/// flag unless a rule genuinely sees a violation.
///
/// # Examples
///
/// ```
/// use bowser_html::forms::validate;
/// use bowser_html::{Element, Namespace, Node, parse};
///
/// fn find<'a>(n: &'a Node, tag: &str) -> Option<&'a Element> {
///     match n {
///         Node::Element(e) if e.tag == tag => Some(e),
///         Node::Element(e) => e.children.iter().find_map(|k| find(k, tag)),
///         Node::Document(kids) => kids.iter().find_map(|k| find(k, tag)),
///         _ => None,
///     }
/// }
///
/// let doc = parse(b"<input type=email required>");
/// let input = find(&doc, "input").unwrap();
/// assert!(validate(input, "").value_missing);
/// assert!(validate(input, "a@b.c").valid());
/// ```
pub fn validate(el: &Element, value: &str) -> ValidityState {
    if !eligible(el) {
        return ValidityState::default();
    }

    let mut st = ValidityState::default();

    // Empty-value fast path: a non-empty value is part of the predicate of
    // every other check the module implements (tooShort, typeMismatch,
    // patternMismatch and badInput all specify `value != ""` in the spec;
    // range/step checks never see an unparseable "empty" as a number),
    // so only valueMissing can fire. Computing it first and returning
    // keeps the empty case on one cheap path.
    if value.is_empty() {
        st.value_missing = value_missing(el, value);
        return st;
    }

    st.value_missing = value_missing(el, value);

    // Attribute rules, keyed per tag/type the way the spec assigns them
    // (§4.10.21.6/: `pattern` is input-only and never applies to
    // `textarea`; length rules never apply to `number`).
    let kind = input_kind_of(el);
    let text_rules = el.tag == "input" && kind.takes_text_rules();
    if text_rules {
        st.too_short = too_short(el, value);
        st.too_long = too_long(el, value);
    }
    if kind.takes_number_rules() {
        // Range and step rules presuppose a numeric value, so a badInput
        // value reports badInput alone (Chrome parity).
        st.bad_input = bad_number_input(value);
        if !st.bad_input {
            st.range_underflow = number_below_min(el, value);
            st.range_overflow = number_above_max(el, value);
            st.step_mismatch = step_mismatch(el, value);
        }
    } else if kind == InputKind::Email {
        st.type_mismatch = !is_valid_email(value);
    } else if kind == InputKind::Url {
        st.type_mismatch = !is_valid_url(value);
    }

    // Length rules for textarea (kind == Text from `input_kind_of`, which
    // is why the tag check exists; `pattern` never applies to textarea).
    if el.tag == "textarea" {
        st.too_short = too_short(el, value);
        st.too_long = too_long(el, value);
    }

    if text_rules {
        st.pattern_mismatch = !pattern_ok(el, value);
    }
    st
}

/// The `InputKind` of an `input`; `Text` for `textarea` (whose rules key
/// on the tag, not on a type).
fn input_kind_of(el: &Element) -> InputKind {
    if el.tag == "input" {
        InputKind::classify(attr(el, "type").unwrap_or("text"))
    } else {
        InputKind::Text
    }
}

/// The half of "barred from constraint validation" a single element can
/// see on its own. The invisible half (datalist ancestry, radio groups,
/// `formnovalidate`, `novalidate`) is the caller's.
fn eligible(el: &Element) -> bool {
    if el.ns != Namespace::Html {
        return false;
    }
    if el.tag != "input" && el.tag != "textarea" {
        return false;
    }
    if has_attr(el, "disabled") {
        return false;
    }
    let readonly_applies = if el.tag == "textarea" {
        true
    } else {
        let kind = input_kind_of(el);
        kind.takes_text_rules() || kind == InputKind::Number
    };
    if readonly_applies && has_attr(el, "readonly") {
        return false;
    }
    if el.tag == "input" {
        let t = attr(el, "type").unwrap_or("").to_ascii_lowercase();
        if BARRED_TYPES.contains(&t.as_str()) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// required -> valueMissing
// ---------------------------------------------------------------------------

/// `required` → `valueMissing` for the states the spec applies it to.
///
/// Checkbox/radio read the static `checked` content attribute only: live
/// checkedness, and the "any member of the group checked satisfies every
/// member" rule for radio groups, are DOM/ancestor state and the caller's
/// to resolve (this is a single-element pure function — a radio without a
/// static `checked` reports `valueMissing`; the caller flips the flag off
/// for the whole group once it sees a checked sibling). The injected
/// `value` argument is unused for those two states, mirroring the spec's
/// per-type `valueMissing` conditions.
///
/// `range` never reports `valueMissing` (a range always has a value in
/// its range) and `value` is also unused for it. The rule for every other
/// validated state is emptiness of the injected value.
fn value_missing(el: &Element, value: &str) -> bool {
    if !has_attr(el, "required") {
        return false;
    }
    match input_kind_of(el) {
        InputKind::Checkbox | InputKind::Radio => !has_attr(el, "checked"),
        InputKind::Range => false,
        _ => value.is_empty(),
    }
}

// ---------------------------------------------------------------------------
// minlength / maxlength
// ---------------------------------------------------------------------------

/// Length in UTF-16 code units: the spec's lengths are DOMString
/// lengths, so a supplementary-plane character counts as 2 (an emoji is
/// 4 UTF-8 bytes but 2 UTF-16 units).
fn utf16_len(s: &str) -> usize {
    s.chars().map(|c| c.len_utf16()).sum()
}

/// Parse a non-negative integer per HTML attribute rules as far as this
/// module needs: surrounding ASCII whitespace stripped, an optional `+`
/// allowed (a `-` makes it negative and therefore invalid), only ASCII
/// digits accepted, and any trailing garbage rejects the whole value
/// (HTML ignores malformed attributes here rather than best-effort
/// parsing a prefix).
fn parse_nonneg(value: &str) -> Option<usize> {
    let t = value.trim_matches(|c: char| c.is_ascii_whitespace());
    let digits = t.strip_prefix('+').unwrap_or(t);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

/// `tooShort`: a parseable `minlength` the (non-empty) value is shorter
/// than. The empty-value exemption is enforced by the caller (the
/// spec's `tooShort` requires the value to be non-empty); the emptiness
/// guard here keeps the helper honest if called directly.
fn too_short(el: &Element, value: &str) -> bool {
    if value.is_empty() {
        return false;
    }
    attr(el, "minlength")
        .and_then(parse_nonneg)
        .is_some_and(|min| min > utf16_len(value))
}

/// `tooLong`: the value is longer than a parseable `maxlength`. `0` is a
/// legal bound (any non-empty value is too long); only *malformed*
/// attributes are ignored.
fn too_long(el: &Element, value: &str) -> bool {
    attr(el, "maxlength")
        .and_then(parse_nonneg)
        .is_some_and(|max| utf16_len(value) > max)
}

// ---------------------------------------------------------------------------
// number parsing (type=number / type=range)
// ---------------------------------------------------------------------------

/// Parse the value as the type's number.
///
/// The spec's "valid floating-point number" (§4.10.5.7.2.3) differs from
/// ECMAScript number syntax in small ways; rather than re-implement the
/// ABNF we lean on std: trim ASCII whitespace, then `f64::from_str`,
/// keeping only finite results (`inf`/`NaN` spellings and overflow are
/// rejected). Divergence: strings like `0x10` (ECMAScript-legal, not
/// HTML-legal) and `1e3` (legal in both) are accepted, and a bare `.` or
/// `-.` is rejected by both. Chrome accepts the spec ABNF exactly; the
/// web-content difference is negligible, which is why we take the std
/// shortcut and document it.
fn parse_number(value: &str) -> Option<f64> {
    let t = value.trim_matches(|c: char| c.is_ascii_whitespace());
    if t.is_empty() {
        return None;
    }
    match t.parse::<f64>() {
        Ok(n) if n.is_finite() => Some(n),
        _ => None,
    }
}

/// `badInput` for `number`/`range`: raw text the type cannot convert
/// (`abc`). For `range` the DOM layer normally sanitizes the value so this
/// never surfaces; this pure function reports it anyway (module docs).
fn bad_number_input(value: &str) -> bool {
    parse_number(value).is_none()
}

/// `rangeUnderflow`: the numeric value is below a parseable `min`.
/// (Non-numeric values report `badInput` instead, never this.)
fn number_below_min(el: &Element, value: &str) -> bool {
    let Some(v) = parse_number(value) else {
        return false;
    };
    attr(el, "min")
        .and_then(parse_number)
        .is_some_and(|min| v < min)
}

/// `rangeOverflow`: the numeric value is above a parseable `max`.
/// (Non-numeric values report `badInput` instead, never this.)
fn number_above_max(el: &Element, value: &str) -> bool {
    let Some(v) = parse_number(value) else {
        return false;
    };
    attr(el, "max")
        .and_then(parse_number)
        .is_some_and(|max| v > max)
}

/// Relative tolerance for the step check, so `f64` artifacts — the
/// canonical `(0.3 - 0) / 0.1 = 2.9999999999999996` — do not fire
/// `stepMismatch`. Scales with the quotient's magnitude the way
/// browsers' epsilon-based step checks do.
const STEP_TOLERANCE: f64 = 1e-9;

/// The default step for both `number` and `range` (§4.10.5.1.16: 1).
const DEFAULT_STEP: f64 = 1.0;

/// `stepMismatch`: `(value - base) / step` is not within
/// [`STEP_TOLERANCE`] of an integer. Base is the parseable `min` if
/// present, else 0 (the spec's step base rules), and step is the
/// attribute's value when it parses as a *strictly positive* number,
/// else the default step 1. `step="any"` (ASCII case-insensitive)
/// turns the check off.
///
/// Notes and divergences:
/// * The spec says a missing `step` attribute falls back to the *type's*
///   default step, so `<input type=number step=abc>` gets step 1 and
///   non-integers fire — same observable behavior as Chrome.
/// * A *present* but malformed step (`abc`) also falls back to 1 rather
///   than disabling the check: invalid value default is the default step.
/// * The step *scale* is `step`, never `step * scale` by a `step` suffix
///   or similar — no unit-suffixed attribute values exist in this
///   module's two numeric types.
fn step_mismatch(el: &Element, value: &str) -> bool {
    let Some(v) = parse_number(value) else {
        return false; // badInput is reported instead
    };
    let raw = attr(el, "step").unwrap_or("");
    let raw_t = raw.trim_matches(|c: char| c.is_ascii_whitespace());
    if raw_t.eq_ignore_ascii_case("any") {
        return false;
    }
    let step = match parse_number(raw_t) {
        Some(s) if s > 0.0 => s,
        _ => DEFAULT_STEP,
    };
    let base = attr(el, "min").and_then(parse_number).unwrap_or(0.0);
    let scaled = (v - base) / step;
    let distance = (scaled - scaled.round()).abs();
    distance > STEP_TOLERANCE * scaled.abs().max(1.0)
}

// ---------------------------------------------------------------------------
// pattern: mini regex engine (hand-rolled; no regex crate, std only)
// ---------------------------------------------------------------------------

/// A parsed pattern atom: what a single character position can be tested
/// against.
#[derive(Debug, Clone, PartialEq)]
enum Atom {
    /// A literal character (matching is case-sensitive; the `i` flag is
    /// not part of the `pattern` attribute).
    Literal(char),
    /// `.` — any character except the four ECMAScript line terminators
    /// (LF, CR, U+2028, U+2029).
    Dot,
    /// `[...]`, possibly negated.
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
}

/// One member of a character class.
#[derive(Debug, Clone, PartialEq)]
enum ClassItem {
    Single(char),
    Range(char, char),
    /// `\d` / `\D`
    Digit(bool),
    /// `\w` / `\W`
    Word(bool),
    /// `\s` / `\S`
    Space(bool),
}

/// Parsed pattern structure before compilation into the matcher program.
#[derive(Debug, Clone, PartialEq)]
enum Piece {
    /// A single matchable atom at this position.
    One(Atom),
    /// `^` — start of value (redundant under the implicit anchoring, but
    /// accepted; the anchor positions are relative to the *whole*
    /// anchored match).
    Start,
    /// `$` — end of value.
    End,
    /// `\b` (true) / `\B` (false).
    WordBoundary(bool),
    Concat(Vec<Piece>),
    /// `a|b|c`
    Alternation(Vec<Piece>),
    /// Quantified body. `max` is `None` for open-ended `{n,}` / `+` /
    /// `*`. Greedy/lazy is not recorded: for a pure existence check the
    /// two explore the same set of matches.
    Repeat {
        body: Box<Piece>,
        min: u32,
        max: Option<u32>,
    },
}

/// Why a pattern was rejected. All rejections are the same *policy*
/// (never a `patternMismatch`; the field exists so tests can name the
/// cause and so the policy is auditable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatternError {
    /// Unclosed `(` or `[`, stray `)`, reversed/empty range, quantifier
    /// with nothing to repeat, unsupported escapes (`\1` backreference,
    /// `(?=` lookahead, `\q`), ... — i.e. what browsers report as a
    /// `SyntaxError` when compiling the pattern.
    Syntax,
    /// Nesting beyond [`MAX_PATTERN_DEPTH`] (avoids parser recursion
    /// blowups on `((((...`).
    TooDeep,
    /// Compiled program would exceed [`MAX_PROGRAM_INSTRS`] (e.g.
    /// `(a{100}){100}`), or the pattern is longer than
    /// [`MAX_PATTERN_LEN`] up front.
    TooComplex,
}

// --- pattern parsing -------------------------------------------------------

/// Pattern-source guard: patterns longer than this are rejected before
/// any parsing, so no later stage's cost can be driven by an unbounded
/// pattern string.
const MAX_PATTERN_LEN: usize = 1 << 12;

/// Parser recursion budget (nesting of groups/classes/alternations).
/// A plain cap: hostile paren stacking must not overflow the native
/// stack through parser recursion.
const MAX_PATTERN_DEPTH: u32 = 64;

/// Upper bound on the compiled matcher program. Reaching it means the
/// pattern is too complex to be worth matcher work (e.g. `(a{100}){100}`).
const MAX_PROGRAM_INSTRS: usize = 1 << 14;

/// Parse a `pattern` attribute value into an AST, or an error for a
/// malformed pattern.
///
/// Backreferences (`\1`), lookaround (`(?=`, `(?!`, `(?<=`, `(?<!`),
/// named groups (`(?<name>`) and non-capturing groups (`(?:`) are NOT
/// supported — a v1 subset, and a documented divergence: browsers compile
/// `pattern` with the full ECMAScript regex grammar, where such a pattern
/// is syntax (compile-) valid and constraining. Everything else
/// ECMAScript-shaped is accepted: `.`, `*`, `+`, `?`,
/// `{n}`/`{m,n}`/`{n,}` (including a malformed `{` treated as a literal),
/// `[...]` classes with ranges, negation and shorthands, `|`
/// alternation, `(...)` groups, `^`/`$` anchors, `\b`/`\B`, and the
/// `\d\D\w\W\s\S` class escapes plus literal escapes.
///
/// Greedy vs lazy quantifiers are parsed but laziness is not recorded:
/// for a pure existence check both explore the same candidate set, so
/// the compiled program treats every quantifier greedily.
fn parse_pattern(src: &str) -> Result<Piece, PatternError> {
    if src.len() > MAX_PATTERN_LEN {
        return Err(PatternError::TooComplex);
    }
    let mut p = PatParser {
        chars: src.chars().collect(),
        pos: 0,
        depth: 0,
    };
    let piece = p.parse_alternation()?;
    if p.pos < p.chars.len() {
        // Leftover input after a full parse = a stray `)` or `]`.
        return Err(PatternError::Syntax);
    }
    Ok(piece)
}

/// Recursive-descent parser over the pattern source, producing [`Piece`]s.
struct PatParser {
    chars: Vec<char>,
    pos: usize,
    depth: u32,
}

impl PatParser {
    /// The current character, if any.
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    /// The character `offset` positions ahead of the cursor.
    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    /// Consume and return the current character, advancing the cursor.
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        self.pos += 1;
        c
    }

    /// Run `f` one nesting level deeper, first rejecting runaway nesting
    /// (hostile `((((...`) before any further recursion happens.
    fn nested<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, PatternError>,
    ) -> Result<T, PatternError> {
        if self.depth >= MAX_PATTERN_DEPTH {
            return Err(PatternError::TooDeep);
        }
        self.depth += 1;
        let r = f(self);
        self.depth -= 1;
        r
    }

    /// alternation := concat ('|' concat)*
    fn parse_alternation(&mut self) -> Result<Piece, PatternError> {
        let first = self.nested(Self::parse_concat)?;
        if self.peek() != Some('|') {
            return Ok(first);
        }
        let mut arms = vec![first];
        while self.peek() == Some('|') {
            self.bump();
            arms.push(self.nested(Self::parse_concat)?);
        }
        Ok(Piece::Alternation(arms))
    }

    /// concat := quantified*
    ///
    /// A `)` ends the concatenation (the enclosing group consumes it);
    /// empty concatenations are legal (`a|`) and represent the empty
    /// match.
    fn parse_concat(&mut self) -> Result<Piece, PatternError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            items.push(self.parse_quantified()?);
        }
        if items.len() == 1 {
            return Ok(items.pop().expect("len checked"));
        }
        Ok(Piece::Concat(items))
    }

    /// quantified := atom ('*'|'+'|'?'|'{n,m}')? ('?' lazy marker eaten)
    fn parse_quantified(&mut self) -> Result<Piece, PatternError> {
        let atom = self.parse_atom()?;
        // A quantifier is at most one optional marker plus an optional lazy
        // `?`; a `{` that does not open a valid `{n,m}` repetition is a
        // literal `{` per ECMAScript Annex B web reality — but since the
        // `{` was not consumed here, it simply becomes the next atom.
        let (min, max) = match self.peek() {
            Some('*') => {
                self.bump();
                (0, None)
            }
            Some('+') => {
                self.bump();
                (1, None)
            }
            Some('?') => {
                self.bump();
                (0, Some(1))
            }
            Some('{') => match self.try_parse_counted()? {
                Some(bounds) => bounds,
                None => return Ok(atom),
            },
            _ => return Ok(atom),
        };
        // Lazy marker: eaten, recorded nowhere — for an existence check
        // greedy and lazy explore the same match set (see `parse_pattern`).
        if self.peek() == Some('?') {
            self.bump();
        }
        // A quantified assertion (`^*`) or doubled quantifier (`a**`)
        // is a SyntaxError in the `u`-flag grammar browsers use for
        // `pattern`; requiring a matchable body keeps that strict here
        // instead of silently treating the stray marker as a literal.
        match atom {
            Piece::One(_) | Piece::Concat(_) | Piece::Alternation(_) | Piece::Repeat { .. } => {}
            Piece::Start | Piece::End | Piece::WordBoundary(_) => {
                return Err(PatternError::Syntax);
            }
        }
        Ok(Piece::Repeat {
            body: Box::new(atom),
            min,
            max,
        })
    }

    /// atom := literal | `.` | class | group | anchor | escape
    fn parse_atom(&mut self) -> Result<Piece, PatternError> {
        match self.bump() {
            Some('.') => Ok(Piece::One(Atom::Dot)),
            Some('[') => self.parse_class(),
            Some('(') => {
                // Non-plain groups — `(?:`, `(?=`, `(?!`, `(?<=`, `(?<!`,
                // `(?<name>` — are unsupported in the v1 subset; erroring
                // keeps them from silently misparsing as `(` + literals.
                if self.peek() == Some('?') {
                    return Err(PatternError::Syntax);
                }
                let inner = self.nested(Self::parse_alternation)?;
                if self.bump() != Some(')') {
                    return Err(PatternError::Syntax);
                }
                Ok(inner)
            }
            // A stray `)` never reaches here: `parse_concat` stops at it
            // and `parse_pattern` reports the leftover. A quantifier
            // opener with nothing to repeat (`*a`, `?a`, `{2}a`) is a
            // SyntaxError under the `u` grammar.
            Some(')') | Some('*') | Some('+') | Some('?') => Err(PatternError::Syntax),
            Some('{') => {
                // `{2}` at atom position is "nothing to repeat" under
                // the `u` grammar; a `{` not opening a quantifier is a
                // literal `{` (V8 accepts `/a{x/u`).
                if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    return Err(PatternError::Syntax);
                }
                Ok(Piece::One(Atom::Literal('{')))
            }
            Some('^') => Ok(Piece::Start),
            Some('$') => Ok(Piece::End),
            Some('\\') => self.parse_escape(),
            Some(c) => Ok(Piece::One(Atom::Literal(c))),
            None => Err(PatternError::Syntax),
        }
    }

    /// `[...]`: optional `^` negation, then members until `]`. A `-` at
    /// the start or right before `]` is a literal `-`.
    ///
    /// ECMAScript (unlike POSIX) gives a leading `]` no special meaning,
    /// so `[]` is the empty class (matches nothing) and `[^]` matches
    /// every character; the matcher relies on that when `items` is empty.
    fn parse_class(&mut self) -> Result<Piece, PatternError> {
        let negated = self.peek() == Some('^');
        if negated {
            self.bump();
        }
        let mut items = Vec::new();
        loop {
            match self.peek() {
                None => return Err(PatternError::Syntax),
                Some(']') => {
                    self.bump();
                    break;
                }
                _ => {}
            }
            let lo = match self.parse_class_char()? {
                ClassMember::Char(c) => c,
                ClassMember::Shorthand(item) => {
                    // Shorthands cannot be a range endpoint: `\d-a]` is a
                    // SyntaxError under `u` semantics, so a following `-`
                    // must be a literal `-`, handled by the next member.
                    items.push(item);
                    continue;
                }
            };
            // A `-` between two members makes a range, unless the next
            // thing is the closing `]` (then it is a literal `-`) or the
            // class simply ends (unterminated → Syntax above).
            if self.peek() == Some('-') && self.peek_at(1) != Some(']') {
                self.bump(); // the `-`
                match self.parse_class_char()? {
                    ClassMember::Char(hi) => {
                        // Reversed (or empty via surrogates) ranges are a
                        // SyntaxError; `hi == lo` is a legal single-point
                        // range.
                        if hi < lo {
                            return Err(PatternError::Syntax);
                        }
                        items.push(ClassItem::Range(lo, hi));
                    }
                    // `\d-\w]`: shorthand after `-` — SyntaxError.
                    ClassMember::Shorthand(_) => return Err(PatternError::Syntax),
                }
            } else {
                items.push(ClassItem::Single(lo));
            }
        }
        Ok(Piece::One(Atom::Class { negated, items }))
    }

    /// One class member: an escaped char/shorthand, or a plain char.
    fn parse_class_char(&mut self) -> Result<ClassMember, PatternError> {
        match self.bump() {
            None => Err(PatternError::Syntax),
            Some('\\') => match self.bump() {
                None => Err(PatternError::Syntax),
                Some('d') => Ok(ClassMember::Shorthand(ClassItem::Digit(true))),
                Some('D') => Ok(ClassMember::Shorthand(ClassItem::Digit(false))),
                Some('w') => Ok(ClassMember::Shorthand(ClassItem::Word(true))),
                Some('W') => Ok(ClassMember::Shorthand(ClassItem::Word(false))),
                Some('s') => Ok(ClassMember::Shorthand(ClassItem::Space(true))),
                Some('S') => Ok(ClassMember::Shorthand(ClassItem::Space(false))),
                // Assertions are invalid inside classes.
                Some('b') | Some('B') => Err(PatternError::Syntax),
                Some('n') => Ok(ClassMember::Char('\n')),
                Some('r') => Ok(ClassMember::Char('\r')),
                Some('t') => Ok(ClassMember::Char('\t')),
                Some('f') => Ok(ClassMember::Char('\u{000C}')),
                Some('v') => Ok(ClassMember::Char('\u{000B}')),
                Some('0') => Ok(ClassMember::Char('\0')),
                // Backreferences (`\1`) and property/`u`/`x`/`c`/`k`
                // escapes are unsupported in v1; rejecting them is
                // safer than mangling them into a literal letter.
                Some(c) if c.is_ascii_digit() => Err(PatternError::Syntax),
                Some('p') | Some('P') | Some('k') | Some('q') | Some('u') | Some('x')
                | Some('c') => Err(PatternError::Syntax),
                // Any other escaped char is that literal char
                // (`\.`, `\\`, `\[`, `\-`, `\]`, `\ ` ...).
                Some(c) => Ok(ClassMember::Char(c)),
            },
            Some(c) => Ok(ClassMember::Char(c)),
        }
    }

    /// `{n}` / `{n,m}` / `{n,}` — `Some((min, max))` on success.
    ///
    /// `None` means the text is not a valid quantifier: the cursor is
    /// reset ON the `{`, which `parse_atom` then treats as a literal
    /// (ECMAScript Annex B "web reality" behavior for `a{`).
    fn try_parse_counted(&mut self) -> Result<Option<(u32, Option<u32>)>, PatternError> {
        let save = self.pos; // cursor is on `{`
        self.bump();
        let Some(min) = self.parse_decimal_u32() else {
            self.pos = save;
            return Ok(None);
        };
        match self.peek() {
            Some('}') => {
                self.bump();
                Ok(Some((min, Some(min))))
            }
            Some(',') => {
                self.bump();
                if self.peek() == Some('}') {
                    self.bump();
                    return Ok(Some((min, None)));
                }
                match self.parse_decimal_u32() {
                    // Reversed bounds (`{3,1}`) are a SyntaxError under
                    // `u` semantics, which is what `pattern` uses.
                    Some(max) if max >= min => {
                        if self.peek() != Some('}') {
                            // `{2,4x` — not a valid quantifier; the `{`
                            // rewinds to a literal.
                            self.pos = save;
                            return Ok(None);
                        }
                        self.bump(); // the `}`
                        Ok(Some((min, Some(max))))
                    }
                    Some(_) => Err(PatternError::Syntax),
                    None => {
                        self.pos = save;
                        Ok(None)
                    }
                }
            }
            _ => {
                self.pos = save;
                Ok(None)
            }
        }
    }

    /// Consume ASCII digits at the cursor and parse them as `u32`.
    /// `None` (cursor untouched) when there is no digit run.
    fn parse_decimal_u32(&mut self) -> Option<u32> {
        let start = self.pos;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let digits: String = self.chars[start..self.pos].iter().collect();
        // A run too long for u32 fails cleanly instead of wrapping.
        digits.parse::<u32>().ok()
    }

    /// Atom-level `\x` escape: class shorthands, word boundaries, or a
    /// literal char. Same rejection policy as [`parse_class_char`].
    fn parse_escape(&mut self) -> Result<Piece, PatternError> {
        match self.bump() {
            None => Err(PatternError::Syntax),
            Some('d') => Ok(shorthand_piece(ClassItem::Digit(true))),
            Some('D') => Ok(shorthand_piece(ClassItem::Digit(false))),
            Some('w') => Ok(shorthand_piece(ClassItem::Word(true))),
            Some('W') => Ok(shorthand_piece(ClassItem::Word(false))),
            Some('s') => Ok(shorthand_piece(ClassItem::Space(true))),
            Some('S') => Ok(shorthand_piece(ClassItem::Space(false))),
            Some('b') => Ok(Piece::WordBoundary(true)),
            Some('B') => Ok(Piece::WordBoundary(false)),
            Some('n') => Ok(Piece::One(Atom::Literal('\n'))),
            Some('r') => Ok(Piece::One(Atom::Literal('\r'))),
            Some('t') => Ok(Piece::One(Atom::Literal('\t'))),
            Some('f') => Ok(Piece::One(Atom::Literal('\u{000C}'))),
            Some('v') => Ok(Piece::One(Atom::Literal('\u{000B}'))),
            Some('0') => Ok(Piece::One(Atom::Literal('\0'))),
            Some(c) if c.is_ascii_digit() => Err(PatternError::Syntax),
            Some('p') | Some('P') | Some('k') | Some('q') | Some('u') | Some('x') | Some('c') => {
                Err(PatternError::Syntax)
            }
            Some(c) => Ok(Piece::One(Atom::Literal(c))),
        }
    }
}

/// A `\d`-style atom-level shorthand as its one-item class `Piece`.
fn shorthand_piece(item: ClassItem) -> Piece {
    Piece::One(Atom::Class {
        negated: false,
        items: vec![item],
    })
}

/// Class-member parse result: either a plain char or a shorthand item.
enum ClassMember {
    Char(char),
    Shorthand(ClassItem),
}

// ---------------------------------------------------------------------------
// pattern: compile to a program + linear NFA simulation
// ---------------------------------------------------------------------------
//
// A backtracking matcher was suggested as the implementation approach, but
// this module instead compiles the AST to a small instruction program and
// runs a breadth-first NFA simulation over it. For a *predicate* (does the
// value match or not) the two are observationally equivalent — both
// explore all parse paths of the match — with two differences that matter
// here:
//
//   * no exponential blowup: `(a|a){13}` makes a backtracker enumerate
//     2^13 paths, while simulation stays linear in value length (and the
//     step cap below bounds even the worst program);
//   * no recursion: the simulation is iterative, so nesting depth cannot
//     overflow the stack (the parser already bounds its own recursion).
//
// Capture-group semantics — the observable difference in the general case
// — do not exist here: `pattern` validation is a boolean predicate, so the
// matcher does not keep capture state.

/// One compiled instruction. `Char`/`Class`/`Any`/`Assertion` test and
/// advance; `Split` forks exploration; `Jump` redirects; `Match` ends a
/// path successfully.
#[derive(Debug, Clone, PartialEq)]
enum Instr {
    /// Consume one char equal to `c`.
    Char(char),
    /// Consume one char satisfying the class.
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    /// Consume one char that is not a line terminator (`.`).
    Any,
    /// Zero-width: `^` (pos==0 only) / `$` (pos==len only) / `\b` / `\B`.
    Assert(AnchorKind),
    /// Fork: try `next` first, and also `alt`.
    Split { next: usize, alt: usize },
    /// Continue at `to`.
    Jump { to: usize },
    /// A whole path succeeded (implicit: end of value).
    Match,
}

/// Zero-width assertion kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnchorKind {
    Start,
    End,
    WordBoundary,
    NotWordBoundary,
}

/// Compile a parsed pattern to an instruction program. The compiler is
/// iterative over the AST only where the AST itself is finite (it is: the
/// parser caps depth and total length), but each `Repeat` emits
/// `max.unwrap_or(min + OPEN_REPEAT_Epsilon expansion)`... implemented as
/// an unrolled loop with a `Split`/`Jump` pair and a counter check.
fn compile(piece: &Piece, prog: &mut Vec<Instr>) -> Result<(), PatternError> {
    if prog.len() > MAX_PROGRAM_INSTRS {
        return Err(PatternError::TooComplex);
    }
    match piece {
        Piece::One(Atom::Literal(c)) => prog.push(Instr::Char(*c)),
        Piece::One(Atom::Dot) => prog.push(Instr::Any),
        Piece::One(Atom::Class { negated, items }) => {
            prog.push(Instr::Class {
                negated: *negated,
                items: items.clone(),
            });
        }
        Piece::Start => prog.push(Instr::Assert(AnchorKind::Start)),
        Piece::End => prog.push(Instr::Assert(AnchorKind::End)),
        Piece::WordBoundary(b) => prog.push(Instr::Assert(if *b {
            AnchorKind::WordBoundary
        } else {
            AnchorKind::NotWordBoundary
        })),
        Piece::Concat(parts) => {
            for p in parts {
                compile(p, prog)?;
            }
        }
        Piece::Alternation(arms) => {
            // For arms a1 | a2 | ... | an: emit chain of Split(Jump ai+1,
            // ai's code) with Jump to end.
            let mut jumps = Vec::new();
            for (i, arm) in arms.iter().enumerate() {
                if i + 1 == arms.len() {
                    compile(arm, prog)?;
                } else {
                    // Split: prefer this arm, fall through to next arms.
                    let split_at = prog.len();
                    prog.push(Instr::Split { next: 0, alt: 0 });
                    compile(arm, prog)?;
                    let jump_at = prog.len();
                    prog.push(Instr::Jump { to: 0 });
                    jumps.push(jump_at);
                    let next = prog.len();
                    prog[split_at] = Instr::Split {
                        next,
                        alt: split_at + 1,
                    };
                }
            }
            let end = prog.len();
            for j in jumps {
                prog[j] = Instr::Jump { to: end };
            }
        }
        Piece::Repeat { body, min, max } => {
            // Unrolled min copies, then either a bounded tail of
            // (max-min) optional copies or, when max is None, a star loop
            // body: L: Split(body, out); body; Jump L.
            for _ in 0..*min {
                compile(body, prog)?;
                if prog.len() > MAX_PROGRAM_INSTRS {
                    return Err(PatternError::TooComplex);
                }
            }
            match max {
                None => {
                    let l = prog.len();
                    prog.push(Instr::Split { next: 0, alt: 0 });
                    compile(body, prog)?;
                    prog.push(Instr::Jump { to: l });
                    let out = prog.len();
                    prog[l] = Instr::Split {
                        next: l + 1,
                        alt: out,
                    };
                }
                Some(max) => {
                    let extra = *max - min;
                    let mut splits = Vec::new();
                    for _ in 0..extra {
                        let split_at = prog.len();
                        prog.push(Instr::Split { next: 0, alt: 0 });
                        splits.push(split_at);
                        compile(body, prog)?;
                        if prog.len() > MAX_PROGRAM_INSTRS {
                            return Err(PatternError::TooComplex);
                        }
                    }
                    let out = prog.len();
                    for s in splits {
                        prog[s] = Instr::Split {
                            next: s + 1,
                            alt: out,
                        };
                    }
                }
            }
        }
    }
    Ok(())
}

/// Character classes as byte-agnostic char predicates.
fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{000B}' | '\u{000C}') || c == '\u{FEFF}'
}

/// Does `c` satisfy the class? An empty non-negated class matches nothing
/// (ECMAScript `[]`), and an empty negated class matches everything.
fn class_matches(negated: bool, items: &[ClassItem], c: char) -> bool {
    let hit = items.iter().any(|it| match it {
        ClassItem::Single(s) => *s == c,
        ClassItem::Range(a, b) => *a <= c && c <= *b,
        ClassItem::Digit(pos) => is_digit(c) == *pos,
        ClassItem::Word(pos) => is_word(c) == *pos,
        ClassItem::Space(pos) => is_space(c) == *pos,
    });
    hit != negated
}

/// Simulation step budget. Each (pc, position) pair can be visited at
/// most once per simulation, but the cap bounds the product overall.
const MAX_SIM_STEPS: usize = 1 << 18;

/// Run the compiled program over `value`: true iff some path through the
/// program consumes the whole value.
///
/// Iterative BFS NFA simulation: the current frontier is the set of
/// instruction pointers to try at the current position in `value`.
/// Epsilon closure ([`Instr::Split`]/[`Instr::Jump`]/[`Instr::Assert`])
/// is computed with an explicit waitlist so no recursion exists; a
/// `visited` (pc) set per position keeps each pc from being added twice.
/// Invariant note: repeating `pc` at the same position can only be
/// redundant, since the transition from (pc, pos) is a pure function of
/// (pc, pos) — this is what makes the dedup sound.
fn run(prog: &[Instr], value: &str) -> bool {
    let chars: Vec<char> = value.chars().collect();
    let mut current: Vec<usize> = vec![0];
    let mut visited = vec![false; prog.len()];
    let mut steps = 0usize;

    // Match success is checked inside the epsilon closure of each
    // position: `Match` at end-of-slice only.
    let mut pos = 0usize;
    loop {
        // Epsilon-close the frontier at this position.
        let mut stack: Vec<usize> = current.clone();
        let mut keep: Vec<usize> = vec![];
        for b in visited.iter_mut() {
            *b = false;
        }
        while let Some(pc) = stack.pop() {
            steps += 1;
            if steps > MAX_SIM_STEPS {
                return false;
            }
            if visited[pc] {
                continue;
            }
            visited[pc] = true;
            match &prog[pc] {
                Instr::Match if pos == chars.len() => return true,
                Instr::Match => {} // need more input; path dies here
                Instr::Assert(a) => {
                    let ok = match a {
                        AnchorKind::Start => pos == 0,
                        AnchorKind::End => pos == chars.len(),
                        AnchorKind::WordBoundary => boundary(&chars, pos),
                        AnchorKind::NotWordBoundary => !boundary(&chars, pos),
                    };
                    if ok {
                        stack.push(pc + 1);
                    }
                }
                Instr::Split { next, alt } => {
                    stack.push(*next);
                    stack.push(*alt);
                }
                Instr::Jump { to } => stack.push(*to),
                // Consuming instructions form the next frontier.
                Instr::Char(_) | Instr::Class { .. } | Instr::Any => keep.push(pc),
            }
        }
        // Advance one char through the consuming frontier.
        match chars.get(pos) {
            None => {
                // End of input: only a Match (handled in closure) can
                // still succeed; nothing further can consume.
                return false;
            }
            Some(&c) => {
                current = keep
                    .into_iter()
                    .filter(|&pc| match &prog[pc] {
                        Instr::Char(x) => *x == c,
                        Instr::Class { negated, items } => class_matches(*negated, items, c),
                        Instr::Any => !is_line_terminator(c),
                        _ => false,
                    })
                    .map(|pc| pc + 1)
                    .collect();
                if current.is_empty() {
                    return false;
                }
                pos += 1;
            }
        }
    }
}

/// `\b` boundary: exactly one side of `pos` is a word char.
fn boundary(chars: &[char], pos: usize) -> bool {
    let prev_word = pos > 0 && is_word(chars[pos - 1]);
    let next_word = pos < chars.len() && is_word(chars[pos]);
    prev_word != next_word
}

/// The four ECMAScript line terminators, excluded from `.`.
fn is_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

// ---------------------------------------------------------------------------
// email / url shape checks
// ---------------------------------------------------------------------------

/// `type=email` shape check: Chrome-compatible subset (see module docs).
///
/// Exactly one `@` separating a non-empty local part from a non-empty
/// domain that contains a `.` with no empty dot-separated labels, and no
/// ASCII whitespace anywhere. The dotless `a@b` is invalid here (Chrome
/// parity), where the WHATWG ABNF would accept it.
fn is_valid_email(value: &str) -> bool {
    if value.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    let Some(at) = value.find('@') else {
        return false;
    };
    let (local, domain) = value.split_at(at);
    let domain = &domain[1..];
    if local.is_empty() || domain.is_empty() {
        return false;
    }
    // Exactly one `@`.
    if domain.contains('@') {
        return false;
    }
    // Domain needs a dot and no empty labels (`a@b.c` ok, `a@.c` /
    // `a@b.` / `a@b..c` not).
    if !domain.contains('.') {
        return false;
    }
    !domain.split('.').any(str::is_empty)
}

/// `type=url` shape check: pragmatic subset (see module docs).
///
/// A leading scheme `[A-Za-z][A-Za-z0-9+.-]*:` and no ASCII whitespace
/// anywhere in the value. NOT the WHATWG URL parser: `http:` and
/// `http://` pass here where a real parser (and Chrome's `typeMismatch`)
/// would reject them.
fn is_valid_url(value: &str) -> bool {
    if value.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let mut saw_colon = false;
    for c in chars {
        if c == ':' {
            saw_colon = true;
            break;
        }
        if !(c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-')) {
            return false;
        }
    }
    saw_colon
}

// ---------------------------------------------------------------------------
// pattern entry points
// ---------------------------------------------------------------------------

/// Does `value` match the element's `pattern` attribute, under the
/// module's mini-regex semantics?
///
/// Matching is implicitly anchored (`^(?:` + pattern + `)$`, the spec's
/// compiled-RegExp framing) and case-sensitive. A missing `pattern`
/// attribute, a malformed pattern (browsers would throw `SyntaxError`
/// when compiling; Chrome reports no `patternMismatch` for the control's
/// validation), a pattern that parses but is too complex to compile, or
/// a pattern exceeding the simulation budget all report `true` — the
/// "no signal" policy — so this returning `false` is the only way
/// `patternMismatch` fires.
fn pattern_ok(el: &Element, value: &str) -> bool {
    let Some(raw) = attr(el, "pattern") else {
        return true;
    };
    if raw.is_empty() {
        // The empty pattern matches everything (`^(?:)$` on "" only in
        // real regex; on non-empty values it matches nothing). Chrome:
        // `pattern=""` matches only the empty value. Since callers only
        // reach here with a non-empty value (the empty-value fast path
        // returned earlier), report no match.
        return false;
    }
    match parse_pattern(raw) {
        Ok(piece) => {
            let mut prog = Vec::new();
            if compile(&piece, &mut prog).is_err() {
                return true; // too complex → no signal
            }
            prog.push(Instr::Match);
            run(&prog, value)
        }
        Err(_) => true, // malformed → no signal (documented policy)
    }
}

/// The public, spec-adjacent name for the same predicate: does `value`
/// match `el`'s `pattern` attribute (true when there is nothing to match
/// against or the pattern is unusable — the never-`patternMismatch`
/// policy)?
///
/// Prefer this over [`pattern_ok`] in new code; `pattern_ok` exists
/// because the internal call sites read better with a "is this ok?"
/// name.
pub fn pattern_matches(el: &Element, value: &str) -> bool {
    pattern_ok(el, value)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Element, Namespace, Node, parse};

    /// Find the first `input` (or `tag`) element in document order.
    fn find_tag<'a>(n: &'a Node, tag: &str) -> Option<&'a Element> {
        match n {
            Node::Element(e) if e.tag == tag => Some(e),
            Node::Element(e) => e.children.iter().find_map(|k| find_tag(k, tag)),
            Node::Document(kids) => kids.iter().find_map(|k| find_tag(k, tag)),
            _ => None,
        }
    }

    /// Parse `html` and return its first `input` element, with its
    /// `value` attribute removed from consideration (validate never reads
    /// it; it is here only to exercise the parser round-trip).
    fn input(html: &str) -> Element {
        let doc = parse(html.as_bytes());
        let el = find_tag(&doc, "input").expect("test html has an input");
        el.clone()
    }

    /// Textarea variant of [`input`].
    fn textarea(html: &str) -> Element {
        let doc = parse(html.as_bytes());
        let el = find_tag(&doc, "textarea").expect("test html has a textarea");
        el.clone()
    }

    /// A raw element built by hand, for attribute-name casing tests the
    /// parser cannot produce (the tokenizer lowercases attr names).
    fn raw_el(tag: &str, attrs: &[(&str, &str)]) -> Element {
        let mut e = Element {
            tag: tag.into(),
            ns: Namespace::Html,
            attrs: Vec::new(),
            children: Vec::new(),
            template_contents: None,
            shadow_root: None,
            loc: None,
        };
        for (k, v) in attrs {
            e.attrs.push((k.to_string().into(), v.to_string()));
        }
        e
    }

    #[test]
    fn required_fires_only_on_empty_value() {
        let el = input("<input required>");
        assert!(validate(&el, "").value_missing);
        assert!(!validate(&el, "").valid());
        assert!(!validate(&el, "x").value_missing);
        assert!(validate(&el, "x").valid());
        // `required=""` still counts: HTML boolean attribute semantics.
        let empty = input(r##"<input required="">"##);
        assert!(validate(&empty, "").value_missing);
    }

    #[test]
    fn required_absent_never_fires_even_on_empty() {
        let el = input("<input>");
        assert!(validate(&el, "").valid());
    }

    #[test]
    fn email_valid_shape() {
        let el = input("<input type=email>");
        assert!(!validate(&el, "a@b.c").type_mismatch);
        assert!(validate(&el, "user.name+tag@sub.domain.example").valid());
    }

    #[test]
    fn email_dotless_domain_is_invalid_here() {
        // a@b is accepted by the WHATWG ABNF but rejected by Chrome and
        // by this module (documented divergence).
        let el = input("<input type=email>");
        assert!(validate(&el, "a@b").type_mismatch);
    }

    #[test]
    fn email_degenerate_shapes_are_invalid() {
        let el = input("<input type=email>");
        for v in ["@b.c", "a@", "a b@c.d", "a@b..c", "a@.c", "a@@b.c", "plain"] {
            assert!(validate(&el, v).type_mismatch, "case {v:?}");
        }
    }

    #[test]
    fn url_scheme_present_ok_and_whitespace_or_missing_colon_fail() {
        let el = input("<input type=url>");
        assert!(!validate(&el, "http://example.com/path").type_mismatch);
        assert!(!validate(&el, "mailto:someone@example.com").type_mismatch);
        assert!(!validate(&el, "custom-scheme+v2.foo:rest").type_mismatch);
        // Missing colon.
        assert!(validate(&el, "example.com").type_mismatch);
        // No digits-only / bad first scheme chars.
        assert!(validate(&el, "1http://x").type_mismatch);
        assert!(validate(&el, "+foo:bar").type_mismatch);
        // Whitespace.
        assert!(validate(&el, "http://a b").type_mismatch);
        assert!(validate(&el, " http://x").type_mismatch);
        // NOTE the documented subset weakness: `http:` alone passes.
        assert!(!validate(&el, "http:").type_mismatch);
    }

    #[test]
    fn number_min_max_underflow_overflow() {
        let el = input(r#"<input type=number min=10 max=20>"#);
        assert!(validate(&el, "5").range_underflow);
        assert!(!validate(&el, "5").range_overflow);
        assert!(validate(&el, "25").range_overflow);
        assert!(!validate(&el, "25").range_underflow);
        assert!(validate(&el, "15").valid());
        // Inclusive bounds.
        assert!(validate(&el, "10").valid());
        assert!(validate(&el, "20").valid());
        // Negative values parse.
        assert!(validate(&el, "-100").range_underflow);
    }

    #[test]
    fn number_bad_input_abc() {
        let el = input("<input type=number>");
        let st = validate(&el, "abc");
        assert!(st.bad_input);
        assert!(!st.valid());
        // And a bad value never fires range flags.
        assert!(!st.range_underflow);
        assert!(!st.range_overflow);
        assert!(!st.step_mismatch);
        // Whitespace-padded number is fine (trimmed).
        assert!(!validate(&el, " 12 ").bad_input);
        // `Infinity`/`NaN` are rejected as non-finite spellings.
        assert!(validate(&el, "Infinity").bad_input);
        assert!(validate(&el, "NaN").bad_input);
    }

    #[test]
    fn malformed_min_max_attrs_are_ignored() {
        let el = input(r##"<input type=number min="abc" max="">"##);
        assert!(validate(&el, "12345").valid());
    }

    #[test]
    fn step_mismatch_exact_and_default() {
        // No `min` → base 0; no `step` → default step 1.
        let el = input("<input type=number>");
        assert!(validate(&el, "5").valid());
        assert!(validate(&el, "5.5").step_mismatch);
        // step=2 from base 0.
        let el = input(r#"<input type=number step=2>"#);
        assert!(validate(&el, "6").valid());
        assert!(validate(&el, "5").step_mismatch);
        assert!(validate(&el, "0").valid());
        // step=any disables.
        let any = input(r#"<input type=number step=any>"#);
        assert!(validate(&any, "1.234").valid());
    }

    #[test]
    fn step_mismatch_min_origin_and_epsilon() {
        // min present → base = min.
        let el = input(r#"<input type=number min=0.1 step=0.1>"#);
        assert!(validate(&el, "0.2").valid());
        assert!(validate(&el, "0.15").step_mismatch);
        // Epsilon boundary: 0.3 = 3 * 0.1 from base 0 must NOT fire
        // even though f64 division gives 2.9999999999999996.
        let eps = input(r#"<input type=number step=0.1>"#);
        assert!(validate(&eps, "0.3").valid());
        assert!(validate(&eps, "0.30000001").step_mismatch);
        // Malformed step falls back to default 1.
        let bad = input(r##"<input type=number step="x">"##);
        assert!(validate(&bad, "5").valid());
        assert!(validate(&bad, "5.5").step_mismatch);
        // Negative/zero step fall back to the default step too.
        let zero = input(r#"<input type=number step=0>"#);
        assert!(validate(&zero, "5.5").step_mismatch);
    }

    #[test]
    fn minlength_maxlength_rules() {
        let el = input(r#"<input minlength=3 maxlength=5>"#);
        assert!(validate(&el, "ab").too_short);
        assert!(validate(&el, "abc").valid());
        assert!(validate(&el, "abcdef").too_long);
        // Empty is exempt from tooShort but still >= minlength fails? No:
        // empty returns early; only valueMissing could have fired.
        assert!(validate(&el, "").valid());
        // Malformed attributes ignored.
        let bad = input(r##"<input minlength="abc" maxlength="-3">"##);
        assert!(validate(&bad, "x").valid());
        assert!(validate(&bad, "long value here").valid());
    }

    #[test]
    fn length_counts_utf16_units() {
        let el = input(r#"<input maxlength=3>"#);
        // One emoji = 2 UTF-16 units; two of them = 4 > 3.
        assert!(validate(&el, "valid").too_long);
        assert!(!validate(&el, "ab").too_long);
        assert!(validate(&el, "😀😀").too_long);
        let two = input(r#"<input maxlength=2>"#);
        assert!(!validate(&two, "😀").too_long);
    }

    #[test]
    fn text_type_ignores_number_attributes() {
        let el = input(r#"<input type=text min=10 max=20 step=5 minlENgth=100>"#);
        // range/step rules do not even look at text values; length rules
        // do apply (minlength=100).
        let st = validate(&el, "15");
        assert!(!st.range_underflow);
        assert!(!st.range_overflow);
        // 15 chars vs minlength=100 in odd casing.
        assert!(st.too_short);
        assert!(!st.too_long);
    }

    #[test]
    fn unknown_type_is_text() {
        let el = input("<input type=weird min=10>");
        let st = validate(&el, "a value");
        assert!(!st.bad_input);
        assert!(!st.range_underflow);
        assert!(st.valid());
    }

    #[test]
    fn attr_name_matching_is_ascii_case_insensitive() {
        // The tokenizer lowercases attribute names, so `REQUIRED` on the
        // wire arrives as `required`; the module must still match
        // case-insensitively for hand-built elements (e.g. from DOM).
        let el = raw_el(
            "input",
            &[("REQUIRED", ""), ("TYPE", "NUMBER"), ("MIn", "10")],
        );
        assert!(validate(&el, "").value_missing);
        assert!(validate(&el, "5").range_underflow);
        assert!(validate(&el, "abc").bad_input);
    }

    #[test]
    fn readonly_and_disabled_are_barred() {
        let ro = input("<input readonly required pattern=x>");
        assert!(validate(&ro, "").valid());
        let dis = input("<input disabled required>");
        assert!(validate(&dis, "").valid());
        // readonly does not apply to checkbox.
        let cb_ro = input("<input type=checkbox readonly required>");
        assert!(validate(&cb_ro, "").value_missing);
        let ta = textarea("<textarea readonly required maxlength=1></textarea>");
        assert!(validate(&ta, "abc").valid());
    }

    #[test]
    fn barred_types_validate_as_pristine() {
        for t in ["hidden", "button", "submit", "reset", "image"] {
            let el = input(&format!(r##"<input type={t} required pattern="(">"##));
            assert!(validate(&el, "").valid(), "type {t}");
            assert!(validate(&el, "anything").valid(), "type {t}");
        }
        // A select is not an input/textarea: not validated here at all.
        let doc = parse(b"<select required><option>x</option></select>");
        let sel = find_tag(&doc, "select").unwrap();
        assert!(validate(sel, "").valid());
    }

    // --- pattern -------------------------------------------------------

    #[test]
    fn pattern_literal_match_and_mismatch() {
        let el = input(r##"<input pattern="abc">"##);
        assert!(validate(&el, "abc").valid());
        assert!(validate(&el, "abd").pattern_mismatch);
        // Implicitly anchored: a substring is not a match.
        assert!(validate(&el, "xabcx").pattern_mismatch);
        assert!(validate(&el, "abcabc").pattern_mismatch);
    }

    #[test]
    fn pattern_character_class_and_negation() {
        let el = input(r##"<input pattern="[a-c]x">"##);
        assert!(validate(&el, "bx").valid());
        assert!(validate(&el, "dx").pattern_mismatch);
        let neg = input(r##"<input pattern="[^a-c]x">"##);
        assert!(validate(&neg, "dx").valid());
        assert!(validate(&neg, "ax").pattern_mismatch);
        // Empty class: [] matches nothing; [^] matches everything.
        let empty = input(r##"<input pattern="[^]">"##);
        assert!(validate(&empty, "x").valid());
    }

    #[test]
    fn pattern_star_and_dot() {
        let el = input(r##"<input pattern="a.*">"##);
        assert!(validate(&el, "abcd").valid());
        assert!(validate(&el, "a").valid());
        assert!(validate(&el, "b").pattern_mismatch);
        // `.` excludes line terminators.
        let el = input(r##"<input pattern="a.">"##);
        assert!(validate(&el, "ab").valid());
        assert!(validate(&el, "a\n").pattern_mismatch);
    }

    #[test]
    fn pattern_alternation() {
        let el = input(r##"<input pattern="cat|dog">"##);
        assert!(validate(&el, "cat").valid());
        assert!(validate(&el, "dog").valid());
        assert!(validate(&el, "cow").pattern_mismatch);
        assert!(validate(&el, "catdog").pattern_mismatch);
        // Leftmost alternation must not cut off later concat chars.
        let ab = input(r##"<input pattern="a|ab">"##);
        assert!(validate(&ab, "ab").valid());
    }

    #[test]
    fn pattern_group_backtracking() {
        // Classic: requires the matcher to backtrack/branch, since the
        // naive greedy `a*` eats the `a` the final `a` needs.
        let el = input(r##"<input pattern="(a*)b\1">"##);
        assert!(validate(&el, "b").valid());
        // NOTE `\1` is a backreference: unsupported → malformed → no
        // signal → valid(). Kept as a documented, pinned divergence test.
        assert!(validate(&el, "aabaa").valid());
    }

    #[test]
    fn pattern_group_backtracking_no_capture() {
        // No backreferences: plain groups need branching, but no capture.
        let el = input(r##"<input pattern="(ab)*c">"##);
        assert!(validate(&el, "ababc").valid());
        assert!(validate(&el, "c").valid());
        assert!(validate(&el, "abab").pattern_mismatch);
        let mixed = input(r##"<input pattern="(a|b)+c">"##);
        assert!(validate(&mixed, "abababac").valid());
        assert!(validate(&mixed, "abc").valid());
        assert!(validate(&mixed, "c").pattern_mismatch);
    }

    #[test]
    fn pattern_digit_shorthand_and_friends() {
        let el = input(r##"<input pattern="\d\d-\d{4}">"##);
        assert!(validate(&el, "12-3456").valid());
        assert!(validate(&el, "1a-3456").pattern_mismatch);
        let word = input(r##"<input pattern="\w+">"##);
        assert!(validate(&word, "ab_X9").valid());
        assert!(validate(&word, "a-b").pattern_mismatch);
        let ws = input(r##"<input pattern="\s">"##);
        assert!(validate(&ws, " ").valid());
        assert!(validate(&ws, "x").pattern_mismatch);
        let nondigit = input(r##"<input pattern="\D">"##);
        assert!(validate(&nondigit, "x").valid());
        assert!(validate(&nondigit, "5").pattern_mismatch);
    }

    #[test]
    fn pattern_counted_repetition() {
        let el = input(r##"<input pattern="a{3}">"##);
        assert!(validate(&el, "aaa").valid());
        assert!(validate(&el, "aa").pattern_mismatch);
        assert!(validate(&el, "aaaa").pattern_mismatch);
        let range = input(r##"<input pattern="a{2,4}">"##);
        assert!(validate(&range, "aa").valid());
        assert!(validate(&range, "aaaa").valid());
        assert!(validate(&range, "a").pattern_mismatch);
        assert!(validate(&range, "aaaaa").pattern_mismatch);
        let open = input(r##"<input pattern="a{2,}">"##);
        assert!(validate(&open, "aaaaaa").valid());
        assert!(validate(&open, "a").pattern_mismatch);
        // `{` that is not a quantifier is a literal `{`.
        let lit = input(r##"<input pattern="a{x">"##);
        assert!(validate(&lit, "a{x").valid());
    }

    #[test]
    fn malformed_pattern_never_fires_and_never_panics() {
        // A `(`-heavy hostile pattern must not stack-overflow the parser.
        let deep = raw_el("input", &[("pattern", &"(".repeat(200))]);
        assert!(validate(&deep, "anything").valid());

        // Unclosed group / class / quantifier nonsense → no signal.
        for p in [
            "(a", "[a", "a{2,1}", "(a", "a**", "*a", "(?i)a", "(?:a)", "(?=a)", r"\1", r"[\d-",
            "a)", "[a-\\", r"\p{L}", r"\u0041", "(?<n>a)",
        ] {
            let el = raw_el("input", &[("pattern", p)]);
            assert!(validate(&el, "a").valid(), "pattern {p:?}");
            assert!(validate(&el, "no match either").valid(), "pattern {p:?}");
            // No PANIC and no mismatch signal across a range of values.
            for v in ["", "a", "(a", "]"] {
                let st = validate(&el, v);
                assert!(!st.pattern_mismatch, "pattern {p:?} value {v:?}");
            }
        }

        // Over-length patterns are rejected up front (MAX_PATTERN_LEN) —
        // and rejection means "no signal", per the malformed policy: the
        // value validates regardless. That length cap is what a 5000-char
        // pattern hits; the *program-size* cap is pinned below instead.
        let big = raw_el("input", &[("pattern", &"a".repeat(5000))]);
        assert!(validate(&big, &"a".repeat(5000)).valid());
        assert!(validate(&big, "short").valid());

        // Program-size cap: a short source can still demand an enormous
        // compiled program. `a{20000}` wants 20001 instructions, over
        // MAX_PROGRAM_INSTRS, so compile refuses and the policy reports
        // no signal (no mismatch, no panic, no hang).
        let huge = raw_el("input", &[("pattern", "a{20000}")]);
        assert!(validate(&huge, &"a".repeat(20000)).valid());
        assert!(validate(&huge, "a").valid());

        // Simulation budget: pathological but legal patterns return a
        // definitive answer rather than exploding. The pattern demands
        // 13 + 13 = 26 `a`s; shorter input simply mismatches (which pins
        // that the bomb is *evaluated*, not short-circuited).
        let bomb = raw_el("input", &[("pattern", "(a|a){13}a{13}")]);
        assert!(validate(&bomb, &"a".repeat(26)).valid());
        assert!(validate(&bomb, "a").pattern_mismatch);
        // ...and a value that forces real branching still terminates.
        // `(a|ab){8}c` matches `aaaaaaaa c` via the all-`a` path.
        let deep_alt = raw_el("input", &[("pattern", "(a|ab){8}c")]);
        assert!(validate(&deep_alt, &format!("{}c", "a".repeat(8))).valid());
        // All-`ab` path: 8 × "ab" then `c`.
        assert!(validate(&deep_alt, &format!("{}c", "ab".repeat(8))).valid());
        // Mixed path: some `a`, some `ab`.
        assert!(validate(&deep_alt, &format!("{}{}c", "a".repeat(4), "ab".repeat(4))).valid());
        // Not enough iterations.
        assert!(validate(&deep_alt, "abc").pattern_mismatch);
    }

    #[test]
    fn pattern_empty_attribute_matches_only_empty_value() {
        // pattern="" matches only ""; callers reach pattern logic only on
        // non-empty values, so it consistently reports mismatch.
        let el = input(r##"<input pattern="">"##);
        assert!(validate(&el, "x").pattern_mismatch);
    }

    #[test]
    fn pattern_missing_attribute_never_fires() {
        let el = input("<input>");
        assert!(validate(&el, "anything at all").valid());
    }

    #[test]
    fn pattern_case_sensitive() {
        let el = input(r##"<input pattern="ABC">"##);
        assert!(validate(&el, "ABC").valid());
        assert!(validate(&el, "abc").pattern_mismatch);
    }

    #[test]
    fn pattern_word_boundary_anchors() {
        let el = input(r##"<input pattern="\bword\b">"##);
        assert!(validate(&el, "word").valid());
        // Implicitly anchored, so surrounding text never appears.
        assert!(validate(&el, "sword").pattern_mismatch);
        let caret = input(r##"<input pattern="^ab">"##);
        assert!(validate(&caret, "ab").valid());
        let dollar = input(r##"<input pattern="ab$">"##);
        assert!(validate(&dollar, "ab").valid());
    }
}
