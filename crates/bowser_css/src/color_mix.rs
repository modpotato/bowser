//! CSS Color 5 `color-mix()`: parse and evaluate to an sRGB [`Color`].
//!
//! [`color_mix`] takes the full `color-mix(...)` source text and returns the
//! mixture, or `None` when the function is malformed or asks for a color
//! space this crate cannot interpolate in. [`color_mix_from_tokens`] is the
//! same evaluator over an already-tokenized function body, which is the
//! shape a `parse_function` arm needs (see the *Wiring* section below).
//!
//! # Grammar
//!
//! ```text
//! <color-mix()> = color-mix( [ in <rectangular-color-space> ]? ,
//!                            <color> && <percentage [0,100]>? ,
//!                            <color> && <percentage [0,100]>? )
//! ```
//!
//! The `<color-interpolation-method>` segment is optional: `color-mix(red,
//! blue)` mixes in [`ColorSpace::Srgb`] here (see *Divergences* — browsers
//! default to `oklab`, which this crate cannot interpolate in). A bare
//! `<percentage>` may precede or follow its `<color>`. Both are
//! case-insensitive, as is the `color-mix` function name itself.
//!
//! # Supported color spaces
//!
//! Only the two spaces that are exactly and cheaply invertible against the
//! crate's existing sRGB [`Color`]:
//!
//! | space          | notes                                   |
//! |----------------|-----------------------------------------|
//! | `srgb`         | the default here                        |
//! | `srgb-linear`  | mix happens in linear light, then the sRGB transfer function is re-applied |
//!
//! Every other space fails closed (`None`, i.e. the declaration is dropped)
//! rather than being silently approximated:
//!
//! * **Polar spaces — explicitly unsupported:** `hsl`, `hwb`, `lch`,
//!   `oklch`. They need a bidirectional polar conversion (hue is *not*
//!   linearly interpolable: `color-mix(in hsl, red, blue)` is magenta in
//!   Chrome via a shortest-arc hue path, which a plain channel average can
//!   never reproduce). The `<hue-interpolation-method>`
//!   (`shorter`/`longer`/`increasing`/`decreasing hue`) is therefore
//!   rejected for every space, `srgb` included — it is a parse error in
//!   Chrome for rectangular spaces too.
//! * **Other rectangular spaces:** `lab`, `oklab`, `xyz`, `xyz-d50`,
//!   `xyz-d65`, `display-p3`, `a98-rgb`, `prophoto-rgb`, `rec2020`, and any
//!   `--custom` space. The crate has a one-way `lab()`/`lch()` → sRGB
//!   conversion only (`crate::value`), so mixing in those spaces would
//!   need forward transforms that do not exist here. Adding a space without
//!   its exact inverse would produce a plausible-looking but wrong color, so
//!   the parser declines instead.
//!
//! # Divergences from browsers
//!
//! These are deliberate and pinned by tests:
//!
//! 1. **Default space is `srgb`, not `oklab`.** Chrome resolves
//!    `color-mix(red, blue)` in `oklab`; here it is a plain sRGB average.
//!    `in srgb` is spelled by every browser as well, so authored values that
//!    care about the space should say so.
//! 2. **8-bit quantization both ways.** [`Color`] is `u8` RGBA, so every
//!    input channel *and* alpha is quantized to 8 bits before mixing, and
//!    the result is quantized back. Chrome keeps float alpha for modern
//!    space-separated syntax (`rgb(255 0 0 / 0.5)` → alpha `0.5`) but uses
//!    8-bit alpha for legacy comma syntax (`rgba(255, 0, 0, .5)` → `128/255`);
//!    this module always matches the latter. Pinned in
//!    `alpha_is_quantized_to_eight_bits_like_legacy_rgba`.
//! 3. **Nested `color-mix()` intermediates are quantized** per level, so a
//!    deeply nested mix can differ from a browser by one least-significant
//!    bit per level. Nesting is supported to [`MAX_MIX_DEPTH`].
//! 4. **`currentcolor` is rejected.** It has no representable color until
//!    inheritance resolves (the crate keeps it as a `Keyword`, never a
//!    [`Color`]), so the whole function fails closed. Chrome substitutes the
//!    inherited color.
//! 5. **Percentage range is checked differently per syntax.** A *literal*
//!    percentage outside `[0, 100]` invalidates the function (`red 150%`),
//!    exactly as in Chrome, while a percentage coming out of
//!    `calc()`/`min()`/`max()`/`clamp()` is *clamped* into range
//!    (`calc(150%)` → `100%`), again matching Chrome.
//! 6. A non-finite `calc()` result (`calc(1/0)`) invalidates the function
//!    instead of clamping to an endpoint.
//!
//! # Interpolation
//!
//! Per CSS Color 5 §3 the two colors are premultiplied by their alpha,
//! weighted, summed, and divided back out by the *pre-multiplier* alpha; the
//! specified percentages are then renormalized to sum to 1, and a total
//! below 100% additionally scales the result's alpha (naming e.g.
//! `color-mix(in srgb, red 10%, blue 10%)` produces a 50/50 purple at 20%
//! alpha). A total of exactly 0% falls back to equal weights with zero
//! alpha, matching Chrome.
//!
//! # Wiring
//!
//! Not yet reachable from the value parser (this module is additive and
//! `value.rs` is untouched). To wire it, add one arm to
//! `value.rs::parse_function`:
//!
//! ```text
//! "color-mix" => crate::color_mix::color_mix_from_tokens(body)
//!     .map(CssValue::Color)
//!     .ok_or(ValueError),
//! ```
//!
//! `body` is that function's `parse_function` body — the tokens between the
//! `color-mix(` and its closing `)`, `var()` subtleties aside (a `var()`
//! inside would need the cascade's substitution path first, exactly like
//! the gradient functions).

use crate::token::{Token, tokenize};
use crate::value::{Color, CssValue, MathContext, parse_value};

/// Maximum nesting depth of `color-mix()` inside `color-mix()`.
///
/// Nesting is legal CSS (`color-mix(in srgb, color-mix(...), blue)`) and the
/// evaluator recurses, so the depth budget bounds hostile
/// `color-mix(in srgb, color-mix(in srgb, ... ), blue)` chains the same way
/// `crate::value`'s `MAX_MATH_DEPTH` bounds nested `var()` fallbacks.
pub const MAX_MIX_DEPTH: u32 = 16;

/// The color space the mixture happens in. See the module docs for the
/// spaces that are deliberately absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    /// Gamma-encoded sRGB, the crate's native channel space.
    Srgb,
    /// Linear-light sRGB: the transfer function is undone before mixing and
    /// re-applied afterwards, so a 50/50 black/white mix lands at
    /// `rgb(188, 188, 188)` rather than `rgb(128, 128, 128)`.
    SrgbLinear,
}

/// A `<percentage>` argument of one color, remembering whether it was a
/// literal token or computed by a math function: the two are range-checked
/// differently (see divergence 5).
#[derive(Clone, Copy, Debug)]
enum Percentage {
    /// A bare `Percentage` token; must already be within `[0, 100]`.
    Literal(f32),
    /// The result of `calc()`/`min()`/`max()`/`clamp()`, clamped into range.
    Computed(f32),
}

impl Percentage {
    /// The percentage in `0..=100`, or `None` when it is out of range /
    /// not finite and must invalidate the whole function.
    fn resolve(self) -> Option<f32> {
        match self {
            Percentage::Literal(v) => {
                if v.is_finite() && (0.0..=100.0).contains(&v) {
                    Some(v)
                } else {
                    None
                }
            }
            Percentage::Computed(v) => {
                if v.is_finite() {
                    Some(v.clamp(0.0, 100.0))
                } else {
                    None
                }
            }
        }
    }
}

/// Parse a whole `color-mix(...)` value from source text.
///
/// Returns `None` for malformed input, for a color space this crate does not
/// interpolate in (see the module docs), and for any `<color>` that is not a
/// concrete color (`currentcolor`, `inherit`, a `var()` reference, …).
///
/// ```ignore
/// assert_eq!(color_mix("color-mix(in srgb, red, blue)"),
///            Some(Color { r: 128, g: 0, b: 128, a: 255 }));
/// ```
pub fn color_mix(input: &str) -> Option<Color> {
    // Surrounding whitespace belongs to the declaration, not the function
    // (the trailing `Eof` does too). Trim once instead of `remove(0)`ing,
    // which would be quadratic on a long run of leading whitespace.
    let toks = trim_outer_whitespace(tokenize(input));
    match toks.as_slice() {
        // `color-mix(` must be one function token: `color-mix (…)` with a
        // space is an ident followed by a block, i.e. not a function at all.
        [Token::Function(name), rest @ ..] => {
            if !name.eq_ignore_ascii_case("color-mix") {
                return None;
            }
            let body = rest.strip_suffix(&[Token::RParen])?;
            // A nested `Function` without its `RParen` would leave a stray
            // token: `strip_suffix` already guarantees the outer paren, and
            // `split_groups` rejects an unbalanced body.
            color_mix_body(body, 0)
        }
        _ => None,
    }
}

/// Drop leading/trailing whitespace and the tokenizer's `Eof` terminator.
fn trim_outer_whitespace(mut toks: Vec<Token>) -> Vec<Token> {
    let is_pad = |t: &Token| matches!(t, Token::Whitespace | Token::Eof);
    // An all-padding stream (empty input, or comments only) has no
    // substance: `start` would run past the truncated length, so clamp it
    // after computing both edges.
    let start = toks.iter().take_while(|t| is_pad(t)).count();
    let end = toks.len() - toks.iter().rev().take_while(|t| is_pad(t)).count();
    toks.truncate(end.max(start));
    toks.drain(..start.min(end));
    toks
}

/// Parse a `color-mix(...)` from its already-tokenized function body (the
/// tokens between the opening `color-mix(` and its closing `)`).
///
/// This is the shape `crate::value`'s `parse_function` has in hand, so it
/// is the entry point a production `parse_function` arm should call (see the
/// module docs' *Wiring* section).
pub fn color_mix_from_tokens(body: &[Token]) -> Option<Color> {
    color_mix_body(body, 0)
}

/// Depth-capped evaluation, shared by both entry points. Each nested
/// `color-mix()` recurses with `depth + 1`.
fn color_mix_body(body: &[Token], depth: u32) -> Option<Color> {
    if depth > MAX_MIX_DEPTH {
        return None;
    }
    let groups = split_groups(body)?;
    let (method, arg_a, arg_b) = match groups.as_slice() {
        // `color-mix(<color>, <color>)`: no interpolation method, so the
        // module default (`srgb`) applies.
        [a, b] => (None, *a, *b),
        [method, a, b] => (Some(*method), *a, *b),
        // Zero, one, or four-plus comma groups.
        _ => return None,
    };
    let space = match method {
        None => ColorSpace::Srgb,
        Some(group) => parse_interpolation_method(group)?,
    };
    let (color_a, pct_a) = parse_mix_arg(arg_a, depth)?;
    let (color_b, pct_b) = parse_mix_arg(arg_b, depth)?;
    mix(color_a, pct_a, color_b, pct_b, space)
}

/// Split a function body at its top-level commas.
///
/// Returns `None` when the body's parentheses/brackets are unbalanced: the
/// slice came straight from a tokenizer, so a `Function` token is always
/// followed by its `RParen`, but a hand-built body (from a caller that lost
/// the closing paren) must fail closed rather than mis-split.
fn split_groups(body: &[Token]) -> Option<Vec<&[Token]>> {
    let mut groups = Vec::new();
    let mut depth = 0u32;
    let mut start = 0usize;
    for (i, tok) in body.iter().enumerate() {
        match tok {
            Token::Function(_) | Token::LParen | Token::LBracket => depth += 1,
            Token::RParen | Token::RBracket => {
                depth = depth.checked_sub(1)?;
            }
            Token::Comma if depth == 0 => {
                groups.push(&body[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    groups.push(&body[start..]);
    Some(groups)
}

/// Parse the `<color-interpolation-method>` group (`in <space>`).
///
/// Only a bare `in <space>` is accepted: a trailing `<hue-interpolation-
/// method>` is rejected outright, because the spaces that carry one (the
/// polar spaces) are unsupported and a hue method on a rectangular space is
/// invalid CSS in browsers too.
fn parse_interpolation_method(group: &[Token]) -> Option<ColorSpace> {
    let toks: Vec<&Token> = group
        .iter()
        .filter(|t| !matches!(t, Token::Whitespace))
        .collect();
    // WS1: assert the `in` keyword is first.
    match toks.first() {
        Some(Token::Ident(k)) if k.eq_ignore_ascii_case("in") => {}
        _ => return None,
    }
    let name = match toks.get(1) {
        Some(Token::Ident(n)) => n.to_ascii_lowercase(),
        _ => return None,
    };
    // WS2: assert nothing follows the space name (a hue method would).
    if toks.len() != 2 {
        return None;
    }
    match name.as_str() {
        "srgb" => Some(ColorSpace::Srgb),
        "srgb-linear" => Some(ColorSpace::SrgbLinear),
        // Polar spaces (`hsl`, `hwb`, `lch`, `oklch`), the remaining
        // rectangular spaces (`lab`, `oklab`, `xyz*`, `display-p3`,
        // `a98-rgb`, `prophoto-rgb`, `rec2020`) and custom `--spaces` all
        // need transforms this crate does not have in both directions.
        _ => None,
    }
}

/// One `<color> && <percentage [0,100]>?` argument.
///
/// The percentage may precede or follow the color, so the argument is split
/// into whitespace-separated top-level runs and each run is classified: a run
/// that parses as a percentage is the percentage, anything else must parse as
/// a color. Exactly one color and at most one percentage is valid.
fn parse_mix_arg(group: &[Token], depth: u32) -> Option<(Color, Option<Percentage>)> {
    let mut color: Option<Color> = None;
    let mut pct: Option<Percentage> = None;
    for run in top_level_runs(group) {
        if run.is_empty() {
            return None;
        }
        if let Some(p) = parse_percentage(run) {
            if pct.is_some() {
                // `red 50% 50%`
                return None;
            }
            pct = Some(p);
            continue;
        }
        let c = parse_color_run(run, depth)?;
        if color.is_some() {
            // `red blue`
            return None;
        }
        color = Some(c);
    }
    Some((color?, pct))
}

/// Split a token slice into whitespace-separated runs, treating whitespace
/// nested inside `()`/`[]`/functions as part of the enclosing run.
///
/// This is what keeps `rgb(255 0 0)` in one piece while `red 50%` splits into
/// two: only top-level whitespace is a separator.
fn top_level_runs(toks: &[Token]) -> Vec<&[Token]> {
    let mut runs = Vec::new();
    let mut depth = 0u32;
    let mut start = 0usize;
    for (i, tok) in toks.iter().enumerate() {
        match tok {
            Token::Function(_) | Token::LParen | Token::LBracket => depth += 1,
            Token::RParen | Token::RBracket => depth = depth.saturating_sub(1),
            Token::Whitespace if depth == 0 => {
                if i > start {
                    runs.push(&toks[start..i]);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if toks.len() > start {
        runs.push(&toks[start..]);
    }
    runs
}

/// Classify one top-level run as a `<percentage>`, if it is one.
///
/// A bare `Percentage` token is a *literal* percentage (range-checked
/// strictly); a `calc()`/`min()`/`max()`/`clamp()`/… function evaluating to a
/// percentage is a *computed* one (clamped). A math function resolving to a
/// plain `<number>` (`calc(0.5)`) is not a `<percentage>` and is rejected,
/// matching browsers.
fn parse_percentage(run: &[Token]) -> Option<Percentage> {
    match run {
        [Token::Percentage(p)] => Some(Percentage::Literal(*p)),
        [Token::Function(name), ..] if crate::value::is_math_fn_name(name) => {
            let value = parse_value(run).ok()?;
            let ctx = MathContext {
                percentage_base: 100.0,
                ..MathContext::default()
            };
            match value.evaluate_math(&ctx)? {
                // A percentage leaf evaluates to `p / 100 * percentage_base`,
                // so a base of 100 yields the percentage itself.
                CssValue::Length(v, _) => Some(Percentage::Computed(v)),
                // `Number` (`calc(0.5)`) and `Angle` are not percentages.
                _ => None,
            }
        }
        _ => None,
    }
}

/// Parse one run as a `<color>`.
///
/// `color-mix()` is handled here rather than in the shared value parser (it
/// has no arm there yet — see the module docs' *Wiring* section), so a
/// nested `color-mix(in srgb, …)` recurses with one more level of depth
/// budget. Everything else goes through the crate's existing color parsing:
/// named colors, hex, `rgb()`/`hsl()`/`hwb()`/`lab()`/`lch()`, …
fn parse_color_run(run: &[Token], depth: u32) -> Option<Color> {
    if let [Token::Function(name), rest @ ..] = run
        && name.eq_ignore_ascii_case("color-mix")
    {
        // A nested call whose closing paren went missing leaves the body
        // reaching to EOF: `strip_suffix` fails and the whole function is
        // invalid, which is the fail-closed outcome.
        let body = rest.strip_suffix(&[Token::RParen])?;
        return color_mix_body(body, depth + 1);
    }
    let value = parse_value(run).ok()?;
    // `currentcolor`, `inherit`, `var(--x)` and any other non-color all
    // return `None` here and invalidate the function (module divergences 4).
    value.as_color()
}

/// Resolve the two percentages into a `[0, 100]` pair.
///
/// At most one may be omitted, and the omitted one is `100 - p`. Both
/// present means neither is forced to complement the other: they are used
/// as-is and renormalized later (so `red 70%, blue 70%` is 50/50 with full
/// alpha, exactly like a browser).
fn resolve_percentages(pa: Option<Percentage>, pb: Option<Percentage>) -> Option<(f32, f32)> {
    match (pa, pb) {
        (None, None) => Some((50.0, 50.0)),
        (Some(a), None) => {
            let a = a.resolve()?;
            Some((a, 100.0 - a))
        }
        (None, Some(b)) => {
            let b = b.resolve()?;
            Some((100.0 - b, b))
        }
        (Some(a), Some(b)) => Some((a.resolve()?, b.resolve()?)),
    }
}

/// Interpolate two colors in `space` (CSS Color 5 §3.2).
///
/// The mix is premultiplied: each channel is weighted by its own color's
/// alpha, summed, then divided back out by the *pre-multiplier* alpha (the
/// weighted sum of the alphas, before the total-percentage scaling), which is
/// what a browser reports. A total percentage below 100% scales the result's
/// alpha; a total of exactly 0% yields equal weights at zero alpha.
fn mix(
    a: Color,
    pa: Option<Percentage>,
    b: Color,
    pb: Option<Percentage>,
    space: ColorSpace,
) -> Option<Color> {
    let (pa, pb) = resolve_percentages(pa, pb)?;
    let total = pa + pb;
    // Weights renormalize the percentages to sum to 1. When both are 0% the
    // ratio is undefined; browsers fall back to an even split (with the
    // alpha multiplier still 0, so the result is fully transparent).
    let (wa, wb) = if total > 0.0 {
        (pa / total, pb / total)
    } else {
        (0.5, 0.5)
    };
    let alpha_a = f32::from(a.a) / 255.0;
    let alpha_b = f32::from(b.a) / 255.0;
    let alpha_pre = wa * alpha_a + wb * alpha_b;
    // A total over 100% does not brighten: the multiplier caps at 1.
    let alpha_scale = (total / 100.0).min(1.0);

    let mut out = [0u8; 3];
    for (ch, slot) in out.iter_mut().enumerate() {
        let ca = channel_to(a, ch, space);
        let cb = channel_to(b, ch, space);
        let premultiplied = wa * ca * alpha_a + wb * cb * alpha_b;
        // Both colors fully transparent: the premultiplied channel is 0 and
        // there is nothing to divide out, so the result stays 0 (browsers
        // report `color(srgb 0 0 0 / 0)`).
        let value = if alpha_pre > 0.0 {
            premultiplied / alpha_pre
        } else {
            0.0
        };
        *slot = quantize(channel_from(value, space));
    }
    Some(Color {
        r: out[0],
        g: out[1],
        b: out[2],
        a: quantize(alpha_pre * alpha_scale),
    })
}

/// One channel of `color` in `space`, as a `0..=1` float (linear-light for
/// [`ColorSpace::SrgbLinear`]).
fn channel_to(color: Color, ch: usize, space: ColorSpace) -> f32 {
    let encoded = match ch {
        0 => color.r,
        1 => color.g,
        _ => color.b,
    };
    let v = f32::from(encoded) / 255.0;
    match space {
        ColorSpace::Srgb => v,
        ColorSpace::SrgbLinear => linear_from_srgb(v),
    }
}

/// Undo the mixed channel's space transform, returning an sRGB-encoded `0..=1`
/// float.
fn channel_from(value: f32, space: ColorSpace) -> f32 {
    match space {
        ColorSpace::Srgb => value,
        ColorSpace::SrgbLinear => srgb_from_linear(value),
    }
}

/// The sRGB EOTF (encoded → linear light), the inverse of
/// [`srgb_from_linear`]. Same breakpoints as `value.rs::srgb_encode`, so the
/// two directions agree.
fn linear_from_srgb(c: f32) -> f32 {
    if c > 0.04045 {
        ((c + 0.055) / 1.055).powf(2.4)
    } else {
        c / 12.92
    }
}

/// The sRGB OETF (linear light → encoded), mirroring the transfer function
/// `value.rs` uses for `lab()`/`lch()`, but returning a float instead of a
/// quantized byte so the mix is rounded exactly once.
fn srgb_from_linear(c: f32) -> f32 {
    if c > 0.003_130_8 {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    } else {
        12.92 * c
    }
}

/// `0..=1` float → `0..=255` byte, rounding half away from zero and clamping
/// (f32 rounding can leave a result a hair outside the range).
fn quantize(v: f32) -> u8 {
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rgb(r, g, b)` opaque shorthand for expected results.
    const fn rgb(r: u8, g: u8, b: u8) -> Color {
        Color { r, g, b, a: 255 }
    }

    /// `rgba(r, g, b, a)` expected-result shorthand.
    const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
        Color { r, g, b, a }
    }

    /// Evaluate `src`, or panic with the source text for a readable failure.
    fn eval(src: &str) -> Color {
        color_mix(src).unwrap_or_else(|| panic!("expected {src:?} to evaluate"))
    }

    // ---- basic interpolation -------------------------------------------

    #[test]
    fn equal_default_mix_is_the_midpoint() {
        // Both percentages omitted → 50/50. Red + blue in sRGB is the
        // classic `(128, 0, 128)` purple.
        assert_eq!(eval("color-mix(in srgb, red, blue)"), rgb(128, 0, 128));
        // `in srgb` is the default here (module divergence 1).
        assert_eq!(eval("color-mix(red, blue)"), rgb(128, 0, 128));
    }

    #[test]
    fn explicit_percentages_weight_the_mix() {
        // 20/80 → (0.2*255, 0, 0.8*255) = (51, 0, 204); Chrome agrees.
        assert_eq!(
            eval("color-mix(in srgb, red 20%, blue 80%)"),
            rgb(51, 0, 204)
        );
        assert_eq!(eval("color-mix(in srgb, red 30%, blue)"), rgb(77, 0, 179));
        assert_eq!(eval("color-mix(in srgb, red 25%, blue)"), rgb(64, 0, 191));
        // 33% of red, the rest blue: 84 / 171 exactly as Chrome renders it.
        assert_eq!(eval("color-mix(in srgb, red 33%, blue)"), rgb(84, 0, 171));
    }

    #[test]
    fn omitted_percentage_is_one_hundred_minus() {
        // The explicit side fixed, the other is `100 - p`.
        assert_eq!(eval("color-mix(in srgb, red 30%, blue)"), rgb(77, 0, 179));
        assert_eq!(eval("color-mix(in srgb, red, blue 30%)"), rgb(179, 0, 77));
        // An explicit 0% leaves the other color alone.
        assert_eq!(eval("color-mix(in srgb, red 0%, blue)"), rgb(0, 0, 255));
        assert_eq!(eval("color-mix(in srgb, red 100%, blue)"), rgb(255, 0, 0));
    }

    #[test]
    fn percentage_may_precede_the_color() {
        // `&&` in the grammar is order-independent (Chrome accepts this).
        assert_eq!(eval("color-mix(in srgb, 50% red, blue)"), rgb(128, 0, 128));
        assert_eq!(eval("color-mix(in srgb, 20% red, blue)"), rgb(51, 0, 204));
    }

    #[test]
    fn percentages_that_over_sum_re_normalize() {
        // Both explicit and summing above 100%: renormalized to a ratio, so
        // 70/70 is a plain 50/50 with full alpha (Chrome: same).
        assert_eq!(
            eval("color-mix(in srgb, red 70%, blue 70%)"),
            rgb(128, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, red 100%, blue 100%)"),
            rgb(128, 0, 128)
        );
        // …but 10% + 20% renormalizes to 1/3 and 2/3 *and* scales alpha to
        // 30%, so the color is the 1/3 mix at 30% opacity.
        assert_eq!(
            eval("color-mix(in srgb, red 10%, blue 20%)"),
            rgba(85, 0, 170, 77)
        );
    }

    #[test]
    fn percentages_below_one_hundred_scale_alpha() {
        // 10% + 10% = 20% total → the 50/50 mix at 20% alpha (51/255).
        assert_eq!(
            eval("color-mix(in srgb, red 10%, blue 10%)"),
            rgba(128, 0, 128, 51)
        );
        // 20% + 20% = 40% total.
        assert_eq!(
            eval("color-mix(in srgb, red 20%, blue 20%)"),
            rgba(128, 0, 128, 102)
        );
    }

    #[test]
    fn zero_total_percentages_are_transparent() {
        // Chrome accepts a 0% total and reports an evenly weighted mix at
        // alpha 0 (it does not drop the function).
        assert_eq!(
            eval("color-mix(in srgb, red 0%, blue 0%)"),
            rgba(128, 0, 128, 0)
        );
        // Channels are the 50/50 mix, which is what Chrome's
        // `color(srgb 0.588235 … / 0)` shows for its own pair.
        assert_eq!(
            eval("color-mix(in srgb, rgb(100 50 10) 0%, rgb(200 250 30) 0%)"),
            rgba(150, 150, 20, 0)
        );
    }

    // ---- alpha handling --------------------------------------------------

    #[test]
    fn transparent_blends_against_its_alpha() {
        // Transparent (black, alpha 0) + red → premultiplied red at half
        // alpha; the color is pure red, not a darkened red.
        assert_eq!(
            eval("color-mix(in srgb, transparent, red)"),
            rgba(255, 0, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, red, transparent)"),
            rgba(255, 0, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, transparent 50%, red)"),
            rgba(255, 0, 0, 128)
        );
    }

    #[test]
    fn alpha_is_quantized_to_eight_bits_like_legacy_rgba() {
        // `.5` in *comma* syntax is 128/255 in every browser; this module
        // quantizes every input the same way, so the result's alpha is
        // exactly 128 (module divergence 2).
        assert_eq!(
            eval("color-mix(in srgb, rgba(255, 0, 0, .5), rgba(0, 0, 255, .5))"),
            rgba(128, 0, 128, 128)
        );
        // A modern-syntax `.5` also quantizes to 128/255 first, so the
        // premultiplied red channel is 0.5 * (128/255) / 0.75098 = 0.33289,
        // i.e. 85 — one LSB below Chrome's float-alpha 84.0/0.333 title.
        assert_eq!(
            eval("color-mix(in srgb, rgb(255 0 0 / 0.5), blue)"),
            rgba(85, 0, 170, 192)
        );
        // Mixed alphas with a 0% total exercise the un-premultiply divide by
        // a *non-zero* pre-multiplier alpha: 0.25098 / 0.75098 = 0.334204,
        // which is Chrome's exact `0.334204` channel for this input.
        assert_eq!(
            eval("color-mix(in srgb, rgba(255, 0, 0, .5) 0%, blue 0%)"),
            rgba(85, 0, 170, 0)
        );
        // 0% + 0% with partial alpha: channels stay equal weights (Chrome's
        // `0.334204` oddity comes from *its* float alpha; the 8-bit model
        // here gives the exact midpoint).
        assert_eq!(
            eval("color-mix(in srgb, rgba(255, 0, 0, .5) 0%, rgba(0, 0, 255, .5) 0%)"),
            rgba(128, 0, 128, 0)
        );
    }

    #[test]
    fn fully_transparent_inputs_stay_black_transparent() {
        // With both alphas 0 there is no color to un-premultiply, so the
        // channels are 0 (Chrome: `color(srgb 0 0 0 / 0)`).
        assert_eq!(
            eval("color-mix(in srgb, rgba(255, 0, 0, 0), rgba(0, 0, 255, 0))"),
            rgba(0, 0, 0, 0)
        );
        // One opaque side still carries its color at half alpha.
        assert_eq!(
            eval("color-mix(in srgb, rgba(255, 0, 0, 0), rgba(0, 0, 255, 1))"),
            rgba(0, 0, 255, 128)
        );
    }

    // ---- color spaces ----------------------------------------------------

    #[test]
    fn srgb_linear_mixes_in_linear_light() {
        // Midpoint of black and white in linear light re-encodes to 188,
        // not 128 — the whole point of the linear space.
        assert_eq!(
            eval("color-mix(in srgb-linear, rgb(0 0 0), rgb(255 255 255))"),
            rgb(188, 188, 188)
        );
        // red(255,0,0) + blue at 50/50 still encodes to 188 per channel.
        assert_eq!(
            eval("color-mix(in srgb-linear, red, blue)"),
            rgb(188, 0, 188)
        );
        // 25% red + 75% blue in linear light: 137 / 225 (Chrome's exact
        // bytes for the same input).
        assert_eq!(
            eval("color-mix(in srgb-linear, red 25%, blue)"),
            rgb(137, 0, 225)
        );
    }

    #[test]
    fn srgb_and_srgb_linear_disagree_on_purpose() {
        let srgb = eval("color-mix(in srgb, red, blue)");
        let linear = eval("color-mix(in srgb-linear, red, blue)");
        assert_ne!(srgb, linear);
        assert_eq!(srgb, rgb(128, 0, 128));
        assert_eq!(linear, rgb(188, 0, 188));
    }

    #[test]
    fn polar_and_exotic_spaces_fail_closed() {
        // Polar spaces: hue is not linearly interpolable, so the module
        // declines instead of averaging channels (module docs).
        for space in ["hsl", "hwb", "lch", "oklch"] {
            assert!(
                color_mix(&format!("color-mix(in {space}, red, blue)")).is_none(),
                "polar {space} must be unsupported"
            );
        }
        // A hue-interpolation method is never accepted.
        assert!(color_mix("color-mix(in hsl shorter hue, red, blue)").is_none());
        assert!(color_mix("color-mix(in srgb shorter hue, red, blue)").is_none());
        // Rectangular spaces without a forward transform here.
        for space in [
            "lab",
            "oklab",
            "xyz",
            "xyz-d50",
            "xyz-d65",
            "display-p3",
            "a98-rgb",
            "prophoto-rgb",
            "rec2020",
        ] {
            assert!(
                color_mix(&format!("color-mix(in {space}, red, blue)")).is_none(),
                "{space} must be unsupported"
            );
        }
        // An unknown / custom space is equally rejected.
        assert!(color_mix("color-mix(in bogus-space, red, blue)").is_none());
        assert!(color_mix("color-mix(in --my-space, red, blue)").is_none());
    }

    // ---- syntax tolerance ------------------------------------------------

    #[test]
    fn whitespace_and_case_are_insignificant() {
        assert_eq!(eval("color-mix( in srgb , red , blue )"), rgb(128, 0, 128));
        assert_eq!(eval("color-mix(in srgb,red,blue)"), rgb(128, 0, 128));
        assert_eq!(eval("  color-mix(in srgb, red, blue)  "), rgb(128, 0, 128));
        assert_eq!(eval("COLOR-MIX(in srgb, red, blue)"), rgb(128, 0, 128));
        assert_eq!(eval("color-mix(In Srgb, red, blue)"), rgb(128, 0, 128));
        assert_eq!(eval("color-mix(in SRGB, RED, BLUE)"), rgb(128, 0, 128));
        assert_eq!(eval("color-mix(in srgb, #F00, #00F)"), rgb(128, 0, 128));
    }

    #[test]
    fn any_crate_color_syntax_is_an_acceptable_argument() {
        // Named, hex, and every supported functional notation route through
        // the crate's existing color parser.
        assert_eq!(eval("color-mix(in srgb, #fff 0%, #000)"), rgb(0, 0, 0));
        assert_eq!(
            eval("color-mix(in srgb, hsl(0 100% 50%), hsl(240 100% 50%))"),
            rgb(128, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, rgb(255, 0, 0) 50%, hsl(240, 100%, 50%))"),
            rgb(128, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, #ff000080, #0000ff80)"),
            rgba(128, 0, 128, 128)
        );
        // Arbitrary channel values: (10,20,30) + 30% of (200,100,0) gives
        // 67, 44, 21 — the exact canvas bytes for the same input.
        assert_eq!(
            eval("color-mix(in srgb, rgb(10 20 30), rgb(200 100 0) 30%)"),
            rgb(67, 44, 21)
        );
    }

    // ---- calc() percentages ---------------------------------------------

    #[test]
    fn calc_percentages_are_clamped_not_rejected() {
        // A *literal* 150% is invalid (below), but a calc() result clamps
        // into range and the function stays valid (Chrome: same).
        assert_eq!(
            eval("color-mix(in srgb, red calc(150%), blue)"),
            rgb(255, 0, 0)
        );
        assert_eq!(
            eval("color-mix(in srgb, red calc(-10%), blue)"),
            rgb(0, 0, 255)
        );
        assert_eq!(
            eval("color-mix(in srgb, red calc(50%), blue)"),
            rgb(128, 0, 128)
        );
        assert_eq!(
            eval("color-mix(in srgb, red calc(50% + 10%), blue)"),
            rgb(153, 0, 102)
        );
        assert_eq!(
            eval("color-mix(in srgb, red min(20%, 30%), blue)"),
            rgb(51, 0, 204)
        );
        // A percentage-first calc() works too.
        assert_eq!(
            eval("color-mix(in srgb, calc(50%) red, blue)"),
            rgb(128, 0, 128)
        );
    }

    #[test]
    fn non_percentage_or_non_finite_calc_is_invalid() {
        // `calc(0.5)` is a <number>, not a <percentage>.
        assert!(color_mix("color-mix(in srgb, red calc(0.5), blue)").is_none());
        // A non-finite result invalidates the function (divergence 6).
        assert!(color_mix("color-mix(in srgb, red calc(1/0), blue)").is_none());
    }

    // ---- literal out-of-range percentages --------------------------------

    #[test]
    fn literal_percentages_outside_zero_to_one_hundred_are_invalid() {
        // Chrome rejects these outright rather than clamping (divergence 5).
        for bad in [
            "color-mix(in srgb, red -50%, blue)",
            "color-mix(in srgb, red 150%, blue)",
            "color-mix(in srgb, red 150%, blue 150%)",
            "color-mix(in srgb, red 100.1%, blue)",
        ] {
            assert!(color_mix(bad).is_none(), "{bad:?} must be rejected");
        }
        // The endpoints themselves are fine.
        assert_eq!(
            eval("color-mix(in srgb, red 0%, blue 100%)"),
            rgb(0, 0, 255)
        );
    }

    // ---- malformed input -------------------------------------------------

    #[test]
    fn structurally_malformed_calls_are_rejected() {
        for bad in [
            // Too few / too many comma groups.
            "color-mix(in srgb, red)",
            "color-mix(in srgb)",
            "color-mix(in srgb, red, blue, green)",
            "color-mix(in srgb, red 50%, blue, green)",
            // Trailing / leading commas, empty groups.
            "color-mix(in srgb, red, blue,)",
            "color-mix(in srgb, , red, blue)",
            "color-mix(in, red, blue)",
            "color-mix(in srgb, red, blue, )",
            // Missing the `in` keyword or with no space after it.
            "color-mix(srgb, red, blue)",
            "color-mix(insrgb, red, blue)",
            "color-mix(in, red, blue)",
            // Wrong function name / not a function at all.
            "color-mixx(in srgb, red, blue)",
            "color-mix (in srgb, red, blue)",
            // Stray tokens after or around the function.
            "color-mix(in srgb, red 50%, blue) extra",
            "color-mix(in srgb, red, blue) 50%",
            // A non-color argument or a non-percentage weight.
            "color-mix(in srgb, red, blue extra)",
            "color-mix(in srgb, red 50% 50%, blue)",
            "color-mix(in srgb, red 0.5, blue)",
            "color-mix(in srgb, red 50%, inherit)",
            "color-mix(in srgb, red 50%, 20% blue) extra",
            // Empty input.
            "",
            "   ",
            "red",
        ] {
            assert!(color_mix(bad).is_none(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn currentcolor_is_rejected() {
        // `currentcolor` is a Keyword in this crate, never a Color, so a mix
        // naming it fails closed (divergence 4).
        assert!(color_mix("color-mix(in srgb, currentcolor, red)").is_none());
        assert!(color_mix("color-mix(in srgb, red, currentcolor)").is_none());
        // `var()` is likewise unresolvable at this layer.
        assert!(color_mix("color-mix(in srgb, red var(--x, 50%), blue)").is_none());
        assert!(color_mix("color-mix(in srgb, var(--c), blue)").is_none());
    }

    // ---- nesting ---------------------------------------------------------

    #[test]
    fn nested_color_mix_evaluates() {
        // color-mix(red, white) is (255, 128, 128) once quantized; mixing
        // that 50/50 with blue gives (128, 64, 192). Chrome's unquantized
        // intermediate (255, 127.5, 127.5) lands on 191 in the low byte, the
        // one-LSB nesting difference documented as divergence 3.
        assert_eq!(
            eval("color-mix(in srgb, color-mix(in srgb, red, white), blue)"),
            rgb(128, 64, 192)
        );
        // The nesting also works when the inner call sits in the second slot
        // and carries its own percentage (here an explicit 50%).
        assert_eq!(
            eval("color-mix(in srgb, blue, color-mix(in srgb, red, white) 50%)"),
            rgb(128, 64, 192)
        );
        // A nested call in an unsupported space still fails closed.
        assert!(color_mix("color-mix(in srgb, color-mix(in hsl, red, blue), white)").is_none());
    }

    #[test]
    fn nesting_depth_is_capped() {
        // The outermost call runs at depth 0 and each nested `color-mix()`
        // recurses at `depth + 1`, so `n` nestings put the innermost at
        // depth `n - 1`. The budget (`depth > MAX_MIX_DEPTH` fails) therefore
        // rejects from `MAX_MIX_DEPTH + 2` nestings up.
        let nest = |n: usize| {
            let mut src = String::from("blue");
            for _ in 0..n {
                src = format!("color-mix(in srgb, red, {src})");
            }
            src
        };
        assert!(
            color_mix(&nest(MAX_MIX_DEPTH as usize + 1)).is_some(),
            "in-budget nesting must evaluate"
        );
        assert!(
            color_mix(&nest(MAX_MIX_DEPTH as usize + 2)).is_none(),
            "over-deep nesting must fail closed"
        );
    }

    // ---- token entry point ----------------------------------------------

    #[test]
    fn from_tokens_matches_the_text_entry_point() {
        // `color_mix_from_tokens` is the shape a `parse_function` arm has:
        // the body between `color-mix(` and `)`, which is what the wiring
        // note in the module docs describes.
        let toks = tokenize("red, blue");
        assert_eq!(color_mix_from_tokens(&toks), Some(rgb(128, 0, 128)));
        // An unbalanced body (a lost `)`) fails closed instead of mis-split.
        let unbalanced = tokenize("in srgb, red, blue)");
        assert!(color_mix_from_tokens(&unbalanced).is_none());
        // Whitespace-only / empty bodies.
        assert!(color_mix_from_tokens(&[]).is_none());
        assert!(color_mix_from_tokens(&tokenize(" ")).is_none());
    }
}
