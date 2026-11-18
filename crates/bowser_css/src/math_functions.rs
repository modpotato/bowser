//! Parsing and evaluation of CSS math functions.
//!
//! This module implements the numeric core of [`round()`][round],
//! [`mod()`][modulo], [`rem()`][remainder], `sin()`, `cos()`, `tan()`,
//! `abs()` and `sign()`, together with the `calc()`, `min()`, `max()` and
//! `clamp()` wrappers that share the same grammar. It is deliberately
//! self-contained: it depends only on `core`/`std` and does not touch the
//! stylesheet parser, so it can be wired into either the CSS value layer or
//! a JS shim without changing either.
//!
//! # Grammar
//!
//! ```text
//! sum      := product (('+' | '-') product)*
//! product  := unary (('*' | '/') unary)*
//! unary    := ('+' | '-') unary | primary
//! primary  := NUMBER [ANGLE_UNIT] | '(' sum ')' | IDENT '(' args ')'
//! args     := sum ([','] sum)*
//! ```
//!
//! Both `f(1, 2)` and the legacy comma-less `f(1 2)` form are accepted.
//! Angle units (`deg`, `rad`, `grad`, `turn`) are normalised to radians
//! before evaluation; a unitless number is already in radians. This is the
//! CSS Values 4 rule for the trigonometric functions and is applied uniformly
//! here so `round(1turn, 0.25turn)` and the equivalent radian form agree.
//!
//! [round]: https://drafts.csswg.org/css-values-4/#round-func
//! [modulo]: https://drafts.csswg.org/css-values-4/#mod-func
//! [remainder]: https://drafts.csswg.org/css-values-4/#rem-func

#![forbid(unsafe_code)]
// WIRING: this numeric core is not yet called by `parse.rs` (which has its
// own `value::parse_math_value`). A follow-up island integrates it into the
// declaration parser; the public entry points are kept alive here in the
// meantime so the module can be verified independently.
#![allow(dead_code)]

use core::fmt;

/// Maximum accepted input length, in bytes. Longer inputs are rejected up
/// front so a hostile stylesheet cannot force unbounded token allocation.
pub const MAX_INPUT_LEN: usize = 8_192;

/// Maximum parenthesis/function nesting. Mirrors the parser crate's
/// recursion guard so deeply nested input fails closed instead of overflowing
/// the native stack.
pub const MAX_DEPTH: usize = 64;

/// Why an expression could not be evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathError {
    /// Malformed syntax (unbalanced parentheses, stray token, empty input).
    InvalidSyntax,
    /// An identifier that is not a function supported here was called.
    UnknownFunction,
    /// A number carried a unit other than `deg`/`rad`/`grad`/`turn`.
    UnsupportedUnit,
    /// A modulo, remainder or rounding interval had a zero divisor.
    DivisionByZero,
    /// A non-finite literal or intermediate value was produced.
    NonFinite,
    /// A function received the wrong number of arguments.
    Arity,
    /// Nesting exceeded [`MAX_DEPTH`].
    DepthLimit,
    /// Input exceeded [`MAX_INPUT_LEN`].
    LengthLimit,
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::InvalidSyntax => "invalid math expression",
            Self::UnknownFunction => "unknown math function",
            Self::UnsupportedUnit => "unsupported math unit",
            Self::DivisionByZero => "division by zero",
            Self::NonFinite => "non-finite math value",
            Self::Arity => "wrong number of arguments",
            Self::DepthLimit => "math expression nested too deeply",
            Self::LengthLimit => "math expression too long",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for MathError {}

/// The angle units accepted after a numeric literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AngleUnit {
    Deg,
    Rad,
    Grad,
    Turn,
}

impl AngleUnit {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "deg" => Some(Self::Deg),
            "rad" => Some(Self::Rad),
            "grad" => Some(Self::Grad),
            "turn" => Some(Self::Turn),
            _ => None,
        }
    }

    fn to_radians(self, value: f64) -> f64 {
        const PI: f64 = core::f64::consts::PI;
        match self {
            Self::Deg => value * (PI / 180.0),
            Self::Rad => value,
            Self::Grad => value * (PI / 200.0),
            Self::Turn => value * (2.0 * PI),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64, Option<AngleUnit>),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    Comma,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Tokenize an ASCII CSS math expression.
fn tokenize(input: &str) -> Result<Vec<Tok>, MathError> {
    let bytes = input.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                // A `-` followed by an identifier starts an identifier, not
                // a minus token. Function names never start with `-` here,
                // but units and keywords may contain one internally.
                if i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && is_ident_continue(bytes[i]) {
                        i += 1;
                    }
                    out.push(Tok::Ident(input[start..i].to_string()));
                } else {
                    out.push(Tok::Minus);
                    i += 1;
                }
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i == start {
                    return Err(MathError::InvalidSyntax);
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let exp_start = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digits_start {
                        i = exp_start;
                    }
                }
                let text = &input[start..i];
                let value: f64 = text.parse().map_err(|_| MathError::InvalidSyntax)?;
                let mut unit = None;
                if i < bytes.len() && is_ident_start(bytes[i]) {
                    let u_start = i;
                    while i < bytes.len() && is_ident_continue(bytes[i]) {
                        i += 1;
                    }
                    let name = &input[u_start..i];
                    unit = Some(AngleUnit::parse(name).ok_or(MathError::UnsupportedUnit)?);
                }
                out.push(Tok::Num(value, unit));
            }
            _ if is_ident_start(b) => {
                let start = i;
                while i < bytes.len() && is_ident_continue(bytes[i]) {
                    i += 1;
                }
                out.push(Tok::Ident(input[start..i].to_string()));
            }
            _ => return Err(MathError::InvalidSyntax),
        }
    }
    if out.is_empty() {
        return Err(MathError::InvalidSyntax);
    }
    Ok(out)
}

/// Recursive-descent parser/evaluator over the token stream.
struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn enter(&mut self) -> Result<(), MathError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            Err(MathError::DepthLimit)
        } else {
            Ok(())
        }
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn sum(&mut self) -> Result<f64, MathError> {
        self.enter()?;
        let mut value = self.product();
        let result = loop {
            let op = match self.peek() {
                Some(Tok::Plus) => 1,
                Some(Tok::Minus) => 2,
                _ => break value,
            };
            self.next();
            let rhs = self.product();
            value = match (value, rhs) {
                (Ok(a), Ok(b)) => Ok(if op == 1 { a + b } else { a - b }),
                (Err(e), _) | (_, Err(e)) => Err(e),
            };
        };
        self.leave();
        result
    }

    fn product(&mut self) -> Result<f64, MathError> {
        self.enter()?;
        let mut value = self.unary();
        let result = loop {
            let op = match self.peek() {
                Some(Tok::Star) => 1,
                Some(Tok::Slash) => 2,
                _ => break value,
            };
            self.next();
            let rhs = self.unary();
            value = match (value, rhs) {
                (Ok(a), Ok(b)) if op == 1 => Ok(a * b),
                (Ok(_), Ok(0.0)) => Err(MathError::DivisionByZero),
                (Ok(a), Ok(b)) => Ok(a / b),
                (Err(e), _) | (_, Err(e)) => Err(e),
            };
        };
        self.leave();
        result
    }

    fn unary(&mut self) -> Result<f64, MathError> {
        self.enter()?;
        let result = match self.peek() {
            Some(Tok::Plus) => {
                self.next();
                self.unary()
            }
            Some(Tok::Minus) => {
                self.next();
                let v = self.unary()?;
                Ok(-v)
            }
            _ => self.primary(),
        };
        self.leave();
        result
    }

    fn primary(&mut self) -> Result<f64, MathError> {
        self.enter()?;
        let result = match self.next() {
            Some(Tok::Num(v, unit)) => Ok(unit.map_or(v, |u| u.to_radians(v))),
            Some(Tok::Ident(name)) => {
                if !matches!(self.peek(), Some(Tok::LParen)) {
                    Err(MathError::InvalidSyntax)
                } else {
                    self.next();
                    self.call(&name)
                }
            }
            Some(Tok::LParen) => {
                let v = self.sum()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    Err(MathError::InvalidSyntax)
                } else {
                    Ok(v)
                }
            }
            _ => Err(MathError::InvalidSyntax),
        };
        self.leave();
        result
    }

    /// Parse the arguments of a function call. Returns the raw argument
    /// expressions: splitting is done at the top-level (comma or whitespace)
    /// so nested calls and parenthesised sums stay intact.
    fn call(&mut self, name: &str) -> Result<f64, MathError> {
        self.enter()?;
        let start = self.pos;
        let mut depth = 0usize;
        let mut args: Vec<Vec<Tok>> = Vec::new();
        let mut current: Vec<Tok> = Vec::new();
        let result = loop {
            match self.next() {
                Some(Tok::LParen) => {
                    depth += 1;
                    current.push(Tok::LParen);
                }
                Some(Tok::RParen) => {
                    if depth == 0 {
                        if !current.is_empty() {
                            args.push(core::mem::take(&mut current));
                        }
                        break eval_call(name, args);
                    }
                    depth -= 1;
                    current.push(Tok::RParen);
                }
                Some(Tok::Comma) if depth == 0 => {
                    if current.is_empty() {
                        break Err(MathError::InvalidSyntax);
                    }
                    args.push(core::mem::take(&mut current));
                }
                Some(tok) => {
                    // In the comma-less legacy form, a new primary at top
                    // level starts a new argument when the previous token
                    // ended one (a number or a closed parenthesised group).
                    let starts_primary =
                        matches!(tok, Tok::Num(_, _) | Tok::Ident(_) | Tok::LParen);
                    let ends_primary =
                        matches!(current.last(), Some(Tok::Num(_, _)) | Some(Tok::RParen));
                    if depth == 0 && !current.is_empty() && starts_primary && ends_primary {
                        args.push(core::mem::take(&mut current));
                    }
                    current.push(tok);
                }
                None => break Err(MathError::InvalidSyntax),
            }
        };
        if result.is_err() {
            self.pos = start;
        }
        self.leave();
        result
    }
}

/// Evaluate an already-split argument list.
fn eval_call(name: &str, args: Vec<Vec<Tok>>) -> Result<f64, MathError> {
    let mut vals = Vec::with_capacity(args.len());
    for toks in args {
        let mut p = Parser {
            toks,
            pos: 0,
            depth: 0,
        };
        vals.push(p.sum()?);
        if p.pos != p.toks.len() {
            return Err(MathError::InvalidSyntax);
        }
    }
    let finite = |v: f64| {
        if v.is_finite() {
            Ok(v)
        } else {
            Err(MathError::NonFinite)
        }
    };
    match name {
        "abs" if vals.len() == 1 => Ok(vals[0].abs()),
        "sign" if vals.len() == 1 => Ok(if vals[0] > 0.0 {
            1.0
        } else if vals[0] < 0.0 {
            -1.0
        } else {
            0.0
        }),
        "sin" if vals.len() == 1 => finite(vals[0].sin()),
        "cos" if vals.len() == 1 => finite(vals[0].cos()),
        "tan" if vals.len() == 1 => finite(vals[0].tan()),
        "round" if vals.len() == 1 || vals.len() == 2 => {
            let value = vals[0];
            let interval = if vals.len() == 2 { vals[1] } else { 1.0 };
            if interval == 0.0 {
                return Err(MathError::DivisionByZero);
            }
            // CSS `round()` rounds to the nearest multiple, ties away from
            // zero (the default strategy). Non-finite inputs fail closed.
            finite((value / interval).round() * interval)
        }
        "mod" if vals.len() == 2 => {
            if vals[1] == 0.0 {
                return Err(MathError::DivisionByZero);
            }
            // CSS mod() takes the sign of the divisor, like Rust's rem_euclid
            // only when the divisor is positive. Normalise explicitly.
            let r = vals[0] % vals[1];
            finite(if r != 0.0 && (r < 0.0) != (vals[1] < 0.0) {
                r + vals[1]
            } else {
                r
            })
        }
        "rem" if vals.len() == 2 => {
            if vals[1] == 0.0 {
                return Err(MathError::DivisionByZero);
            }
            // CSS rem() takes the sign of the dividend, exactly Rust's `%`.
            finite(vals[0] % vals[1])
        }
        "calc" if vals.len() == 1 => finite(vals[0]),
        // Check finiteness of EVERY argument before folding: f64::min/max
        // ignore NaN operands, which would otherwise silently turn
        // `min(NaN, 1)` into 1 instead of reporting NonFinite.
        "min" if !vals.is_empty() && vals.iter().all(|v| v.is_finite()) => {
            Ok(vals.iter().copied().fold(f64::INFINITY, f64::min))
        }
        "max" if !vals.is_empty() && vals.iter().all(|v| v.is_finite()) => {
            Ok(vals.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        }
        "clamp" if vals.len() == 3 => {
            let (lo, candidate, hi) = (vals[0], vals[1], vals[2]);
            if lo > hi {
                return Err(MathError::InvalidSyntax);
            }
            finite(candidate.clamp(lo, hi))
        }
        _ if KNOWN_FUNCTIONS.contains(&name) => Err(MathError::Arity),
        _ => Err(MathError::UnknownFunction),
    }
}

const KNOWN_FUNCTIONS: &[&str] = &[
    "abs", "sign", "sin", "cos", "tan", "round", "mod", "rem", "calc", "min", "max", "clamp",
];

/// Evaluate a CSS math expression and return its numeric value in radians
/// for angle-carrying expressions, or as-is otherwise.
pub fn eval_math_function(input: &str) -> Result<f64, MathError> {
    if input.len() > MAX_INPUT_LEN {
        return Err(MathError::LengthLimit);
    }
    let toks = tokenize(input)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        depth: 0,
    };
    let value = parser.sum()?;
    if parser.pos != parser.toks.len() {
        return Err(MathError::InvalidSyntax);
    }
    finite_or_error(value)
}

fn finite_or_error(v: f64) -> Result<f64, MathError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(MathError::NonFinite)
    }
}

/// Convenience wrapper matching the rest of the CSS crate's `Option`-returning
/// parse helpers. Returns `None` on any malformed expression.
pub fn parse_math_function(input: &str) -> Option<f64> {
    eval_math_function(input).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(s: &str) -> f64 {
        eval_math_function(s).unwrap_or_else(|e| panic!("eval({s:?}): {e}"))
    }

    fn close(a: f64, b: f64) {
        assert!(
            (a - b).abs() <= 1e-9 * b.abs().max(1.0),
            "expected {b}, got {a}"
        );
    }

    #[test]
    fn arithmetic_precedence_and_parens() {
        close(eval("1 + 2 * 3"), 7.0);
        close(eval("(1 + 2) * 3"), 9.0);
        close(eval("10 / 2 - 3"), 2.0);
        close(eval("-2 * -3"), 6.0);
        close(eval("+5"), 5.0);
    }

    #[test]
    fn scientific_and_fractional_literals() {
        close(eval("1.5e2"), 150.0);
        close(eval("2E-1"), 0.2);
        close(eval(".5"), 0.5);
        close(eval("5."), 5.0);
    }

    #[test]
    fn trig_functions_radians_default() {
        close(eval("sin(0)"), 0.0);
        close(eval("cos(0)"), 1.0);
        close(eval("sin(1.5707963267948966)"), 1.0);
        close(eval("tan(0)"), 0.0);
    }

    #[test]
    fn angle_units_normalise_to_radians() {
        close(eval("sin(90deg)"), 1.0);
        close(eval("sin(0.25turn)"), 1.0);
        close(eval("cos(100grad)"), 0.0);
        close(eval("sin(1rad)"), 1.0f64.sin());
    }

    #[test]
    fn abs_and_sign() {
        close(eval("abs(-3.5)"), 3.5);
        close(eval("abs(3.5)"), 3.5);
        close(eval("sign(-42)"), -1.0);
        close(eval("sign(999)"), 1.0);
        close(eval("sign(0)"), 0.0);
    }

    #[test]
    fn round_nearest_ties_away() {
        close(eval("round(2.4)"), 2.0);
        close(eval("round(2.5)"), 3.0);
        close(eval("round(-2.5)"), -3.0);
        close(eval("round(7, 5)"), 5.0);
        close(eval("round(8, 5)"), 10.0);
        close(eval("round(1.23, 0.1)"), 1.2);
    }

    #[test]
    fn mod_takes_divisor_sign() {
        close(eval("mod(7, 3)"), 1.0);
        close(eval("mod(-7, 3)"), 2.0);
        close(eval("mod(7, -3)"), -2.0);
        close(eval("mod(-7, -3)"), -1.0);
    }

    #[test]
    fn rem_takes_dividend_sign() {
        close(eval("rem(7, 3)"), 1.0);
        close(eval("rem(-7, 3)"), -1.0);
        close(eval("rem(7, -3)"), 1.0);
        close(eval("rem(-7, -3)"), -1.0);
    }

    #[test]
    fn calc_min_max_clamp() {
        close(eval("calc(2 * 4)"), 8.0);
        close(eval("min(3, 1, 2)"), 1.0);
        close(eval("max(3, 1, 2)"), 3.0);
        close(eval("clamp(0, 5, 10)"), 5.0);
        close(eval("clamp(0, -5, 10)"), 0.0);
        close(eval("clamp(0, 15, 10)"), 10.0);
    }

    #[test]
    fn nested_functions() {
        close(eval("abs(sin(90deg) - 1)"), 0.0);
        close(eval("round(mod(7.4, 5) * 2)"), 5.0);
    }

    #[test]
    fn comma_less_arguments() {
        close(eval("mod(7 3)"), 1.0);
        close(eval("min(3 1 2)"), 1.0);
    }

    #[test]
    fn unknown_function_and_bad_arity_rejected() {
        assert_eq!(
            eval_math_function("sqrt(4)"),
            Err(MathError::UnknownFunction)
        );
        assert_eq!(eval_math_function("sin(1, 2)"), Err(MathError::Arity));
        assert_eq!(eval_math_function("mod(1)"), Err(MathError::Arity));
    }

    #[test]
    fn division_by_zero_and_non_finite_rejected() {
        assert_eq!(eval_math_function("1 / 0"), Err(MathError::DivisionByZero));
        assert_eq!(
            eval_math_function("mod(1, 0)"),
            Err(MathError::DivisionByZero)
        );
        assert_eq!(
            eval_math_function("rem(1, 0)"),
            Err(MathError::DivisionByZero)
        );
        assert_eq!(
            eval_math_function("round(1, 0)"),
            Err(MathError::DivisionByZero)
        );
        assert_eq!(eval_math_function("1e400"), Err(MathError::NonFinite));
    }

    #[test]
    fn invalid_syntax_rejected() {
        for input in ["", "(", ")", "1 +", "* 2", "1 2", "1,,2", "sin", "@", "1px"] {
            assert!(
                eval_math_function(input).is_err(),
                "expected error for {input:?}"
            );
        }
    }

    #[test]
    fn depth_and_length_limits() {
        let deep = format!(
            "{}{}",
            "(".repeat(MAX_DEPTH + 1),
            "1".to_string() + &")".repeat(MAX_DEPTH + 1)
        );
        assert_eq!(eval_math_function(&deep), Err(MathError::DepthLimit));
        let long = format!("1 + {}", "0 + ".repeat(MAX_INPUT_LEN / 4));
        assert_eq!(eval_math_function(&long), Err(MathError::LengthLimit));
    }

    #[test]
    fn option_wrapper_matches_result() {
        assert_eq!(parse_math_function("1 + 2"), Some(3.0));
        assert_eq!(parse_math_function("???"), None);
    }
}
