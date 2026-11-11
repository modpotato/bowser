//! `CSS.supports`-style condition parsing and evaluation (CSS
//! Conditional Rules 3 §2.1).
//!
//! Grammar, evaluated over tokens so whitespace is flexible exactly
//! like the rest of this crate:
//!
//! ```text
//! <supports-condition> ::= not <in-parens>
//!                       | <in-parens> [ and <in-parens> ]*
//!                       | <in-parens> [ or <in-parens>]*
//! <in-parens>          ::= ( <supports-condition> )
//!                       | ( <declaration> )
//! ```
//!
//! Each and/or chain is homogeneous — `(a) and (b) or (c)` matches no
//! production and is structurally invalid, like in a real browser;
//! grouping comes from parentheses, which is how "and binds tighter
//! than or" is spelled at this grammar level: `((a) and (b)) or (c)`.
//! `not` prefixes a whole condition, so `not (a) and (b)` and
//! `(a) and not (b)` are both invalid too (browsers agree).
//!
//! Three-valued result: `Some(bool)` is a parsed condition's answer,
//! `None` means "not a condition at all" — empty input, unbalanced
//! parentheses, `(color:)`, `(4px: red)`, a lone `(foo bar)`, glue
//! like `not(a)` (one `Function` token, not `not` + parens), or a
//! mixed and/or chain. The CSSOM caller folds both `None` and
//! `Some(false)` to `false`; this module keeps them distinct so
//! non-CSSOM callers can tell a parse failure from a real "no".
//!
//! A declaration leaf `( prop: value )` is *supported* iff the
//! property name is known to the engine ([`PropertyAtom::lookup`])
//! and the value parses cleanly through the engine's real
//! declaration machinery — [`parse_declarations`] plus
//! [`is_valid_for_property`], the same validation funnel the CSSOM
//! `style` setters use. Unknown names (`-webkit-transform`, …) and
//! grammar failures are `Some(false)`; `None` stays reserved for
//! structural unparse.
//!
//! Divergences are documented at each site; the notable ones versus
//! Chromium 141 as probed:
//! - bare `prop: value` without parens is `None` here (the app's
//!   CSSOM shim answers that form itself);
//! - `selector(a > b)` is `None` here (CSS Conditional 4 production
//!   the brief's grammar does not include);
//! - general-enclosed inputs like `(foo bar)` are `None` here, where
//!   a browser reports a well-formed-but-false condition (its `not
//!   (foo bar)` is then `true` while ours is `None`).
//! - custom properties `(--x: …)` are always supported once shaped
//!   (`Some(true)`), matching browsers;
//! - a declaration value containing `var()` is supported (pending-
//!   substitution semantics), matching browsers;
//! - `!important` inside a leaf is tolerated (`(color: red
//!   !important)`), matching browsers;
//! - the engine's property table carries no vendor-prefixed names,
//!   so `(-webkit-transform: translateX(1px))` is `Some(false)`
//!   here while a real browser answers `true` — an engine-surface
//!   difference, not a parser one.

use crate::cascade::{is_css_wide_keyword, is_valid_for_property};
use crate::parse::{Declaration, parse_declarations};
use crate::propatom::PropertyAtom;
use crate::token::{Token, serialize_tokens, tokenize};

/// Maximum condition nesting depth (parenthesized sub-conditions).
/// Posture matches parse.rs's `MAX_MEDIA_DEPTH`: hostile deep nesting
/// fails closed as a structural error (`None`) instead of exhausting
/// the stack through the recursive descent.
const MAX_DEPTH: u32 = 64;

/// Evaluate one `CSS.supports` condition string.
///
/// `None` = not a well-formed condition (see the module docs);
/// `Some(bool)` = the condition's answer.
pub fn supports(input: &str) -> Option<bool> {
    // Whitespace is separator, never substance, for this grammar —
    // the condition productions consume whole parenthesized groups
    // and the idents `and`/`or`/`not`, so the recursive parser below
    // works over an already-clean token view. `parse_media_part`
    // (parse.rs) filters whitespace the same way for the same
    // reason.
    //
    // Glue still matters: `not (a)` tokenizes as `Ident("not")` +
    // `LParen` while `not(a)` is one `Function("not")`, and
    // `(a)and(b)` holds a `Function("and")` — one token stream,
    // one grammar, both invalid here exactly as in browsers.
    let tokens: Vec<Token> = tokenize(input)
        .into_iter()
        .filter(|t| !matches!(t, Token::Whitespace | Token::Eof))
        .collect();
    if tokens.is_empty() {
        // Empty, or comments only (the tokenizer drops those).
        return None;
    }
    parse_condition(&tokens, 0).map(|cond| cond.eval())
}

/// Alias of [`supports`]: the spec production's own name for the
/// same grammar (CSS Conditional 3 §2.1 `<supports-condition>`),
/// kept for callers that use the spec vocabulary. [`supports`] is
/// the primary form; both parse and evaluate identically.
pub fn supports_condition(input: &str) -> Option<bool> {
    supports(input)
}

/// One parsed condition. Leaves are evaluated during the parse
/// (there is no environment to consult: a declaration's support
/// answer is as deterministic as the engine's grammar tables), so
/// evaluation below is plain boolean recursion over the tree.
enum Cond {
    /// A declaration leaf's support answer.
    Leaf(bool),
    /// `not <condition>`.
    Not(Box<Cond>),
    /// `a and b and …`.
    And(Vec<Cond>),
    /// `a or b or …`.
    Or(Vec<Cond>),
}

impl Cond {
    fn eval(&self) -> bool {
        match self {
            Cond::Leaf(b) => *b,
            Cond::Not(inner) => !inner.eval(),
            Cond::And(arms) => arms.iter().all(|a| a.eval()),
            Cond::Or(arms) => arms.iter().any(|a| a.eval()),
        }
    }
}

/// Parse the slice as one complete condition (`None` unless the
/// grammar matches the whole slice).
fn parse_condition(tokens: &[Token], depth: u32) -> Option<Cond> {
    // `not <in-parens>` — the prefix form of the top production.
    // The negation therefore spans the whole condition: a trailing
    // `and`/`or` continuation (`not (a) and (b)`) matches nothing,
    // which is exactly the browsers' answer (probed: false).
    if matches!(tokens.first(), Some(Token::Ident(s)) if s.eq_ignore_ascii_case("not")) {
        let (inner, rest) = parse_in_parens(&tokens[1..], depth)?;
        if !rest.is_empty() {
            return None;
        }
        return Some(Cond::Not(Box::new(inner)));
    }
    let (cond, rest) = parse_chain(tokens, depth)?;
    if rest.is_empty() { Some(cond) } else { None }
}

/// One homogeneous `and`- or `or`-chain. Returns the parsed chain
/// plus the unconsume remainder, so the caller can reject trailing
/// garbage (`(a) and` punishes a missing operand with `None`).
fn parse_chain(tokens: &[Token], depth: u32) -> Option<(Cond, &[Token])> {
    let (first, mut rest) = parse_in_parens(tokens, depth)?;
    let mut arms = vec![first];
    let mut op_is_and: Option<bool> = None;
    loop {
        // Only a bare ident continues a chain. `and(`/`or(` glue is
        // one `Function` token and won't match, so `(a)and(b)` ends
        // the chain here with a non-empty remainder — structurally
        // invalid, as in browsers.
        let is_and = match rest.first() {
            Some(Token::Ident(s)) if s.eq_ignore_ascii_case("and") => true,
            Some(Token::Ident(s)) if s.eq_ignore_ascii_case("or") => false,
            // No operator: the chain ends, and the caller decides
            // whether the leftover `rest` is legal where it sits.
            _ => break,
        };
        if let Some(prev) = op_is_and
            && prev != is_and
        {
            // Mixed operators in one chain: `(a) and (b) or (c)`.
            // Per the production, invalid (browsers probe: false).
            return None;
        }
        op_is_and = Some(is_and);
        let (next, r) = parse_in_parens(&rest[1..], depth)?;
        arms.push(next);
        rest = r;
    }
    // `op_is_and` decides the chain type; `None` means no operator was
    // ever seen (a single in-parens term), so the "chain" is just
    // that term (the arms vector holds exactly it).
    let cond = match op_is_and {
        Some(true) => Cond::And(arms),
        Some(false) => Cond::Or(arms),
        None => arms.into_iter().next()?,
    };
    Some((cond, rest))
}

/// Parse one `<supports-in-parens>`: first as a nested condition
/// (`( (a) and (b) )`, `( not (a) )`), then as a declaration leaf
/// `( display: grid )`. Anything else is a shape error (`None`).
///
/// Ordering note: both readings consume the whole body, so trying
/// the condition reading first cannot mis-eat a declaration — a
/// `prop: value` body fails it at its first token (an ident, not
/// `(`) or over a missing colon shape.
fn parse_in_parens(tokens: &[Token], depth: u32) -> Option<(Cond, &[Token])> {
    if depth > MAX_DEPTH {
        return None;
    }
    if !matches!(tokens.first(), Some(Token::LParen)) {
        // No group: `(a) or display: grid` is invalid, like browsers.
        return None;
    }
    let close = find_matching_paren(tokens)?;
    let body = &tokens[1..close];
    let rest = &tokens[close + 1..];
    // Nested condition first. The body of a declaration leaf cannot
    // parse as a condition (it starts with an ident, never `(` or
    // `not`), so the try-order cannot mis-fire.
    if let Some(cond) = parse_condition(body, depth + 1) {
        return Some((cond, rest));
    }
    parse_declaration_leaf(body).map(|ok| (Cond::Leaf(ok), rest))
}

/// Index of the `)` closing the `(` at `tokens[0]`, counting
/// function tokens, brackets, and braces as openers. `None` when
/// unbalanced — `((display: grid)` then becomes a structural error,
/// exactly like the browsers' fill.
///
/// Local mirror of cascade.rs's private `find_matching_close` (which
/// lives behind a private module): the same three-openers counting
/// as the token-level declaration splitter in parse.rs. Marked as a
/// mirror; when one of those helpers is ever made `pub(crate)` this
/// copy should be deleted in its favor.
fn find_matching_paren(tokens: &[Token]) -> Option<usize> {
    let mut depth: u32 = 1;
    for (i, t) in tokens.iter().enumerate().skip(1) {
        match t {
            Token::Function(_) | Token::LParen | Token::LBracket | Token::LBrace => depth += 1,
            Token::RParen | Token::RBracket | Token::RBrace => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse a paren body as `prop : value` and return its support
/// answer. `None` is the shape error: not a declaration form at all.
///
/// Shape rules (mirroring parse.rs's private
/// `split_declaration_name`, which needs a local mirror for the
/// same reason as [`find_matching_paren`]):
/// - exactly one ident before the first top-level `:` (depth-
///   tracked so a colon inside `url(...)` etc. does not split there);
/// - at least one token after the colon (`(color:)` is invalid —
///   probed: `false` in a browser, `None` here, per the module
///   contract that structural failures stay `None`);
/// - nothing else before the colon, and no top-level `;` in the
///   body (`(color: red;)`/`(color: red; display: none)` are not
///   declarations — browsers: same).
///
/// A *well-formed* declaration whose value fails the engine's
/// grammar yields `Some(false)`, never `None` — the
/// "prefer Some(false) over None for well-formed-but-unsupported"
/// contract.
fn parse_declaration_leaf(body: &[Token]) -> Option<bool> {
    // First top-level colon. Comments never appear (the tokenizer
    // drops them), so `(color: /* c */ red)` just works. A top-level
    // `;` before the colon (there can be none after it — the check
    // below) means this is not one declaration.
    let mut depth: u32 = 0;
    let mut colon = None;
    for (i, t) in body.iter().enumerate() {
        match t {
            Token::Function(_) | Token::LParen | Token::LBrace | Token::LBracket => depth += 1,
            Token::RParen | Token::RBrace | Token::RBracket => depth = depth.saturating_sub(1),
            Token::Semicolon if depth == 0 => return None,
            Token::Colon if depth == 0 => {
                colon = Some(i);
                break;
            }
            _ => {}
        }
    }
    let colon = colon?;
    // Exactly one ident before it, nothing else.
    let name = match &body[..colon] {
        [Token::Ident(n)] => n.as_str(),
        _ => return None,
    };
    // Non-empty value, with no top-level `;` inside it either: a
    // leaf holds exactly one declaration, so `(color: red;)` is a
    // shape error like `(color: red; display: none)` (browsers:
    // both `false`).
    let value_toks = &body[colon + 1..];
    if value_toks.is_empty() {
        return None;
    }
    if has_top_level_semicolon(value_toks) {
        return None;
    }
    Some(declaration_supported(name, value_toks))
}

/// Whether the token slice holds a depth-0 `;` (the same depth
/// counting as [`find_matching_paren`], so a `;` inside `url(...)`
/// or a function argument does not count).
fn has_top_level_semicolon(toks: &[Token]) -> bool {
    let mut depth: u32 = 0;
    toks.iter().any(|t| {
        let hit = matches!(t, Token::Semicolon if depth == 0);
        match t {
            Token::Function(_) | Token::LParen | Token::LBrace | Token::LBracket => depth += 1,
            Token::RParen | Token::RBrace | Token::RBracket => depth = depth.saturating_sub(1),
            _ => {}
        }
        hit
    })
}

/// A well-formed declaration leaf's support answer.
///
/// - Custom properties (`--x`, `--foo …`) are always supported when
///   shaped: their values are token streams with no grammar to
///   check (browsers: same).
/// - An unknown property name (`-webkit-transform`, `bogus`) is
///   never supported. The gate must come *before* the funnel below
///   because [`is_valid_for_property`]'s catch-all arm accepts
///   unknown names (it trusts the caller to have checked the name
///   already; see the `_ =>` arm at its bottom).
/// - A value containing a `var()` reference anywhere is supported
///   (pending-substitution semantics, CSS Custom Properties L1
///   §3.3; browsers: same). Checked on the raw value *tokens* —
///   before the funnel — because the round-trip below drops
///   `var()`-bearing values it cannot resolve (`rgb(1, var(--x))`
///   never survives `parse_declarations`, but Chrome answers
///   `true` for it).
/// - Otherwise the value runs through the engine's real
///   declaration machinery — `parse_declarations` + the grammar
///   check — the same funnel the `bowser_js` CSSOM shim's
///   `el.style`/`CSS.supports` path uses.
fn declaration_supported(name: &str, value_toks: &[Token]) -> bool {
    // Custom property names are case-sensitive; every other name
    // matches ASCII-case-insensitively (CSS Syntax 3 §5), and the
    // atom table is lowercase, so lowercase before the lookup
    // (mirroring `PropertyName::intern_lowered`).
    if name.starts_with("--") {
        return true;
    }
    let lowered = name.to_ascii_lowercase();
    if PropertyAtom::lookup(&lowered).is_none() {
        return false;
    }
    if tokens_contain_var(value_toks) {
        return true;
    }
    // Round-trip the tokens back to text and let the engine's own
    // declaration parser do the work: it expands shorthands, drops
    // invalid values, and interns the name. This is the same
    // round-trip the `bowser_js` CSSOM shim relies on.
    //
    // One splice first (see [`splice_sign_spaces`]): a `+`/`-` delim
    // directly followed by a number-ish token would otherwise glue
    // in the re-tokenized text (`10px+2em` absorbs the `+` into the
    // dimension and the calc `+` operator vanishes).
    let spaced = splice_sign_spaces(value_toks);
    let text = format!("{lowered}: {}", serialize_tokens(&spaced));
    let mut found = false;
    let mut ok = true;
    for d in parse_declarations(&text) {
        found = true;
        ok &= single_declaration_is_supported(&d);
    }
    found && ok
}

/// Copy of `toks` with a whitespace token inserted after every
/// `+`/`-` delim that directly precedes a number, dimension, or
/// percentage — see [`declaration_supported`]. The authoritative fix
/// belongs in `serialize_tokens`' `needs_separator` table, which
/// covers `-` but not `+`; this module cannot edit token.rs, so the
/// splice is local (and harmless where the table already worked).
fn splice_sign_spaces(toks: &[Token]) -> Vec<Token> {
    let mut out = Vec::with_capacity(toks.len() + 4);
    let mut i = 0;
    while i < toks.len() {
        out.push(toks[i].clone());
        let sign_before_number = matches!(toks[i], Token::Delim('+'))
            && matches!(
                toks.get(i + 1),
                Some(Token::Number { .. } | Token::Dimension { .. } | Token::Percentage(_))
            );
        if sign_before_number {
            out.push(Token::Whitespace);
        }
        i += 1;
    }
    out
}

/// Whether a token slice holds a `var()` function token anywhere
/// (nested included). Mirror of parse.rs's private `tokens_contain_var`
/// shape; the parse-side helper answers the same question over a
/// [`CssValue`], but the leaf needs the answer before that parse.
fn tokens_contain_var(toks: &[Token]) -> bool {
    toks.iter()
        .any(|t| matches!(t, Token::Function(n) if n.eq_ignore_ascii_case("var")))
}

/// One parsed declaration's support answer, mirroring the funnel the
/// `bowser_js` CSSOM shim uses for `el.style` + `CSS.supports`
/// (`parse_valid_style_decls` in bindings.rs):
/// - CSS-wide keywords (`inherit`, `initial`, `unset`, `revert`,
///   `revert-layer`) are always supported;
/// - the four physical + four logical inset properties reject math
///   angles (`calc(20deg)`), the CSSOM parse-time rule;
/// - otherwise [`is_valid_for_property`] is the grammar check.
fn single_declaration_is_supported(d: &Declaration) -> bool {
    if is_css_wide_keyword(&d.value) {
        return true;
    }
    let prop = d.property.as_str();
    if INSET_PROPS.contains(&prop) && d.value.contains_angle() {
        return false;
    }
    is_valid_for_property(prop, &d.value)
}

/// Inset properties in the `calc(20deg)` angle check, mirroring the
/// `bowser_js` CSSOM shim's inset angle rule (and the browsers'
/// parse-time rejection of angle-typed math for insets).
const INSET_PROPS: &[&str] = &[
    "top",
    "right",
    "bottom",
    "left",
    "inset-block-start",
    "inset-block-end",
    "inset-inline-start",
    "inset-inline-end",
];

#[cfg(test)]
mod tests {
    use super::*;

    // -- happy path from the brief --------------------------------------

    #[test]
    fn basic_declarations() {
        assert_eq!(supports("(display: grid)"), Some(true));
        assert_eq!(supports("(display: flex)"), Some(true));
        assert_eq!(supports("(display: bogus)"), Some(false));
        assert_eq!(supports("(color: red)"), Some(true));
        assert_eq!(supports("(color: banana)"), Some(false));
    }

    #[test]
    fn webkit_prefix_property_is_unknown() {
        assert_eq!(
            supports("(-webkit-transform: translateX(1px))"),
            Some(false)
        );
        assert_eq!(supports("(-moz-box-sizing: border-box)"), Some(false));
    }

    #[test]
    fn prefixes_and_unknown_names() {
        assert_eq!(supports("(bogus-prop: 1px)"), Some(false));
        assert_eq!(supports("(-x-: 1)"), Some(false));
        // Custom properties are shape-valid, always supported.
        assert_eq!(supports("(--foo: 1px)"), Some(true));
        assert_eq!(supports("(--foo: a b c)"), Some(true));
        assert_eq!(supports("(--:)"), None);
    }

    #[test]
    fn malformed_structural_no_answer() {
        // Empty / whitespace / comment-only.
        assert_eq!(supports(""), None);
        assert_eq!(supports("   "), None);
        assert_eq!(supports("/* only a comment */"), None);
        // Unbalanced parens.
        assert_eq!(supports("((display: grid)"), None);
        assert_eq!(supports("(display: grid))"), None);
        // Missing value after the colon.
        assert_eq!(supports("(color:)"), None);
        assert_eq!(supports("(color: )"), None);
        // Not a declaration shape.
        assert_eq!(supports("(foo bar)"), None);
        assert_eq!(supports("(4px: red)"), None);
        assert_eq!(supports("()"), None);
        // A bare condition with no grouping parens.
        assert_eq!(supports("display: grid"), None);
        assert_eq!(supports("color:red"), None);
    }

    #[test]
    fn not_and_or() {
        assert_eq!(supports("not (display: grid)"), Some(false));
        assert_eq!(supports("not (display: bogus)"), Some(true));
        assert_eq!(supports("not not (display: grid)"), None);
        assert_eq!(supports("(display: grid) and (color: red)"), Some(true));
        assert_eq!(
            supports("(display: grid) and (display: bogus)"),
            Some(false)
        );
        assert_eq!(supports("(display: grid) or (display: bogus)"), Some(true));
        assert_eq!(
            supports("(display: bogus) or (display: bogus)"),
            Some(false)
        );
        // Case-insensitive operators.
        assert_eq!(supports("NOT (display: grid)"), Some(false));
        assert_eq!(supports("(display: grid) OR (display: bogus)"), Some(true));
        assert_eq!(supports("(display: grid) And (color: red)"), Some(true));
    }

    #[test]
    fn precedence_pinned() {
        // `and`/`or` cannot mix in one chain: the canonical precedence
        // example is written with explicit grouping parens. Without
        // them the text matches no production (Chrome: false → None).
        assert_eq!(
            supports("((display: grid) and (display: bogus)) or (color: red)"),
            Some(true)
        );
        assert_eq!(
            supports("(display: bogus) and ((display: grid) or (display: flex))"),
            Some(false)
        );
        // Mixed without grouping is structurally invalid.
        assert_eq!(
            supports("(display: grid) and (color: red) or (display: flex)"),
            None
        );
        // `not` cannot be an operand either. (Chrome: false.)
        assert_eq!(supports("(display: grid) and not (display: bogus)"), None);
        assert_eq!(supports("not (display: grid) and (color: red)"), None);
        // …but inside its own parens a `not` chains fine.
        assert_eq!(
            supports("(not (display: bogus)) and (color: red)"),
            Some(true)
        );
        assert_eq!(
            supports("(not (display: grid)) or (color: red)"),
            Some(true)
        );
    }

    #[test]
    fn whitespace_variants() {
        assert_eq!(supports(" (display:grid) "), Some(true));
        assert_eq!(supports("(display:grid)"), Some(true));
        assert_eq!(supports("( display : grid )"), Some(true));
        assert_eq!(supports("(display:\tgrid)"), Some(true));
        assert_eq!(supports("(color: /* c */ red)"), Some(true));
        assert_eq!(supports("/* lead */ (display: grid)"), Some(true));
        assert_eq!(
            supports("(display: grid) /* mid */ or (color: red)"),
            Some(true)
        );
        // Newlines are whitespace.
        assert_eq!(supports("(display: grid)\nand\n(color: red)"), Some(true));
    }

    #[test]
    fn glue_is_not_a_condition() {
        // `(a)and(b)` tokens glue into a `Function("and")`.
        assert_eq!(supports("(display:grid)and(color:red)"), None);
        assert_eq!(supports("(color: red)and(color: blue)"), None);
        // `not(` likewise.
        assert_eq!(supports("not(display: grid)"), None);
        // `and`/`or`/`not` alone, doubled, or in operand position.
        assert_eq!(supports("and"), None);
        assert_eq!(supports("or"), None);
        assert_eq!(supports("not"), None);
        assert_eq!(supports("and or"), None);
        assert_eq!(supports("(display: grid) and"), None);
        assert_eq!(supports("(display: grid) or"), None);
        assert_eq!(supports("and (display: grid)"), None);
    }

    #[test]
    fn case_insensitive_terms() {
        assert_eq!(supports("(DISPLAY: GRID)"), Some(true));
        assert_eq!(supports("(Display: Grid)"), Some(true));
    }

    #[test]
    fn supports_condition_alias() {
        assert_eq!(supports_condition("(display: grid)"), Some(true));
        assert_eq!(supports_condition("not (display: grid)"), Some(false));
        assert_eq!(supports_condition("(color:)"), None);
    }

    #[test]
    fn declaration_validation_uses_engine_grammar() {
        // Angles never belong in inset lengths: parse-time rejection.
        assert_eq!(supports("(top: calc(20deg))"), Some(false));
        assert_eq!(supports("(top: calc(10px + 2em))"), Some(true));
        // Shorthands validate through their longhands.
        assert_eq!(supports("(font: 12px serif)"), Some(true));
        assert_eq!(supports("(margin: 1px 2px)"), Some(true));
        assert_eq!(supports("(background: inherit)"), Some(true));
        assert_eq!(supports("(border: inherit)"), Some(true));
        assert_eq!(supports("(transition: color 1s ease-in)"), Some(true));
        assert_eq!(supports("(aspect-ratio: 16 / 9)"), Some(true));
        assert_eq!(
            supports("(grid-template-columns: repeat(2, 100px))"),
            Some(true)
        );
        // Bare functions inside values are not valid transforms.
        assert_eq!(supports("(transform: translateX(1px))"), Some(true));
        assert_eq!(supports("(color: rgb(1,2,3))"), Some(true));
        assert_eq!(supports("(color: #ff0000)"), Some(true));
        assert_eq!(supports("(top: 4px)"), Some(true));
        // Negative-margin parity with the cascade's grammar table.
        assert_eq!(supports("(margin-top: -5px)"), Some(true));
        assert_eq!(supports("(padding-top: -5px)"), Some(false));
    }

    #[test]
    fn css_wide_keywords_and_var() {
        for kw in ["inherit", "initial", "unset", "revert", "revert-layer"] {
            assert_eq!(supports(&format!("(color: {kw})")), Some(true), "{kw}");
        }
        // A single var() reference is supported (pending-substitution).
        assert_eq!(supports("(display: var(--x))"), Some(true));
        assert_eq!(supports("(display: VAR(--x, 10px))"), Some(true));
        // Nested var() stays supported: substitution could make it valid.
        assert_eq!(supports("(color: rgb(1, var(--x)))"), Some(true));
        // A var() anywhere makes the value pending-substitution, so
        // trailing tokens after a top-level `var()` do not matter
        // either — the probed Chrome answer for `var(--x) grid` is
        // `true`, and the token-level check above matches it.
        assert_eq!(supports("(display: var(--x) grid)"), Some(true));
    }

    #[test]
    fn important_and_semicolons() {
        // `!important` is part of the value here, matched to browsers.
        assert_eq!(supports("(color: red !important)"), Some(true));
        assert_eq!(supports("(color: red !IMPORTANT)"), Some(true));
        // A `;` inside a leaf is not part of the supports grammar.
        assert_eq!(supports("(color: red;)"), None);
        assert_eq!(supports("(color: red; display: none)"), None);
    }

    #[test]
    fn deep_nesting_fails_closed() {
        let mut text = String::from("(display: grid)");
        for _ in 0..(MAX_DEPTH + 2) {
            text = format!("({text})");
        }
        assert_eq!(supports(&text), None);
    }
}
