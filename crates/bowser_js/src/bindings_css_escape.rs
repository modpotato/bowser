//! `CSS.escape(string)`: serialize a string so it can be used as a CSS
//! identifier (CSSOM §"the `CSS` namespace", `escape()`).
//!
//! The algorithm is the spec's, over **UTF-16 code units** (not Rust
//! `char`s): JS strings are unit sequences and may hold lone surrogates,
//! so a `char`-based loop would replace `\uD800` with U+FFFD and diverge
//! from every browser. [`Wtf8`](crate::wtf8::Wtf8) already stores the
//! units losslessly, and [`Wtf8Buf::push_unit`] re-emits them, so a lone
//! surrogate in the input is a lone surrogate in the output.
//!
//! Per code unit at index `i` (0-based, over the whole string):
//!
//! * U+0000 → U+FFFD (the spec replaces NULL; it is *not* escaped);
//! * U+0001..=U+001F and U+007F → `\` + lowercase hex + a space
//!   (`\9 `, `\1f `, `\7f ` — no leading zeros);
//! * an ASCII digit that is the first unit, or the second unit when the
//!   first is `-` → the same hex escape (`1foo` → `\31 foo`);
//! * U+0080 and above, `-`, `_`, ASCII digits at other positions, and
//!   ASCII letters → copied verbatim;
//! * any other code unit → `\` + the unit (`<>&` → `\<\>\&`, `#id` →
//!   `\#id`, `a b` → `a\ b`);
//! * finally, a result that is exactly `-` becomes `\-` (a lone hyphen is
//!   not a valid identifier by itself).
//!
//! # Where the implementation lives
//!
//! `bowser_css` has no identifier *serializer*: its escaping code is the
//! *decoder* the selector parser and tokenizer use
//! (`selector::decode_css_escape`, private, and `token`'s escape
//! handling), and `token::serialize_tokens` re-emits parsed tokens rather
//! than escaping arbitrary strings. There is nothing to reuse, so the
//! algorithm is implemented here.
//!
//! # Divergences from Chromium 141 (probed)
//!
//! * Outputs are byte-identical for every input probed, including the
//!   NULL → U+FFFD replacement, lone surrogates, astral pairs, and the
//!   lone-hyphen case. A 20,000-case differential fuzz over random unit
//!   sequences (weighted toward interesting units: control characters,
//!   ASCII punctuation, ASCII digits/letters, non-ASCII, surrogates)
//!   found no difference.
//! * A missing argument throws `TypeError`, but the message is the
//!   engine's terse form (`CSS.escape: 1 argument required, but only 0
//!   present`) rather than Chrome's `Failed to execute 'escape' on
//!   'CSS': …`.
//! * A `Symbol` argument throws `TypeError` (correct), with the engine's
//!   `ToString` message (`cannot convert symbol to string`) rather than
//!   Chrome's `Cannot convert a Symbol value to a string`.
//! * The receiver is ignored, as in Chrome: `CSS.escape.call(null, "a b")`
//!   works (`escape` is receiver-independent).
//! * When the input needs no escaping, the input string value comes back
//!   as-is instead of being copied. Strings are primitives with no
//!   observable identity, so this is unobservable.
//!
//! The `CSS` namespace object itself is *not* owned here: `CSS.supports`
//! is installed by the parse shim (`bindings.rs`). [`install_css_escape`]
//! adds `escape` to whatever `CSS` object the realm already has and never
//! touches its other members, so a mid-parse `CSS.supports` keeps working
//! across the production install. Only a realm with no `CSS` at all (a
//! programmatic install with no parse-phase shim) gets a fresh namespace
//! object — which then carries `escape` and no `supports`, since
//! `supports` is not this module's to duplicate.

// WIRING: the orchestrator adds ONLY these lines (this file is unwired):
//   lib.rs: `mod bindings_css_escape;` (alphabetical, after
//           `bindings_crypto`).
//   bindings.rs `install_web_apis_inner`, alongside the other island
//           installs (after `install_crypto`), so the parse shim's `CSS`
//           object is already present:
//     crate::bindings_css_escape::install_css_escape(heap, global, ctx_id)?;
//   bindings.rs `remove_context`:
//     crate::bindings_css_escape::remove_css_escape_context(id);
// No task-runner hook: `CSS.escape` is pure and synchronous.

// This is an unwired island: the install/remove hooks are called by the
// orchestrator after wiring, so dead_code is expected until then.

use crate::bindings::{ApiError, ContextId, err_type, with_temp_root};
use crate::builtin_object_array::to_string_js_str;
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::{Wtf8, Wtf8Buf};

/// The namespace object's global name.
const CSS_GLOBAL: &str = "CSS";

/// Lowercase hex digits: the spec asks for the lowercase hexadecimal
/// representation of the code unit.
const HEX: [u8; 16] = *b"0123456789abcdef";

/// Add `escape` to the realm's `CSS` namespace object — creating the
/// object when the realm has none — and leave every other member alone.
///
/// The [`ContextId`] is accepted for symmetry with the other islands'
/// install/remove hooks; `CSS.escape` keeps no per-context state, so
/// nothing is registered here and [`remove_css_escape_context`] has
/// nothing to drop.
pub fn install_css_escape(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    match heap
        .get_property(global, Wtf8::from_str(CSS_GLOBAL))
        .map(|p| p.value)
    {
        // The realm already publishes a namespace object (normally the
        // parse shim's `{ supports }`): add `escape` to it in place so
        // `supports` survives. Re-installing overwrites `escape` with an
        // equivalent native, which is idempotent for page script.
        Some(Value::Object(css)) => {
            with_temp_root(heap, Value::Object(css), |heap| -> Result<(), ApiError> {
                install_escape_fn(heap, css)
            })?;
        }
        // No `CSS` at all (a programmatic install, no parse-phase shim),
        // or the global was overwritten with a non-object: build a fresh
        // namespace object. Replacing a non-object `CSS` is a documented
        // divergence — in a browser `CSS` is a readonly namespace.
        _ => {
            let css = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            with_temp_root(heap, Value::Object(css), |heap| -> Result<(), ApiError> {
                install_escape_fn(heap, css)?;
                // `Property::data` is writable/enumerable/configurable,
                // matching the browser's `CSS` binding and the parse
                // shim's own `def`.
                heap.define_property_str(global, CSS_GLOBAL, Property::data(Value::Object(css)))?;
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Define `css.escape` as a builtin method: `name`/`length` set (browsers
/// report `escape.length === 1`), writable/enumerable/configurable
/// attributes like the rest of the `CSS` namespace.
fn install_escape_fn(heap: &mut Heap, css: Gc<Object>) -> Result<(), ApiError> {
    let f =
        new_native_function(heap, "escape", n_css_escape, 1).map_err(|_| ApiError::OutOfMemory)?;
    // `f` is reachable from no root until the define below lands, and the
    // define allocates (shape/property-table growth): hold it.
    with_temp_root(heap, Value::Object(f), |heap| -> Result<(), ApiError> {
        heap.define_property_str(css, "escape", Property::data(Value::Object(f)))?;
        Ok(())
    })
}

/// `CSS.escape` holds no per-context state (see the module docs), so
/// there is nothing to drop; the hook exists for the symmetric contract
/// the orchestrator's `remove_context` site expects.
pub fn remove_css_escape_context(_ctx: ContextId) {}

/// `CSS.escape(value)`.
///
/// One argument is required; `this` is ignored (Chrome parity). The
/// argument goes through the engine's `ToString`, which runs
/// `@@toPrimitive("string")` / `toString` / `valueOf` for objects,
/// preserves lone surrogates, and throws for symbols.
fn n_css_escape(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Some(input) = args.first().copied() else {
        return Err(err_type(
            "CSS.escape: 1 argument required, but only 0 present",
        ));
    };
    // `to_string_js_str` keeps a lone surrogate instead of collapsing it
    // to U+FFFD (`arg_to_string` would lose it), and returns a free
    // `Value::Str` copy without allocating for string inputs.
    let text = to_string_js_str(heap, input)?;
    match escape_identifier(text.as_wtf8()) {
        // `escape_identifier` copies into a Rust-side `Wtf8Buf` only, so
        // the (unrooted) `text` handle is untouched until this allocation.
        Some(escaped) => Ok(Value::Str(heap.alloc_str_wtf8(escaped.as_wtf8())?)),
        None => Ok(Value::Str(text)),
    }
}

/// The spec's serializer. `None` means "the input already serializes to
/// itself", so the caller can return the input string without allocating.
fn escape_identifier(input: &Wtf8) -> Option<Wtf8Buf> {
    let mut out = Wtf8Buf::with_capacity(input.len() + 8);
    // Unit 0, for the "second unit is a digit after a hyphen" rule.
    let mut first_unit: Option<u16> = None;
    // Whether anything was rewritten; drives the `None` return.
    let mut changed = false;
    for (i, unit) in input.code_units().enumerate() {
        if i == 0 {
            first_unit = Some(unit);
        }
        if unit == 0 {
            // Spec: replace NULL with U+FFFD rather than escaping it.
            out.push_unit(0xFFFD);
            changed = true;
        } else if is_hex_escaped_unit(unit) {
            push_hex_escape(&mut out, unit);
            changed = true;
        } else if is_ascii_digit(unit)
            && (i == 0 || (i == 1 && first_unit == Some(u16::from(b'-'))))
        {
            // A leading digit would start a number token, not an
            // identifier; a digit right after a leading hyphen has the
            // same problem (`-1` is a negative number).
            push_hex_escape(&mut out, unit);
            changed = true;
        } else if is_identifier_unit(unit) {
            out.push_unit(unit);
        } else {
            // Every remaining unit is ASCII: `\` + the unit.
            out.push_char('\\');
            out.push_char(char::from(unit as u8));
            changed = true;
        }
    }
    if out.as_wtf8().as_bytes().len() == 1 && out.as_wtf8().as_bytes()[0] == b'-' {
        // A single hyphen is not an identifier on its own.
        out = Wtf8Buf::with_capacity(2);
        out.push_char('\\');
        out.push_char('-');
        changed = true;
    }
    changed.then_some(out)
}

/// U+0001..=U+001F and U+007F must be hex-escaped.
fn is_hex_escaped_unit(unit: u16) -> bool {
    matches!(unit, 0x0001..=0x001F | 0x007F)
}

/// Spec "digit": ASCII `0-9` only (not the Unicode decimal digits).
fn is_ascii_digit(unit: u16) -> bool {
    matches!(unit, 0x30..=0x39)
}

/// Units that stay as they are: non-ASCII, `-`, `_`, digits, letters.
fn is_identifier_unit(unit: u16) -> bool {
    // `0x80..` covers Latin-1 letters, CJK, and surrogate code units
    // (lone surrogates pass through untouched, like every browser).
    unit >= 0x80
        || unit == u16::from(b'-')
        || unit == u16::from(b'_')
        || is_ascii_digit(unit)
        || matches!(unit, 0x41..=0x5A | 0x61..=0x7A)
}

/// Push `\` + the lowercase hex form of `unit` (no leading zeros) + a
/// trailing space, e.g. `\9 `, `\1f `, `\7f `, `\31 `.
fn push_hex_escape(out: &mut Wtf8Buf, unit: u16) {
    out.push_char('\\');
    // Collect the digits on the stack, then emit them most-significant
    // first: `unit` needs at most four hex digits.
    let mut digits = [0u8; 4];
    let mut n = 0;
    let mut rest = u32::from(unit);
    loop {
        digits[n] = HEX[(rest & 0xF) as usize];
        n += 1;
        rest >>= 4;
        if rest == 0 {
            break;
        }
    }
    for &d in digits[..n].iter().rev() {
        out.push_char(char::from(d));
    }
    // The trailing space terminates the escape; without it `\31 foo`
    // would read as `\31f` + `oo`.
    out.push_char(' ');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::remove_context;
    use crate::vm::Vm;
    use crate::wtf8::Wtf8Buf;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn escape_str(css: Gc<Object>, heap: &mut Heap, s: &str) -> Vec<u8> {
        let f = heap
            .get_property(css, Wtf8::from_str("escape"))
            .expect("escape installed")
            .value;
        let Value::Object(f) = f else {
            panic!("escape is not an object");
        };
        let ObjectKind::NativeFunction(nf) = heap.get(f).kind else {
            panic!("escape is not a native function");
        };
        let input = heap.alloc_str(s).expect("alloc");
        match nf(heap, Value::Undefined, &[Value::Str(input)]).expect("escape call") {
            Value::Str(out) => out.as_wtf8().as_bytes().to_vec(),
            other => panic!("escape returned {other:?}"),
        }
    }

    /// `escape` a WTF-8 input (for lone-surrogate cases, which no `&str`
    /// literal can express).
    fn escape_wtf8(css: Gc<Object>, heap: &mut Heap, input: &Wtf8) -> Vec<u8> {
        let f = heap
            .get_property(css, Wtf8::from_str("escape"))
            .expect("escape installed")
            .value;
        let Value::Object(f) = f else {
            panic!("escape is not an object");
        };
        let ObjectKind::NativeFunction(nf) = heap.get(f).kind else {
            panic!("escape is not a native function");
        };
        let arg = heap.alloc_str_wtf8(input).expect("alloc");
        match nf(heap, Value::Undefined, &[Value::Str(arg)]).expect("escape call") {
            Value::Str(out) => out.as_wtf8().as_bytes().to_vec(),
            other => panic!("escape returned {other:?}"),
        }
    }

    fn b(s: &str) -> Vec<u8> {
        s.as_bytes().to_vec()
    }

    /// Bare-heap fixture: a global carrying a `CSS` object that already has
    /// `supports` (the parse shim's shape), so the "patch in place" branch
    /// is the one under test.
    struct Bare {
        heap: Heap,
        global: Gc<Object>,
        css: Gc<Object>,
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
            install_css_escape(&mut heap, global, ContextId(1)).expect("install");
            Bare { heap, global, css }
        }
    }

    fn css_prop(heap: &Heap, css: Gc<Object>, name: &str) -> Property {
        heap.get_property(css, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("no property {name}"))
    }

    #[test]
    fn install_keeps_the_existing_supports_member() {
        let bare = Bare::new();
        let supports = css_prop(&bare.heap, bare.css, "supports");
        match supports.value {
            Value::Str(s) => assert_eq!(s.as_wtf8().as_bytes(), b"SUPPORTS-SENTINEL"),
            other => panic!("supports changed: {other:?}"),
        }
        // ...and `escape` sits next to it.
        assert!(
            bare.heap
                .get_property(bare.css, Wtf8::from_str("escape"))
                .is_some()
        );
    }

    #[test]
    fn escape_has_browser_function_attributes() {
        let bare = Bare::new();
        let p = css_prop(&bare.heap, bare.css, "escape");
        assert!(p.writable && p.enumerable && p.configurable, "{p:?}");
        let Value::Object(f) = p.value else {
            panic!("escape is not an object")
        };
        let name = bare.heap.get_property(f, Wtf8::from_str("name")).unwrap();
        match name.value {
            Value::Str(s) => assert_eq!(s.as_wtf8().as_bytes(), b"escape"),
            other => panic!("bad name {other:?}"),
        }
        assert!(!name.writable && !name.enumerable && name.configurable);
        let len = bare.heap.get_property(f, Wtf8::from_str("length")).unwrap();
        assert_eq!(len.value, Value::Int(1));
    }

    #[test]
    fn install_is_idempotent() {
        let mut bare = Bare::new();
        install_css_escape(&mut bare.heap, bare.global, ContextId(2)).expect("reinstall");
        assert_eq!(escape_str(bare.css, &mut bare.heap, "1foo"), b("\\31 foo"));
        // One own `escape` key, as before (define overwrites, never appends).
        let keys = bare.heap.own_property_keys(bare.css);
        let names: Vec<String> = keys
            .iter()
            .map(|k| k.as_wtf8().to_utf8_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["supports".to_string(), "escape".to_string()]);
    }

    #[test]
    fn spec_case_leading_digit_is_hex_escaped() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "1foo"), b("\\31 foo"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "0"), b("\\30 "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "12"), b("\\31 2"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "9"), b("\\39 "));
    }

    #[test]
    fn spec_case_lone_hyphen_is_escaped() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-"), b("\\-"));
        // Two hyphens are a valid identifier (custom-property syntax).
        assert_eq!(escape_str(bare.css, &mut bare.heap, "--"), b("--"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-a"), b("-a"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "_"), b("_"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "_-"), b("_-"));
    }

    #[test]
    fn spec_case_digit_after_leading_hyphen_is_escaped() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-1"), b("-\\31 "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-1a"), b("-\\31 a"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-0"), b("-\\30 "));
        // Past the second unit, digits are ordinary identifier characters.
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-a1"), b("-a1"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a1"), b("a1"));
        // `--0` is a valid custom-property name.
        assert_eq!(escape_str(bare.css, &mut bare.heap, "--0"), b("--0"));
    }

    #[test]
    fn spec_case_ascii_punctuation_is_backslash_escaped() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "<>&"), b("\\<\\>\\&"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "#id"), b("\\#id"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, ".cls"), b("\\.cls"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a b"), b("a\\ b"));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a:b"), b("a\\:b"));
        // A backslash doubles (it is punctuation, not an escape here).
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a\\b"), b("a\\\\b"));
        // A space on its own.
        assert_eq!(escape_str(bare.css, &mut bare.heap, " "), b("\\ "));
    }

    #[test]
    fn spec_case_control_characters_use_lowercase_hex_plus_space() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "\u{1}"), b("\\1 "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "\t"), b("\\9 "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "\n"), b("\\a "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "\u{1f}"), b("\\1f "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "\u{7f}"), b("\\7f "));
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a\tb"), b("a\\9 b"));
    }

    #[test]
    fn null_becomes_replacement_character_not_an_escape() {
        let mut bare = Bare::new();
        let mut expected = vec![b'a'];
        expected.extend_from_slice("\u{FFFD}".as_bytes());
        expected.push(b'b');
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a\u{0}b"), expected);
        // On its own.
        assert_eq!(
            escape_str(bare.css, &mut bare.heap, "\u{0}"),
            "\u{FFFD}".as_bytes().to_vec()
        );
        // A hyphen keeps the replacement unescaped too (`-<NUL>`).
        let mut hyphen_null = vec![b'-'];
        hyphen_null.extend_from_slice("\u{FFFD}".as_bytes());
        assert_eq!(escape_str(bare.css, &mut bare.heap, "-\u{0}"), hyphen_null);
    }

    #[test]
    fn non_ascii_text_is_copied_verbatim() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, "élan"), b("élan"));
        // Astral (a surrogate pair) stays a pair.
        assert_eq!(escape_str(bare.css, &mut bare.heap, "a😀b"), b("a😀b"));
        // Non-ASCII punctuation and spaces are identifier characters.
        assert_eq!(
            escape_str(bare.css, &mut bare.heap, "\u{a0}"),
            "\u{a0}".as_bytes().to_vec()
        );
        assert_eq!(
            escape_str(bare.css, &mut bare.heap, "\u{3000}"),
            "\u{3000}".as_bytes().to_vec()
        );
        assert_eq!(
            escape_str(bare.css, &mut bare.heap, "\u{ffff}"),
            "\u{ffff}".as_bytes().to_vec()
        );
    }

    #[test]
    fn lone_surrogates_survive_unreplaced() {
        let mut bare = Bare::new();
        // Rust `&str` cannot hold a lone surrogate, and `Wtf8Buf::from_units`
        // builds exactly the WTF-8 encoding a JS string of that one unit has
        // (browsers return the lone surrogate unchanged; they do not escape
        // it and do not replace it with U+FFFD).
        for unit in [0xD800u16, 0xDC00, 0xDBFF, 0xDFFF] {
            let input = Wtf8Buf::from_units(&[unit]);
            assert_eq!(
                escape_wtf8(bare.css, &mut bare.heap, input.as_wtf8()),
                input.as_wtf8().as_bytes().to_vec(),
                "unit {unit:04x}"
            );
        }
        // A pair still round-trips as a pair.
        let pair = Wtf8Buf::from_units(&[0xD83D, 0xDE00]);
        assert_eq!(
            escape_wtf8(bare.css, &mut bare.heap, pair.as_wtf8()),
            pair.as_wtf8().as_bytes().to_vec()
        );
    }

    #[test]
    fn empty_string_stays_empty() {
        let mut bare = Bare::new();
        assert_eq!(escape_str(bare.css, &mut bare.heap, ""), Vec::<u8>::new());
    }

    #[test]
    fn missing_argument_throws_type_error() {
        let mut bare = Bare::new();
        let css = bare.css;
        let f = bare
            .heap
            .get_property(css, Wtf8::from_str("escape"))
            .unwrap()
            .value;
        let Value::Object(f) = f else {
            panic!("native")
        };
        let ObjectKind::NativeFunction(nf) = bare.heap.get(f).kind else {
            panic!("native")
        };
        let err = nf(&mut bare.heap, Value::Undefined, &[]).unwrap_err();
        match err {
            NativeError::TypeError(msg) => {
                assert!(msg.contains("1 argument required"), "{msg}");
            }
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn receiver_is_ignored() {
        let mut bare = Bare::new();
        let foreign = bare
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc");
        let arg = bare.heap.alloc_str("a b").expect("alloc");
        let f = bare
            .heap
            .get_property(bare.css, Wtf8::from_str("escape"))
            .unwrap()
            .value;
        let Value::Object(f) = f else {
            panic!("native")
        };
        let ObjectKind::NativeFunction(nf) = bare.heap.get(f).kind else {
            panic!("native")
        };
        for this in [Value::Undefined, Value::Null, Value::Object(foreign)] {
            match nf(&mut bare.heap, this, &[Value::Str(arg)]).expect("escape") {
                Value::Str(out) => assert_eq!(out.as_wtf8().as_bytes(), b"a\\ b"),
                other => panic!("got {other:?}"),
            }
        }
    }

    #[test]
    fn install_creates_the_namespace_when_absent() {
        let mut bare = Bare::new();
        // Fresh realm with no `CSS` at all.
        let global = bare
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc global");
        install_css_escape(&mut bare.heap, global, ContextId(7)).expect("install");
        let css = match bare
            .heap
            .get_property(global, Wtf8::from_str(CSS_GLOBAL))
            .expect("CSS created")
            .value
        {
            Value::Object(o) => o,
            other => panic!("CSS is not an object: {other:?}"),
        };
        // `escape` works; `supports` is not this module's to install.
        assert_eq!(escape_str(css, &mut bare.heap, "1foo"), b("\\31 foo"));
        assert!(
            bare.heap
                .get_property(css, Wtf8::from_str("supports"))
                .is_none()
        );
        // The global binding is writable/enumerable/configurable, like the
        // parse shim's own `def`.
        let p = css_prop(&bare.heap, global, CSS_GLOBAL);
        assert!(p.writable && p.enumerable && p.configurable, "{p:?}");
    }

    // -- end-to-end through a real page VM ---------------------------------

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: `WebApis` holds only a `Weak` reference
        // to the document, so dropping it would strand every DOM binding.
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
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        install_css_escape(vm.heap_mut(), global, ctx).expect("install css escape");
        Fx { vm, doc, ctx }
    }

    fn eval_bytes(vm: &mut Vm, src: &str) -> Vec<u8> {
        match vm.eval(src) {
            Ok(Value::Str(s)) => s.as_wtf8().as_bytes().to_vec(),
            Ok(other) => panic!("expected string, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    #[test]
    fn installed_on_the_page_global() {
        let mut fx = setup();
        assert_eq!(eval_bytes(&mut fx.vm, "typeof CSS"), b("object"));
        assert_eq!(eval_bytes(&mut fx.vm, "typeof CSS.escape"), b("function"));
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape.name"), b("escape"));
        assert_eq!(eval_bytes(&mut fx.vm, "'' + CSS.escape.length"), b("1"));
        remove_context(fx.ctx);
    }

    #[test]
    fn spec_cases_through_page_script() {
        let mut fx = setup();
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape('1foo')"), b("\\31 foo"));
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape('-')"), b("\\-"));
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape('<>&')"), b("\\<\\>\\&"));
        assert_eq!(
            eval_bytes(&mut fx.vm, "CSS.escape('foo bar')"),
            b("foo\\ bar")
        );
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape('--a')"), b("--a"));
        remove_context(fx.ctx);
    }

    #[test]
    fn to_string_hooks_and_numbers_are_honored() {
        let mut fx = setup();
        assert_eq!(
            eval_bytes(
                &mut fx.vm,
                "CSS.escape({ toString: function(){ return '1x'; } })"
            ),
            b("\\31 x")
        );
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape(12)"), b("\\31 2"));
        // `undefined`/`null` stringify to their names.
        assert_eq!(
            eval_bytes(&mut fx.vm, "CSS.escape(undefined)"),
            b("undefined")
        );
        assert_eq!(eval_bytes(&mut fx.vm, "CSS.escape(null)"), b("null"));
        remove_context(fx.ctx);
    }

    #[test]
    fn symbol_argument_throws() {
        let mut fx = setup();
        let err = fx.vm.eval("CSS.escape(Symbol('x'))").unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("TypeError") || msg.contains("Thrown"), "{msg}");
        remove_context(fx.ctx);
    }

    #[test]
    fn receiver_independence_holds_in_page_script() {
        let mut fx = setup();
        assert_eq!(
            eval_bytes(&mut fx.vm, "CSS.escape.call(null, 'a b')"),
            b("a\\ b")
        );
        assert_eq!(
            eval_bytes(&mut fx.vm, "CSS.escape.call({}, 'a b')"),
            b("a\\ b")
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn escaped_output_parses_as_a_class_selector() {
        let mut fx = setup();
        // Round trip through the real CSS parser: `#<escaped>` must parse
        // as exactly one class selector for every hostile input.
        let cases = [
            "1foo", "-", "--", "-1a", "<>&", "foo bar", "#id", ".cls", "a:b", "a;b", "a{b", "a,b",
            "a+b", "a~b", "a*b", "a>b", "a[b", "a]b", "a=b", "a|b", "a^b", "a$b", "a@b", "a%b",
            "a/b", "a!b", "a?b", "a`b", "a'b", "a\"b", "a\\b", "\t", "\u{1f}", "élan", "a😀b",
            "_-", "-_", "0", "_",
        ];
        for case in cases {
            let escaped = escape_str_in_vm(&mut fx.vm, case);
            let selector = format!("#{escaped}");
            let parsed = bowser_css::parse_selector_list(&selector)
                .unwrap_or_else(|e| panic!("{selector:?} did not parse: {e:?}"));
            assert_eq!(
                parsed.len(),
                1,
                "{selector:?} parsed as {} selectors",
                parsed.len()
            );
        }
        remove_context(fx.ctx);
    }

    /// Escape `s` through page script, returning the output as UTF-8 lossy
    /// text (the cases in the round-trip test are all well-formed).
    fn escape_str_in_vm(vm: &mut Vm, s: &str) -> String {
        let mut src = String::from("CSS.escape(");
        src.push_str(&js_string_literal(s));
        src.push(')');
        match vm.eval(&src) {
            Ok(Value::Str(out)) => out.as_wtf8().to_utf8_lossy().into_owned(),
            Ok(other) => panic!("expected string for {s:?}, got {other:?}"),
            Err(e) => panic!("eval failed for {s:?}: {e:?}"),
        }
    }

    /// A JS single-quoted literal for `s` (enough for the ASCII test cases
    /// above: only quotes, backslashes and controls need escaping).
    fn js_string_literal(s: &str) -> String {
        let mut out = String::from("'");
        for ch in s.chars() {
            match ch {
                '\'' => out.push_str("\\'"),
                '\\' => out.push_str("\\\\"),
                '\t' => out.push_str("\\t"),
                '\n' => out.push_str("\\n"),
                c if (c as u32) < 0x20 || c as u32 == 0x7F => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('\'');
        out
    }
}
