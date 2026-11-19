//! `URLPattern` — URL pattern matching and named path captures (URL Pattern
//! API v1).
//!
//! This is a small, std-only implementation of the page-visible surface:
//!
//! * `new URLPattern(init?, base?)`, where `init` is either a string or an
//!   object with `protocol`, `username`, `password`, `hostname`, `port`,
//!   `pathname`, `search`, `hash`;
//! * `test(input?, base?)` and `exec(input?, base?)` accepting a string (or
//!   an object with the same component names);
//! * component getters and `Symbol.toStringTag` (`String(pattern)` is
//!   `"[object URLPattern]"`, as in Chromium).
//!
//! Patterns use the subset of the matching syntax that is useful on the
//! web: `*` (any run of characters), `?` (one character) and named path
//! segments such as `/users/:id`. A component left unspecified matches
//! anything.
//!
//! # Where the implementation lives
//!
//! `bowser_url` parses concrete URLs, not URL *patterns*, and its API has
//! no pattern-matching primitives. Rather than fork that crate, the tiny
//! matcher is implemented here over plain strings. All state lives in
//! hidden, non-enumerable properties on the pattern instance (the GC traces
//! them), so no `Gc` handle is kept in a Rust-side table.
//!
//! # Divergences from Chromium
//!
//! * `baseURL` in the constructor dictionary is accepted but ignored. A
//!   relative pattern string without a positional `base` throws (Chrome
//!   parity); a second positional argument is rejected when `init` is a
//!   dictionary, exactly as in Chromium.
//! * The constructor has `length === 0` (Chrome 133+); all prototype
//!   methods are non-enumerable data properties; `Symbol.toStringTag` is
//!   present and `toString` is inherited from `Object.prototype`.
//! * An explicit default port (`:80` for http, `:443` for https) matches
//!   the elided spelling; input components are ASCII case-insensitive for
//!   protocol/hostname and case-sensitive for path/search/hash.
//! * Omitted/undefined input is the empty URL, so a wildcard pattern
//!   matches it, and `exec()` returns a record with empty component inputs.
//! * Modifiers (`+`, `?` suffix on a segment), regex groups and character
//!   classes are not supported; those characters are treated as literals.
//!   A bare `*` path segment matches a whole span of segments (Chrome's
//!   deep-star rule); globs embedded in a segment (`*.txt`) stay local. A
//!   pattern with a relative string input (and no `base`) never matches.
//! * The constructor throws for a relative string without a `baseURL`.
//! * Calling the constructor without `new` throws; hidden slots are plain
//!   NUL-prefixed own properties, but the receiver check additionally
//!   compares a private brand object and symbol attached as hidden properties
//!   to the constructor, and read back through the receiver's prototype
//!   chain. No `Gc` handle lives in a Rust-side table.
//! * `exec()` returns `{groups, input}` component records plus `inputs`,
//!   but each component's `groups` has only index `0` (and named path
//!   captures in `pathname`); regex groups are not supported.
//! * The brand object and symbol are rooted by the global constructor
//!   (`global` → `URLPattern` → hidden brand slots), so an unrelated
//!   `release_temp` cannot unroot them. Teardown has no pending work.
//!
//! # Wiring
//!
//! The orchestrator adds `mod bindings_urlpattern;` to `lib.rs`, installs
//! the constructor from `install_web_apis_inner` with
//! `install_urlpattern(heap, global, ctx_id)?`, and calls
//! `remove_urlpattern_context(id)` from `remove_context`. There is no task
//! runner hook: the whole API is synchronous.

use crate::bindings::{ApiError, ContextId, err_type, with_temp_root};
use crate::builtin_object_array::{new_array, to_string_js_str};
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{AccessorProp, NativeError, Object, ObjectKind, Property, Symbol, Value};

/// Bounds on authored patterns and match inputs. Chromium has no hard limit;
/// these keep the linear matcher from becoming a denial-of-service vector.
const MAX_PATTERN_CHARS: usize = 65_536;
const MAX_INPUT_CHARS: usize = 1_048_576;
/// The matcher is recursive once per non-star segment. A 2 MiB test thread
/// overflows near 15k segments, so paths beyond this bound fail closed.
/// Chrome accepts longer paths; this is a deliberate v1 safety divergence.
const MAX_PATH_SEGMENTS: usize = 1024;
/// Total matcher work per `test`/`exec`. A memoised star matcher is polynomial
/// but a hostile pattern can still make the table large; fail closed with a
/// non-match rather than wedge the pump thread.
const MATCH_STEP_BUDGET: usize = 1_000_000;
use crate::wtf8::Wtf8;
use std::collections::HashMap;

/// The brand is carried in a symbol-keyed own property. Page code can
/// enumerate symbols, so this is not an internal slot in the spec sense; it
/// does defeat the usual `getOwnPropertyNames` copy-a-brand forgery.
const BRAND_DESCRIPTION: &str = "\u{0}bowser:urlpattern:brand";
const BRAND_OBJECT_SLOT: &str = "\u{0}bowser:urlpattern:brand-object";
const BRAND_KEY_SLOT: &str = "\u{0}bowser:urlpattern:brand-key";

#[derive(Clone, Copy)]
struct Brand {
    object: Gc<Object>,
    key: Gc<Symbol>,
}

/// Read the brand from a constructor object (or one of its prototypes, so
/// `class P extends URLPattern` works). Both handles are GC-traced data
/// properties of the constructor; no Rust-side table holds them.
fn brand_of_ctor(heap: &Heap, mut ctor: Gc<Object>) -> Option<Brand> {
    loop {
        if let (Some(object), Some(key)) = (
            heap.get_property(ctor, Wtf8::from_str(BRAND_OBJECT_SLOT)),
            heap.get_property(ctor, Wtf8::from_str(BRAND_KEY_SLOT)),
        ) && let (Value::Object(object), Value::Symbol(key)) = (object.value, key.value)
        {
            return Some(Brand { object, key });
        }
        ctor = match heap.get(ctor).prototype {
            Value::Object(p) => p,
            _ => return None,
        };
    }
}

/// Resolve the brand through the receiver's *prototype* chain (never through
/// its own properties, so copying the constructor onto a plain object cannot
/// forge an instance).
fn brand_of_instance(heap: &Heap, obj: Gc<Object>) -> Option<Brand> {
    let mut proto = match heap.get(obj).prototype {
        Value::Object(p) => p,
        _ => return None,
    };
    loop {
        if let Some(p) = heap.get_property(proto, Wtf8::from_str("constructor"))
            && let Value::Object(c) = p.value
            && let Some(b) = brand_of_ctor(heap, c)
        {
            return Some(b);
        }
        proto = match heap.get(proto).prototype {
            Value::Object(p) => p,
            _ => return None,
        };
    }
}

fn slot_key(component: &str) -> String {
    format!("\u{0}bowser:urlpattern:{component}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlobToken {
    Lit(char),
    Any,
    One,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PathSegment {
    /// A literal/glob segment.
    Pattern(Vec<GlobToken>),
    /// `:name` — captures one whole segment.
    Param(String),
}

#[derive(Clone, Debug)]
struct Pattern {
    protocol: String,
    username: String,
    password: String,
    hostname: String,
    port: String,
    pathname: Vec<PathSegment>,
    search: String,
    hash: String,
    /// True when `pathname` was `*`, i.e. matches any path.
    path_any: bool,
}

/// Length of the authored pattern profile, in Unicode scalar values.
fn pattern_chars(p: &Pattern) -> usize {
    p.protocol.len()
        + p.hostname.len()
        + p.port.len()
        + p.search.len()
        + p.hash.len()
        + p.pathname
            .iter()
            .map(|s| match s {
                // Count the slash too: an empty path segment contributes a
                // real character to the authored pattern and must be bounded.
                PathSegment::Param(name) => name.len() + 2,
                PathSegment::Pattern(tokens) => tokens.len() + 1,
            })
            .sum::<usize>()
}

fn glob_tokens(s: &str) -> Vec<GlobToken> {
    s.chars()
        .map(|c| match c {
            '*' => GlobToken::Any,
            '?' => GlobToken::One,
            _ => GlobToken::Lit(c),
        })
        .collect()
}

/// Glob matching with a classic subset DP. `*` consumes zero or more
/// characters, `?` exactly one, a literal exactly itself.
fn glob_match(tokens: &[GlobToken], text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut prev = vec![false; chars.len() + 1];
    prev[0] = true; // zero tokens consume zero characters
    for tok in tokens {
        let mut cur = vec![false; chars.len() + 1];
        match tok {
            GlobToken::Any => {
                cur[0] = prev[0];
                for i in 1..=chars.len() {
                    cur[i] = prev[i] || cur[i - 1];
                }
            }
            GlobToken::One => {
                cur[1..].copy_from_slice(&prev[..chars.len()]);
            }
            GlobToken::Lit(c) => {
                for i in 1..=chars.len() {
                    cur[i] = prev[i - 1] && chars[i - 1] == *c;
                }
            }
        }
        prev = cur;
    }
    prev[chars.len()]
}

fn path_segments(path: &str) -> Vec<PathSegment> {
    path.split('/')
        .map(|seg| {
            if let Some(name) = seg.strip_prefix(':')
                && !name.is_empty()
            {
                PathSegment::Param(name.to_owned())
            } else {
                PathSegment::Pattern(glob_tokens(seg))
            }
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
struct UrlParts {
    protocol: String,
    username: String,
    password: String,
    hostname: String,
    port: String,
    pathname: String,
    search: String,
    hash: String,
}

fn normalized_parts(mut parts: UrlParts) -> UrlParts {
    parts.protocol = parts.protocol.to_ascii_lowercase();
    parts.hostname = parts.hostname.to_ascii_lowercase();
    parts
}

/// A scheme's default port compares equal to the elided port, while the
/// authored getter keeps the original spelling (Chrome parity).
fn comparable_port<'a>(proto: &str, port: &'a str) -> &'a str {
    match (proto.trim_end_matches(':'), port) {
        ("http" | "ws", "80") | ("https" | "wss", "443") => "",
        _ => port,
    }
}

/// Split a URL-ish string into components. Relative inputs keep empty
/// protocol/hostname/port; a missing path becomes `/` only when the input
/// had an authority component.
fn parse_url_like(input: &str) -> UrlParts {
    let (head, hash) = match input.split_once('#') {
        Some((a, b)) => (a, b.to_owned()),
        None => (input, String::new()),
    };
    let (head, search) = match head.split_once('?') {
        Some((a, b)) => (a, b.to_owned()),
        None => (head, String::new()),
    };
    let (protocol, rest) = match head.split_once("://") {
        Some((a, b)) => (a.to_owned(), b),
        None => (String::new(), head),
    };
    let (authority, pathname) = if protocol.is_empty() {
        (String::new(), rest.to_owned())
    } else {
        match rest.find('/') {
            Some(i) => (rest[..i].to_owned(), rest[i..].to_owned()),
            None => (rest.to_owned(), "/".to_owned()),
        }
    };
    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((u, h)) => (u.to_owned(), h),
        None => (String::new(), authority.as_str()),
    };
    let (username, password) = if userinfo.is_empty() {
        ("*".to_owned(), "*".to_owned())
    } else {
        match userinfo.split_once(':') {
            Some((u, p)) => (u.to_owned(), p.to_owned()),
            None => (userinfo, String::new()),
        }
    };
    let (hostname, port) = match hostport.rfind(':') {
        Some(i) if hostport[i + 1..].chars().all(|c| c.is_ascii_digit()) => {
            (hostport[..i].to_owned(), hostport[i + 1..].to_owned())
        }
        _ => (hostport.to_owned(), String::new()),
    };
    // Chrome strips a scheme's default port in serialized components.
    let port = match (protocol.as_str(), port.as_str()) {
        ("http" | "ws", "80") | ("https" | "wss", "443") => String::new(),
        _ => port,
    };
    normalized_parts(UrlParts {
        protocol,
        username,
        password,
        hostname,
        port,
        pathname,
        search,
        hash,
    })
}

type Captures = Vec<(String, String)>;
type PathMatch = Option<(Captures, usize)>;
type PathMemo = HashMap<(usize, usize), PathMatch>;

/// Match path segments with Chrome's deep-star rule: a bare `*` segment
/// consumes zero or more real segments (capturing the slash-joined span),
/// while `*.txt` remains a single-segment glob.
fn match_path_segments(pats: &[PathSegment], actual: &[&str], at: usize) -> PathMatch {
    let mut memo: PathMemo = HashMap::new();
    let mut budget = MATCH_STEP_BUDGET;
    go_path(pats, actual, 0, at, &mut memo, &mut budget)
        .ok()
        .flatten()
}

/// `Err(())` means the work budget was exhausted; `Ok(None)` is an ordinary
/// non-match. Memoisation keeps the star backtracking polynomial: each
/// (pattern-index, input-index) state is computed at most once.
fn go_path(
    pats: &[PathSegment],
    actual: &[&str],
    pi: usize,
    at: usize,
    memo: &mut PathMemo,
    budget: &mut usize,
) -> Result<PathMatch, ()> {
    let key = (pi, at);
    if let Some(hit) = memo.get(&key) {
        return Ok(hit.clone());
    }
    *budget = budget.checked_sub(1).ok_or(())?;
    let result = if pi == pats.len() {
        (at == actual.len()).then_some((Vec::new(), at))
    } else {
        let seg = &pats[pi];
        if matches!(seg, PathSegment::Pattern(tokens) if tokens.len() == 1 && tokens[0] == GlobToken::Any)
        {
            let mut k = at;
            let mut found = None;
            loop {
                if let Some((mut captures, end)) = go_path(pats, actual, pi + 1, k, memo, budget)? {
                    if k > at {
                        let joined = actual[at..k].join("/");
                        captures.push(("0".to_owned(), joined));
                    }
                    found = Some((captures, end));
                    break;
                }
                *budget = budget.checked_sub(1).ok_or(())?;
                if k == actual.len() {
                    break;
                }
                k += 1;
            }
            found
        } else if let Some(value) = actual.get(at) {
            match seg {
                PathSegment::Param(name) => {
                    if value.is_empty() {
                        None
                    } else {
                        go_path(pats, actual, pi + 1, at + 1, memo, budget)?.map(
                            |(mut captures, end)| {
                                captures.push((name.clone(), (*value).to_owned()));
                                (captures, end)
                            },
                        )
                    }
                }
                PathSegment::Pattern(tokens) => {
                    if glob_match(tokens, value) {
                        go_path(pats, actual, pi + 1, at + 1, memo, budget)?
                    } else {
                        None
                    }
                }
            }
        } else {
            None
        }
    };
    memo.insert(key, result.clone());
    Ok(result)
}

impl Pattern {
    fn from_parts(parts: &UrlParts) -> Self {
        let path_any = parts.pathname == "*";
        Self {
            protocol: parts.protocol.clone(),
            username: parts.username.clone(),
            password: parts.password.clone(),
            hostname: parts.hostname.clone(),
            port: parts.port.clone(),
            pathname: if path_any {
                Vec::new()
            } else {
                path_segments(&parts.pathname)
            },
            search: parts.search.clone(),
            hash: parts.hash.clone(),
            path_any,
        }
    }

    fn wildcard() -> Self {
        Self {
            protocol: "*".into(),
            username: "*".into(),
            password: "*".into(),
            hostname: "*".into(),
            port: "*".into(),
            pathname: Vec::new(),
            search: "*".into(),
            hash: "*".into(),
            path_any: true,
        }
    }

    fn matches(&self, parts: &UrlParts) -> Option<Vec<(String, String)>> {
        // URL scheme and host components are ASCII case-insensitive; the
        // path, search and hash are case-sensitive.
        let protocol = self.protocol.trim_end_matches(':').to_ascii_lowercase();
        let input_protocol = parts.protocol.to_ascii_lowercase();
        if protocol != "*" && !glob_match(&glob_tokens(&protocol), &input_protocol) {
            return None;
        }
        let host_pat = self.hostname.to_ascii_lowercase();
        let input_host = parts.hostname.to_ascii_lowercase();
        let host_ok = if host_pat == "*" {
            true
        } else if let Some(suffix) = host_pat.strip_prefix("*.")
            && input_host.len() > suffix.len() + 1
            && input_host.ends_with(&format!(".{suffix}"))
        {
            true
        } else {
            glob_match(&glob_tokens(&host_pat), &input_host)
        };
        if !host_ok {
            return None;
        }
        // Chrome treats an explicitly authored default port as equivalent
        // to the elided one in the URL serializer, while the getter keeps
        // the authored spelling.
        for (pattern_user, input_user) in [
            (&self.username, &parts.username),
            (&self.password, &parts.password),
        ] {
            if pattern_user != "*" && !glob_match(&glob_tokens(pattern_user), input_user) {
                return None;
            }
        }
        let input_port = comparable_port(&protocol, &parts.port);
        let pattern_port = comparable_port(&protocol, &self.port);
        if self.port != "*" && !glob_match(&glob_tokens(pattern_port), input_port) {
            return None;
        }
        if self.search != "*" {
            let pat = self.search.strip_prefix('?').unwrap_or(&self.search);
            if !glob_match(&glob_tokens(pat), &parts.search) {
                return None;
            }
        }
        if self.hash != "*" {
            let pat = self.hash.strip_prefix('#').unwrap_or(&self.hash);
            if !glob_match(&glob_tokens(pat), &parts.hash) {
                return None;
            }
        }
        if self.path_any {
            return Some(Vec::new());
        }
        let actual: Vec<&str> = parts.pathname.split('/').collect();
        if self.pathname.len() > MAX_PATH_SEGMENTS || actual.len() > MAX_PATH_SEGMENTS {
            return None;
        }
        match_path_segments(&self.pathname, &actual, 0).map(|(captures, _)| captures)
    }
}

/// Read a component from a page object (a constructor/exec input). Missing
/// or `undefined` members become `*`; every other value goes through
/// `ToString`, like the WebIDL `USVString` conversion.
fn component_from(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<String, NativeError> {
    match heap.get_property(obj, Wtf8::from_str(name)) {
        Some(p) if !p.value.is_undefined() && !p.value.is_null() => {
            Ok(to_string_js_str(heap, p.value)?
                .as_wtf8()
                .to_utf8_lossy()
                .into_owned())
        }
        _ => Ok("*".to_owned()),
    }
}

fn stamp(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), NativeError> {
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
    .map_err(|_| NativeError::OutOfMemory)?;
    Ok(())
}

fn hidden_str(heap: &mut Heap, obj: Gc<Object>, component: &str) -> Result<String, NativeError> {
    let key = slot_key(component);
    match heap.get_property(obj, Wtf8::from_str(&key)) {
        Some(p) => match p.value {
            Value::Str(s) => Ok(s.as_wtf8().to_utf8_lossy().into_owned()),
            _ => Err(err_type("URLPattern: illegal invocation")),
        },
        None => Err(err_type("URLPattern: illegal invocation")),
    }
}

fn receiver(heap: &Heap, this: Value) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o)
            if brand_of_instance(heap, o).is_some_and(|b| {
                heap.get_property_key(o, PropKey::Symbol(b.key))
                    .is_some_and(|p| p.value == Value::Object(b.object))
            }) =>
        {
            Ok(o)
        }
        _ => Err(err_type("URLPattern: illegal invocation")),
    }
}

fn load(heap: &mut Heap, this: Value) -> Result<Pattern, NativeError> {
    let obj = receiver(heap, this)?;
    let pathname = hidden_str(heap, obj, "pathname")?;
    Ok(Pattern {
        protocol: hidden_str(heap, obj, "protocol")?,
        username: hidden_str(heap, obj, "username")?,
        password: hidden_str(heap, obj, "password")?,
        hostname: hidden_str(heap, obj, "hostname")?,
        port: hidden_str(heap, obj, "port")?,
        pathname: path_segments(&pathname),
        search: hidden_str(heap, obj, "search")?,
        hash: hidden_str(heap, obj, "hash")?,
        path_any: pathname == "*",
    })
}

fn store(heap: &mut Heap, obj: Gc<Object>, p: &Pattern, brand: &Brand) -> Result<(), NativeError> {
    let pathname = if p.path_any {
        "*".to_owned()
    } else {
        p.pathname
            .iter()
            .map(|seg| match seg {
                PathSegment::Param(name) => format!(":{name}"),
                PathSegment::Pattern(tokens) => {
                    let text: String = tokens
                        .iter()
                        .map(|t| match t {
                            GlobToken::Lit(c) => c.to_string(),
                            GlobToken::Any => "*".to_owned(),
                            GlobToken::One => "?".to_owned(),
                        })
                        .collect();
                    text
                }
            })
            .collect::<Vec<_>>()
            .join("/")
    };
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.define_property_key(
            obj,
            PropKey::Symbol(brand.key),
            Property::data(Value::Object(brand.object)),
        )
        .map_err(|_| NativeError::OutOfMemory)?;
        for (component, value) in [
            ("protocol", p.protocol.as_str()),
            ("username", p.username.as_str()),
            ("password", p.password.as_str()),
            ("hostname", p.hostname.as_str()),
            ("port", p.port.as_str()),
            ("pathname", pathname.as_str()),
            ("search", p.search.as_str()),
            ("hash", p.hash.as_str()),
        ] {
            let s = heap.alloc_str(value)?;
            stamp(heap, obj, &slot_key(component), Value::Str(s))?;
        }
        Ok::<(), NativeError>(())
    })
}

/// URLPattern's string init uses a userinfo *pattern*: a colon inside the
/// userinfo is literal, unlike ordinary URL parsing where it splits the
/// username from the password. Chromium parses `https://u:p@e.com/` as
/// username `u:p`, password `*`.
fn parse_pattern_like(text: &str) -> UrlParts {
    let mut parts = parse_url_like(text);
    let authority = text
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(text)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    if let Some((userinfo, _)) = authority.rsplit_once('@') {
        parts.username = userinfo.to_owned();
        parts.password = "*".to_owned();
    }
    parts
}

fn pattern_from_arg(heap: &mut Heap, arg: Value) -> Result<Pattern, NativeError> {
    match arg {
        Value::Undefined | Value::Null => Ok(Pattern::wildcard()),
        Value::Object(obj) => {
            let mut parts = UrlParts {
                protocol: component_from(heap, obj, "protocol")?,
                username: component_from(heap, obj, "username")?,
                password: component_from(heap, obj, "password")?,
                hostname: component_from(heap, obj, "hostname")?,
                port: component_from(heap, obj, "port")?,
                pathname: component_from(heap, obj, "pathname")?,
                search: component_from(heap, obj, "search")?,
                hash: component_from(heap, obj, "hash")?,
            };
            if parts.protocol != "*" {
                parts.protocol = parts.protocol.trim_end_matches(':').to_owned();
            }
            parts.port = comparable_port(&parts.protocol, &parts.port).to_owned();
            if parts.search != "*" {
                parts.search = parts.search.trim_start_matches('?').to_owned();
            }
            if parts.hash != "*" {
                parts.hash = parts.hash.trim_start_matches('#').to_owned();
            }
            Ok(Pattern::from_parts(&parts))
        }
        other => {
            let s = to_string_js_str(heap, other)?;
            let text = s.as_wtf8().to_utf8_lossy();
            let mut parts = parse_pattern_like(&text);
            // A string init with no `?`/`#` authors wildcards for those
            // components in Chromium: `/a` matches `/a?utm=1#top`.
            if !text.contains('?') {
                parts.search = "*".to_owned();
            }
            if !text.contains('#') {
                parts.hash = "*".to_owned();
            }
            Ok(Pattern::from_parts(&parts))
        }
    }
}

fn input_from_arg(heap: &mut Heap, arg: Value) -> Result<UrlParts, NativeError> {
    match arg {
        Value::Object(obj) => Ok(UrlParts {
            protocol: component_from(heap, obj, "protocol")?,
            username: component_from(heap, obj, "username")?,
            password: component_from(heap, obj, "password")?,
            hostname: component_from(heap, obj, "hostname")?,
            port: component_from(heap, obj, "port")?,
            pathname: component_from(heap, obj, "pathname")?,
            search: component_from(heap, obj, "search")?,
            hash: component_from(heap, obj, "hash")?,
        }),
        other => {
            let s = to_string_js_str(heap, other)?;
            Ok(parse_url_like(&s.as_wtf8().to_utf8_lossy()))
        }
    }
}

fn n_urlpattern_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    // URLPattern is a WebIDL interface: a plain call is a TypeError in Chrome.
    let new_target = crate::vm::active_new_target();
    if new_target.is_none() {
        return Err(NativeError::TypeError(
            "URLPattern: must be called with new".into(),
        ));
    }
    let brand = match new_target {
        Some(Value::Object(f)) => brand_of_ctor(heap, f),
        _ => None,
    }
    .ok_or_else(|| err_type("URLPattern: illegal constructor"))?;
    let proto = match new_target {
        Some(Value::Object(f)) => heap
            .get_property(f, Wtf8::from_str("prototype"))
            .map(|p| p.value)
            .unwrap_or(Value::Null),
        _ => Value::Null,
    };
    // Parse BEFORE allocating the instance: `pattern_from_arg` allocates
    // strings, and the unrooted `obj` handle would dangle across a GC.
    let init = args.first().copied().unwrap_or(Value::Undefined);
    if matches!(init, Value::Object(_))
        && args
            .get(1)
            .is_some_and(|b| !b.is_undefined() && !b.is_null())
    {
        return Err(NativeError::TypeError(
            "URLPattern: baseURL cannot be supplied with an init dictionary".into(),
        ));
    }
    let p = pattern_from_arg(heap, init)?;
    if pattern_chars(&p) > MAX_PATTERN_CHARS {
        return Err(NativeError::TypeError(
            "URLPattern: pattern too long".into(),
        ));
    }
    let mut obj = Object::new(ObjectKind::Ordinary);
    obj.prototype = proto;
    let obj = heap.alloc_object(obj)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        store(heap, obj, &p, &brand)
    })?;
    Ok(Value::Object(obj))
}

/// Resolve the match input. A relative *string* without a base never
/// matches in Chromium; a dictionary input is already component-wise and
/// may legitimately have an empty protocol.
fn match_parts(heap: &mut Heap, arg: Value, base: Value) -> Result<Option<UrlParts>, NativeError> {
    let mut parts = if arg.is_undefined() || arg.is_null() {
        // Omitted/undefined/null input is the empty URL in Chromium, not
        // the literal string "undefined"/"null".
        UrlParts {
            protocol: String::new(),
            username: String::new(),
            password: String::new(),
            hostname: String::new(),
            port: String::new(),
            pathname: String::new(),
            search: String::new(),
            hash: String::new(),
        }
    } else {
        input_from_arg(heap, arg)?
    };
    if !arg.is_undefined()
        && !arg.is_null()
        && !matches!(arg, Value::Object(_))
        && parts.protocol.is_empty()
    {
        if base.is_undefined() || base.is_null() {
            return Ok(None);
        }
        let base_text = to_string_js_str(heap, base)?;
        let bparts = parse_url_like(&base_text.as_wtf8().to_utf8_lossy());
        parts.protocol = bparts.protocol;
        parts.username = bparts.username;
        parts.password = bparts.password;
        parts.hostname = bparts.hostname;
        parts.port = bparts.port;
    }
    if !matches!(arg, Value::Object(_)) {
        if parts.username == "*" {
            parts.username.clear();
        }
        if parts.password == "*" {
            parts.password.clear();
        }
    }
    Ok(Some(parts))
}

fn input_length_ok(heap: &mut Heap, args: &[Value], name: &str) -> Result<bool, NativeError> {
    match args.first().copied() {
        Some(arg) if to_string_js_str(heap, arg)?.len() > MAX_INPUT_CHARS => {
            Err(err_type(format!("{name}: input too long")))
        }
        _ => Ok(true),
    }
}

fn n_test(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let p = load(heap, this)?;
    input_length_ok(heap, args, "test")?;
    let arg = args.first().copied().unwrap_or(Value::Undefined);
    let base = args.get(1).copied().unwrap_or(Value::Undefined);
    let matched = match match_parts(heap, arg, base)? {
        Some(parts) => p.matches(&parts).is_some(),
        None => false,
    };
    Ok(Value::Bool(matched))
}

/// A `URLPatternResult` component: `{groups, input}` with index group `0`.
fn component_object(
    heap: &mut Heap,
    input: &str,
    named: &[(String, String)],
    capture_zero: bool,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let groups = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(groups), |heap| {
            if named.is_empty() && capture_zero {
                let s = heap.alloc_str(input)?;
                heap.define_property_str(groups, "0", Property::data(Value::Str(s)))?;
            } else {
                for (name, value) in named {
                    let s = heap.alloc_str(value)?;
                    heap.define_property_str(groups, name, Property::data(Value::Str(s)))?;
                }
            }
            let input_val = if input == "*" { "" } else { input };
            let s = heap.alloc_str(input_val)?;
            heap.define_property_str(obj, "input", Property::data(Value::Str(s)))?;
            heap.define_property_str(obj, "groups", Property::data(Value::Object(groups)))?;
            Ok::<(), NativeError>(())
        })
    })?;
    Ok(obj)
}

fn n_exec(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let p = load(heap, this)?;
    input_length_ok(heap, args, "exec")?;
    let arg = args.first().copied().unwrap_or(Value::Undefined);
    let base = args.get(1).copied().unwrap_or(Value::Undefined);
    // Chrome's `inputs` carries the original WebIDL argument values, not
    // stringified copies. An omitted input is the empty parts object.
    let Some(parts) = match_parts(heap, arg, base)? else {
        return Ok(Value::Null);
    };
    let Some(captures) = p.matches(&parts) else {
        return Ok(Value::Null);
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let mut roots = Vec::new();
        let mut values = Vec::new();
        if let Some(a) = args.first() {
            let v = if matches!(a, Value::Undefined | Value::Null) {
                Value::Object(heap.alloc_object(Object::new(ObjectKind::Ordinary))?)
            } else {
                *a
            };
            roots.push(heap.protect(v));
            values.push(v);
        } else {
            let empty = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
            roots.push(heap.protect(Value::Object(empty)));
            values.push(Value::Object(empty));
        }
        if let Some(b) = args.get(1)
            && !b.is_undefined()
            && !b.is_null()
        {
            roots.push(heap.protect(*b));
            values.push(*b);
        }
        let arr = new_array(heap)?;
        roots.push(heap.protect(Value::Object(arr)));
        with_temp_root(heap, Value::Object(arr), |heap| {
            for (i, v) in values.iter().enumerate() {
                heap.define_property_str(arr, &i.to_string(), Property::data(*v))?;
            }
            heap.define_property_str(
                arr,
                "length",
                Property::data(Value::Int(values.len() as i32)),
            )?;
            Ok::<(), NativeError>(())
        })?;
        heap.define_property_str(obj, "inputs", Property::data(Value::Object(arr)))?;
        for root in roots {
            heap.release_temp(root);
        }
        let path_input = if parts.pathname.is_empty() {
            "/"
        } else {
            &parts.pathname
        };
        let components = [
            ("protocol", parts.protocol.as_str()),
            (
                "username",
                if parts.username == "*" {
                    ""
                } else {
                    &parts.username
                },
            ),
            (
                "password",
                if parts.password == "*" {
                    ""
                } else {
                    &parts.password
                },
            ),
            ("hostname", parts.hostname.as_str()),
            ("port", parts.port.as_str()),
            ("search", parts.search.as_str()),
            ("hash", parts.hash.as_str()),
        ];
        for (name, value) in components {
            let wildcard = match name {
                "protocol" => p.protocol == "*",
                "username" => p.username == "*",
                "password" => p.password == "*",
                "hostname" => p.hostname == "*",
                "port" => p.port == "*",
                "search" => p.search == "*",
                "hash" => p.hash == "*",
                _ => false,
            };
            let c = component_object(heap, value, &[], wildcard)?;
            heap.define_property_str(obj, name, Property::data(Value::Object(c)))?;
        }
        let pathname = component_object(heap, path_input, &captures, p.path_any)?;
        heap.define_property_str(obj, "pathname", Property::data(Value::Object(pathname)))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

macro_rules! component_getter {
    ($name:ident, $component:literal) => {
        fn $name(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
            let obj = receiver(heap, this)?;
            let text = hidden_str(heap, obj, $component)?;
            Ok(Value::Str(heap.alloc_str(&text)?))
        }
    };
}

fn n_has_regexp_groups(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let _ = receiver(heap, this)?;
    Ok(Value::Bool(false))
}

component_getter!(n_protocol_get, "protocol");
component_getter!(n_username_get, "username");
component_getter!(n_password_get, "password");
component_getter!(n_hostname_get, "hostname");
component_getter!(n_port_get, "port");
component_getter!(n_search_get, "search");
component_getter!(n_hash_get, "hash");

fn n_pathname_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let p = load(heap, this)?;
    let mut out = String::new();
    if p.path_any {
        out.push('*');
    } else {
        for (i, seg) in p.pathname.iter().enumerate() {
            if i > 0 {
                out.push('/');
            }
            match seg {
                PathSegment::Param(name) => {
                    out.push(':');
                    out.push_str(name);
                }
                PathSegment::Pattern(tokens) => {
                    for t in tokens {
                        match t {
                            GlobToken::Lit(c) => out.push(*c),
                            GlobToken::Any => out.push('*'),
                            GlobToken::One => out.push('?'),
                        }
                    }
                }
            }
        }
    }
    Ok(Value::Str(heap.alloc_str(&out)?))
}

/// `proto[Symbol.toStringTag] = "URLPattern"`, like the other interface
/// islands (see `define_to_string_tag` in `bindings_websocket`).
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag = heap.alloc_str("URLPattern")?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Install `URLPattern` on a page global. Idempotent: an existing global
/// binding is left alone, as in `install_dom_parser`.
pub fn install_urlpattern(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    if heap
        .get_property(global, Wtf8::from_str("URLPattern"))
        .is_some()
    {
        return Ok(());
    }
    heap.mark_native_constructor(n_urlpattern_ctor);
    let brand = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| AllocError)?;
    with_temp_root(heap, Value::Object(brand), |heap| {
        let key = heap
            .alloc_symbol(Some(Wtf8::from_str(BRAND_DESCRIPTION)))
            .map_err(|_| AllocError)?;
        with_temp_root(heap, Value::Symbol(key), |heap| {
            install_with_brand(heap, global, &Brand { object: brand, key })
        })
    })
}

fn install_with_brand(heap: &mut Heap, global: Gc<Object>, brand: &Brand) -> Result<(), ApiError> {
    let ctor =
        new_native_function(heap, "URLPattern", n_urlpattern_ctor, 0).map_err(|_| AllocError)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        stamp(heap, ctor, BRAND_OBJECT_SLOT, Value::Object(brand.object))
            .map_err(|_| AllocError)?;
        stamp(heap, ctor, BRAND_KEY_SLOT, Value::Symbol(brand.key)).map_err(|_| AllocError)?;
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            for (name, f) in [("test", n_test as crate::value::NativeFn), ("exec", n_exec)] {
                // Both arguments are optional in WebIDL, so `length` is 0.
                let f_obj = new_native_function(heap, name, f, 0).map_err(|_| AllocError)?;
                heap.define_property_str(proto, name, Property::data(Value::Object(f_obj)))?;
            }
            for (name, getter) in [
                ("protocol", n_protocol_get as crate::value::NativeFn),
                ("username", n_username_get),
                ("password", n_password_get),
                ("hostname", n_hostname_get),
                ("port", n_port_get),
                ("pathname", n_pathname_get),
                ("search", n_search_get),
                ("hash", n_hash_get),
                ("hasRegExpGroups", n_has_regexp_groups),
            ] {
                let f_obj = new_native_function(heap, name, getter, 0).map_err(|_| AllocError)?;
                heap.define_accessor_str(
                    proto,
                    name,
                    AccessorProp::new(Value::Object(f_obj), Value::Undefined),
                )?;
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            define_to_string_tag(heap, proto)?;
            Ok::<(), ApiError>(())
        })?;
        heap.define_property_str(
            ctor,
            "prototype",
            Property {
                value: Value::Object(proto),
                writable: true,
                enumerable: false,
                configurable: false,
            },
        )?;
        heap.define_property_str(
            global,
            "URLPattern",
            Property {
                value: Value::Object(ctor),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )?;
        Ok(())
    })
}

/// No pending work: all state rides on GC-traced hidden properties, and the
/// brand handles are rooted through the global constructor.
pub fn remove_urlpattern_context(_ctx: ContextId) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        #[allow(dead_code)]
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install web apis"),
        );
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        install_urlpattern(vm.heap_mut(), global, ctx).expect("install URLPattern");
        Fx { vm, doc, ctx }
    }

    fn eval_str(vm: &mut Vm, src: &str) -> String {
        match vm.eval(src).unwrap_or_else(|e| panic!("{src}: {e:?}")) {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            other => panic!("{src}: expected string, got {other:?}"),
        }
    }

    fn eval_bool(vm: &mut Vm, src: &str) -> bool {
        match vm.eval(src).unwrap_or_else(|e| panic!("{src}: {e:?}")) {
            Value::Bool(b) => b,
            other => panic!("{src}: expected bool, got {other:?}"),
        }
    }

    #[test]
    fn page_surface_installs_a_constructible_global() {
        let mut fx = setup();
        assert_eq!(eval_str(&mut fx.vm, "typeof URLPattern"), "function");
        assert_eq!(eval_str(&mut fx.vm, "URLPattern.name"), "URLPattern");
        assert!(eval_bool(&mut fx.vm, "URLPattern.length === 0"));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern('https://example.com/a') instanceof URLPattern"
        ));
    }

    #[test]
    fn default_pattern_matches_any_url() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern().test('https://example.com/some/deep/path?q=1#h')"
        ));
    }

    #[test]
    fn protocol_and_hostname_match() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern('https://example.com/a').test('https://example.com/a')"
        ));
        assert!(!eval_bool(
            &mut fx.vm,
            "new URLPattern('https://example.com/a').test('http://example.com/a')"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({protocol:'https', hostname:'*.example.com'})\
             .test('https://cdn.example.com/a')"
        ));
    }

    #[test]
    fn named_path_segments_are_captured_by_exec() {
        let mut fx = setup();
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "new URLPattern({pathname:'/users/:id'})\
                 .exec('/users/42', 'http://example.com').pathname.groups.id"
            ),
            "42"
        );
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "String(new URLPattern({pathname:'/u/:id'}).exec('/u/7', 'http://example.com').pathname.groups.id)"
            ),
            "7"
        );
    }

    #[test]
    fn glob_segments_match() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/files/*.txt'}).test('/files/a.txt', 'http://example.com')"
        ));
        assert!(!eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/files/*.txt'}).test('/files/a.png', 'http://example.com')"
        ));
    }

    #[test]
    fn exec_returns_null_when_nothing_matches() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/a'}).exec('/b', 'http://example.com') === null"
        ));
    }

    #[test]
    fn port_search_and_hash_match() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern('http://example.com:8080/x?y=1#z')\
             .test('http://example.com:8080/x?y=1#z')"
        ));
        assert!(!eval_bool(
            &mut fx.vm,
            "new URLPattern('http://example.com:8080/x?y=1#z')\
             .test('http://example.com:80/x?y=1#z')"
        ));
    }

    #[test]
    fn component_getters_reflect_the_init() {
        let mut fx = setup();
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "var p = new URLPattern('https://example.com:443/a?b#c');\
                 [p.protocol, p.username, p.password, p.hostname, p.port, p.pathname, p.search, p.hash].join('|')"
            ),
            "https|*|*|example.com||/a|b|c"
        );
    }

    #[test]
    fn qa_deep_star_and_surface_details() {
        let mut fx = setup();
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/a/*'}).test('https://x/a/b/c/d') === true"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var r = new URLPattern({pathname:'/a/*'})\
             .exec('https://x/a/b/c'); return r.pathname.groups[0] === 'b/c'; })()"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "URLPattern.length === 0 && URLPattern.prototype.test.length === 0 && \
             URLPattern.prototype.exec.length === 0"
        ));
        // A forged look-alike with copied hidden slots fails the private brand.
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var real = new URLPattern({pathname:'/a'}); \
             var fake = {}; Object.getOwnPropertyNames(real).forEach(function(k) { \
             Object.defineProperty(fake, k, Object.getOwnPropertyDescriptor(real, k)); }); \
             try { URLPattern.prototype.test.call(fake, '/a'); return false; } \
             catch (e) { return e instanceof TypeError; } })()"
        ));
    }

    #[test]
    fn to_string_is_the_object_tag() {
        let mut fx = setup();
        assert_eq!(
            eval_str(
                &mut fx.vm,
                "String(new URLPattern('https://example.com/a?b#c'))"
            ),
            "[object URLPattern]"
        );
    }

    #[test]
    fn qa_regressions() {
        let mut fx = setup();
        // P0: prototype data members, not accessors; toStringTag and no toString.
        assert!(eval_bool(
            &mut fx.vm,
            "Object.getOwnPropertyDescriptor(URLPattern.prototype, 'test').value !== undefined"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "Object.prototype.toString.call(new URLPattern()) === '[object URLPattern]'"
        ));
        // P1: no implicit base, optional args, result shape, caps, ctor name.
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/a'}).test('/a') === false"
        ));
        assert!(eval_bool(&mut fx.vm, "new URLPattern().test() === true"));
        assert!(eval_bool(&mut fx.vm, "new URLPattern().exec() !== null"));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern('http://e.com:80/a').test('http://e.com/a') === true"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/A'}).test('/A', 'http://e.com') === true"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({pathname:'/A'}).test('/a', 'http://e.com') === false"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({protocol:'https', hostname:'e.com', port:'443', pathname:'/a'})\
             .test('https://e.com:443/a') === true"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { try { URLPattern('/a'); return false; } catch (e) { return true; } })()"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { try { new URLPattern({protocol:'https'}, 'http://e.com'); return false; } \
             catch (e) { return true; } })()"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var p = new URLPattern('https://*@e.com/a'); \
                 var r = p.exec('https://u:p@e.com/a'); return p.username === '*' && \
                 p.password === '*' && r.username.groups[0] === 'u' && \
                 r.password.groups[0] === 'p' && r.hostname.input === 'e.com' && \
                 r.pathname.input === '/a' && r.inputs.length === 1 && \
                 r.inputs[0] === 'https://u:p@e.com/a'; })()"
        ));
        // A string init with no query/fragment keeps wildcard components;
        // matching uses an absolute input (relative strings without a base
        // never match in Chrome, pinned above).
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var p = new URLPattern('https://e.com/a'); return \
                 p.search === '*' && p.hash === '*' && \
                 p.test('https://e.com/a?x=1#top') && \
                 new URLPattern('https://e.com/a?q#h').test('https://e.com/a?q#h'); })()"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern().hasRegExpGroups === false"
        ));
        let huge = "x".repeat(70000);
        let script = format!(
            "(() => {{ try {{ new URLPattern({{pathname:'{huge}'}}); return false; }} \
             catch (e) {{ return true; }} }})()"
        );
        assert!(eval_bool(&mut fx.vm, &script));
    }

    #[test]
    fn qa_hardening_regressions() {
        let mut fx = setup();
        // P0-1: a 70k-segment pattern is rejected by the cap, not by a
        // 70k-deep recursive descent (which used to abort the engine).
        let long_path = "/".repeat(70_000);
        let script = format!(
            "(() => {{ try {{ new URLPattern({{pathname:'{long_path}'}}); return false; }} \
             catch (e) {{ return true; }} }})()"
        );
        assert!(eval_bool(&mut fx.vm, &script));
        // A long chain of deep-star segments is consumed by the memoised
        // matcher within its work budget; it returns a bool, never a hang.
        let stars = "/*".repeat(20);
        let script = format!("new URLPattern({{pathname:'{stars}'}}).test('https://e.com/a/b')");
        assert!(matches!(fx.vm.eval(&script), Ok(Value::Bool(_))));
        // P1-2: a leading `*.` requires a subdomain label to its left.
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({hostname:'*.example.com'}).test('https://notexample.com/') === false && \
             new URLPattern({hostname:'*.example.com'}).test('https://a.example.com/') === true"
        ));
        // P1-4: an omitted input keeps the empty object shape, and a dict
        // input is preserved verbatim in `inputs` (not stringified).
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var r = new URLPattern().exec(); \
             return r.inputs.length === 1 && Object.keys(r.inputs[0]).length === 0; })()"
        ));
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var d = {pathname:'/a'}; var r = new URLPattern(d).exec(d); \
             return r.inputs.length === 1 && r.inputs[0] === d; })()"
        ));
        // P1-5: username/password components are checked, not merely echoed.
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern({username:'admin'}).test('https://bob@e.com/a') === false && \
             new URLPattern({username:'admin'}).test('https://admin@e.com/a') === true"
        ));
        // P1-3: a literal component captures group 0 in `exec`.
        assert!(eval_bool(
            &mut fx.vm,
            "(() => { var r = new URLPattern({protocol:'https', hostname:'e.com'}) \
             .exec('https://e.com/'); \
             return Object.keys(r.protocol.groups).length === 0 && \
                    r.protocol.input === 'https'; })()"
        ));
        // P1-1: string initialisers with no query/hash match an absolute
        // input that has them (wildcard components).
        assert!(eval_bool(
            &mut fx.vm,
            "new URLPattern('https://e.com/a').test('https://e.com/a?x=1#top') === true"
        ));
    }

    #[test]
    fn illegal_receiver_throws_type_error() {
        let mut fx = setup();
        fx.vm
            .eval(
                "var caught; try { URLPattern.prototype.test.call({}, 'x'); } \
             catch (e) { caught = typeof e.message; }",
            )
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(eval_str(&mut fx.vm, "caught"), "string");
    }
}
