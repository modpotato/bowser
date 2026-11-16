//! Pure RFC 9111 cache freshness and revalidation helpers.
//!
//! The caller owns the clock and the cache: this module only interprets
//! response header fields. Times are seconds since the Unix epoch (`u64`),
//! and all arithmetic saturates — hostile header values cannot overflow.
//!
//! Scope (RFC 9111 §4.2, §4.3):
//!
//! * [`CachePolicy`] is built from a response status and its header fields.
//!   [`CachePolicy::is_fresh`] compares the freshness lifetime against the
//!   current age, using `s-maxage`, `max-age`, `Expires`, and the §4.2.2
//!   heuristic in that order.
//! * [`parse_cache_control`] handles case-insensitive directive names,
//!   quoted values (including `quoted-pair` escapes), commas inside quotes,
//!   and saturating `delta-seconds`.
//! * [`CachePolicy::conditional_headers`] builds `If-None-Match` /
//!   `If-Modified-Since` request fields for a revalidation fetch.
//!
//! Deliberate limitations (documented so callers are not surprised):
//!
//! * HTTP-date parsing accepts IMF-fixdate, RFC 850, and `asctime` forms
//!   (RFC 9111 §5.6.7), with two-digit years mapped 70-99 → 19xx and
//!   00-69 → 20xx (the cookie-date rule); days of week are not verified
//!   against the actual date. An unparseable date is absent.
//! * No response_delay correction: the caller supplies a single `now_secs`
//!   and this module assumes the response arrived at that instant, so
//!   `current_age = max(0, now - Date) + Age` (RFC 9111 §4.2.3 with a zero
//!   response delay). There is no stored `request_time`/`response_time`.
//! * Qualified `no-cache="field"` is treated like unqualified `no-cache`
//!   (always stale). RFC 9111 §5.2.2.4 would permit storing it; the v1
//!   helper has no field-level cache and takes the conservative route.
//! * Only responses with a cacheable-by-default final status (RFC 9111 §3)
//!   can be fresh without an explicit `max-age`/`Expires`. A private cache
//!   is assumed, but `s-maxage` is honored anyway because callers may
//!   share policies across contexts; `private` is not interpreted.
//! * Freshness at exactly `current_age == freshness_lifetime` is STALE,
//!   per "freshness_lifetime > current_age" (RFC 9111 §4.2).
//! * No `Vary`, `no-transform`, `only-if-cached`, stale-if-error, or
//!   request-directive processing: those belong to a cache store, not to
//!   this pure helper. No wall-clock reads: `now_secs` is supplied.
//!
//! # WIRING:
//!
//! No call sites are changed by this file. In `crates/bowser_net/src/lib.rs`
//! add `pub mod http_cache;`. Then, in `crates/bowser_net/src/fetch.rs`:
//!
//! 1. After a final `Response` is assembled in `fetch_once` (or in
//!    `fetch_with_trace_in_context` before returning it), build
//!    `let policy = crate::http_cache::CachePolicy::from_headers(resp.status, &resp.headers);`
//!    and store it alongside the cached response body/URL in the caller's
//!    cache map (e.g. the loader's `ImageCache` in `bowser_app`).
//! 2. Before a cache hit is reused, call
//!    `policy.is_fresh(now_secs)`; when stale, call
//!    `policy.conditional_headers()` and push each `(name, value)` into
//!    `Request.headers` for the revalidation fetch.
//! 3. On `304 Not Modified`, keep the cached body and merge only the new
//!    headers; on any other status, replace the entry with the new response
//!    and a freshly built `CachePolicy`. A `no-store` policy must never be
//!    stored in the first place.
//!
//! Standard-library Rust only. See /AGENTS.md.

/// Freshness lifetime cap for the RFC 9111 §4.2.2 heuristic: 24 hours.
pub const HEURISTIC_CAP_SECS: u64 = 24 * 60 * 60;

/// Maximum number of bytes of `Cache-Control` text interpreted per field.
/// Hostile servers cannot make header parsing unbounded in time.
const MAX_CACHE_CONTROL_LEN: usize = 16 * 1024;

/// A parsed `Cache-Control` response directive set.
///
/// Fields are public so callers can inspect them directly; values are
/// already normalized (names matched case-insensitively, delta-seconds
/// saturated). `None` means the directive was absent or had no usable
/// value.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CacheControl {
    pub max_age: Option<u64>,
    pub s_maxage: Option<u64>,
    pub no_cache: bool,
    pub no_store: bool,
    pub must_revalidate: bool,
    pub must_understand: bool,
    pub private: bool,
    pub public: bool,
    pub immutable: bool,
    pub stale_while_revalidate: Option<u64>,
}

impl CacheControl {
    /// Parse one `Cache-Control` field value. Multiple field values should
    /// be parsed separately and merged by the caller (first occurrence of
    /// each directive wins across fields, per RFC 9111 §4.2.1).
    pub fn parse(input: &str) -> Self {
        parse_cache_control(input)
    }

    /// Merge `other` into `self`, keeping the first occurrence of every
    /// directive: `self` wins wherever it has a value.
    pub fn merge(&mut self, other: Self) {
        if self.max_age.is_none() {
            self.max_age = other.max_age;
        }
        if self.s_maxage.is_none() {
            self.s_maxage = other.s_maxage;
        }
        if self.stale_while_revalidate.is_none() {
            self.stale_while_revalidate = other.stale_while_revalidate;
        }
        self.no_cache |= other.no_cache;
        self.no_store |= other.no_store;
        self.must_revalidate |= other.must_revalidate;
        self.must_understand |= other.must_understand;
        self.private |= other.private;
        self.public |= other.public;
        self.immutable |= other.immutable;
    }
}

/// Parse a single `Cache-Control` field value into its directives.
///
/// Directive names are case-insensitive; surrounding OWS and whitespace
/// around `=` are ignored. Values may be quoted (`max-age="60"`) and may
/// contain escaped characters (`no-cache="Set-Cookie, \\"x\\""`). Unknown
/// directives are ignored. Duplicate directives keep the first value.
pub fn parse_cache_control(input: &str) -> CacheControl {
    let mut cc = CacheControl::default();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    // A field value longer than this is pathological; parsing the prefix
    // still produces a usable (fail-closed) policy.
    let end = bytes.len().min(MAX_CACHE_CONTROL_LEN);
    while i < end {
        while i < end && matches!(bytes[i], b' ' | b'\t' | b',') {
            i += 1;
        }
        let name_start = i;
        while i < end && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
            i += 1;
        }
        if i == name_start {
            // Not a directive name: skip one byte so a stray quote/comma
            // cannot stall the parser.
            i += 1;
            continue;
        }
        let name = input[name_start..i].to_ascii_lowercase();
        while i < end && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let mut value: Option<String> = None;
        if i < end && bytes[i] == b'=' {
            i += 1;
            while i < end && matches!(bytes[i], b' ' | b'\t') {
                i += 1;
            }
            if i < end && bytes[i] == b'"' {
                i += 1;
                let mut buf = String::new();
                while i < end {
                    match bytes[i] {
                        b'\\' if i + 1 < end => {
                            buf.push(bytes[i + 1] as char);
                            i += 2;
                        }
                        b'"' => {
                            i += 1;
                            break;
                        }
                        b => {
                            buf.push(b as char);
                            i += 1;
                        }
                    }
                }
                value = Some(buf);
            } else {
                let start = i;
                while i < end && bytes[i] != b',' {
                    i += 1;
                }
                let token = input[start..i].trim_matches(|c| c == ' ' || c == '\t');
                value = Some(token.to_string());
            }
        }
        // First occurrence wins for duplicate directives.
        match name.as_str() {
            "max-age" if cc.max_age.is_none() => {
                cc.max_age = value.as_deref().and_then(parse_delta_seconds);
            }
            "s-maxage" if cc.s_maxage.is_none() => {
                cc.s_maxage = value.as_deref().and_then(parse_delta_seconds);
            }
            "stale-while-revalidate" if cc.stale_while_revalidate.is_none() => {
                cc.stale_while_revalidate = value.as_deref().and_then(parse_delta_seconds);
            }
            "no-cache" => cc.no_cache = true,
            "no-store" => cc.no_store = true,
            "must-revalidate" => cc.must_revalidate = true,
            "must-understand" => cc.must_understand = true,
            "private" => cc.private = true,
            "public" => cc.public = true,
            "immutable" => cc.immutable = true,
            _ => {}
        }
    }
    cc
}

/// Parse a `delta-seconds` value with saturating arithmetic.
///
/// Returns `None` for empty, non-decimal, or negative values; a digit run
/// that overflows `u64` saturates at `u64::MAX` instead of wrapping.
fn parse_delta_seconds(value: &str) -> Option<u64> {
    let s = value.trim_matches(|c| c == ' ' || c == '\t');
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut n: u64 = 0;
    for b in s.bytes() {
        let d = (b - b'0') as u64;
        n = n.saturating_mul(10).saturating_add(d);
    }
    Some(n)
}

/// Parse an HTTP-date into epoch seconds (RFC 9111 §5.6.7).
///
/// Accepts IMF-fixdate (`Sun, 06 Nov 1994 08:49:37 GMT`), RFC 850
/// (`Sunday, 06-Nov-94 08:49:37 GMT`) and asctime
/// (`Sun Nov  6 08:49:37 1994`). Day names are not cross-checked against
/// the calendar date. Two-digit years follow the cookie-date convention
/// (70-99 → 19xx, 00-69 → 20xx). `None` when no form matches.
pub fn parse_http_date(input: &str) -> Option<u64> {
    let s = input.trim();
    parse_imf_fixdate(s)
        .or_else(|| parse_rfc850(s))
        .or_else(|| parse_asctime(s))
}

/// `Sun, 06 Nov 1994 08:49:37 GMT` (29 bytes).
fn parse_imf_fixdate(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() != 29 || b[3] != b',' || b[4] != b' ' || b[7] != b' ' || b[11] != b' ' {
        return None;
    }
    if b[16] != b' ' || b[19] != b':' || b[22] != b':' || &b[25..29] != b" GMT" {
        return None;
    }
    let day = two_digits(b, 5)?;
    let month = parse_month(&s[8..11])?;
    let year = four_digits(b, 12)?;
    let hour = two_digits(b, 17)?;
    let minute = two_digits(b, 20)?;
    let second = two_digits(b, 23)?;
    epoch_seconds(year, month, day, hour, minute, second)
}

/// `Sunday, 06-Nov-94 08:49:37 GMT`: everything after the comma is fixed.
fn parse_rfc850(s: &str) -> Option<u64> {
    let comma = s.find(',')?;
    let rest = s[comma + 1..].trim_start();
    let b = rest.as_bytes();
    if b.len() != 22
        || b[2] != b'-'
        || b[6] != b'-'
        || b[9] != b' '
        || b[12] != b':'
        || b[15] != b':'
        || &b[18..22] != b" GMT"
    {
        return None;
    }
    let day = two_digits(b, 0)?;
    let month = parse_month(&rest[3..6])?;
    let mut year = two_digits(b, 7)?;
    year += if year >= 70 { 1900 } else { 2000 };
    let hour = two_digits(b, 10)?;
    let minute = two_digits(b, 13)?;
    let second = two_digits(b, 16)?;
    epoch_seconds(year, month, day, hour, minute, second)
}

/// `Sun Nov  6 08:49:37 1994`: asctime's day field is space-padded.
fn parse_asctime(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    // "Sun Nov  6 08:49:37 1994": day is a space-padded 2-char field.
    if b.len() != 24
        || b[3] != b' '
        || b[7] != b' '
        || b[10] != b' '
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b' '
    {
        return None;
    }
    let month = parse_month(&s[4..7])?;
    let day_str = std::str::from_utf8(&b[8..10]).ok()?.trim();
    let day: u32 = day_str.parse().ok()?;
    let hour = two_digits(b, 11)?;
    let minute = two_digits(b, 14)?;
    let second = two_digits(b, 17)?;
    let year = four_digits(b, 20)?;
    epoch_seconds(year, month, day, hour, minute, second)
}

fn two_digits(b: &[u8], at: usize) -> Option<u32> {
    if at + 2 > b.len() || !b[at].is_ascii_digit() || !b[at + 1].is_ascii_digit() {
        return None;
    }
    Some((b[at] - b'0') as u32 * 10 + (b[at + 1] - b'0') as u32)
}

fn four_digits(b: &[u8], at: usize) -> Option<u32> {
    if at + 4 > b.len() || !b[at..at + 4].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(
        (b[at] - b'0') as u32 * 1000
            + (b[at + 1] - b'0') as u32 * 100
            + (b[at + 2] - b'0') as u32 * 10
            + (b[at + 3] - b'0') as u32,
    )
}

fn parse_month(s: &str) -> Option<u32> {
    match s {
        "Jan" => Some(1),
        "Feb" => Some(2),
        "Mar" => Some(3),
        "Apr" => Some(4),
        "May" => Some(5),
        "Jun" => Some(6),
        "Jul" => Some(7),
        "Aug" => Some(8),
        "Sep" => Some(9),
        "Oct" => Some(10),
        "Nov" => Some(11),
        "Dec" => Some(12),
        _ => None,
    }
}

/// Days from the Unix epoch to the start of a civil date (Howard Hinnant's
/// algorithm). Mirrors `crypto::x509::days_from_civil`, which is private.
fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y } as i64;
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn epoch_seconds(
    year: u32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
) -> Option<u64> {
    if year < 1601
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }
    let days = days_from_civil(year as i32, month, day);
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86_400 + (hour as u64) * 3600 + (minute as u64) * 60 + second as u64)
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        _ => 0,
    }
}

/// First value for `name` (case-insensitive) in a header list.
fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

/// Status codes that are heuristically cacheable by default in a private
/// cache (RFC 9111 §3). Other statuses still honor explicit `max-age` /
/// `Expires`, but only when the directive is present.
fn status_cacheable_by_default(status: u16) -> bool {
    matches!(
        status,
        200 | 203 | 204 | 206 | 300 | 301 | 308 | 404 | 405 | 410 | 414 | 501
    )
}

/// The parsed freshness/revalidation policy of one response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachePolicy {
    /// Cache-Control directives from all `Cache-Control` fields.
    pub cache_control: CacheControl,
    /// `Date` field, epoch seconds, when parseable.
    pub date: Option<u64>,
    /// `Age` field (saturating; malformed → `None`).
    pub age: Option<u64>,
    /// `Expires` field, epoch seconds, when parseable.
    pub expires: Option<u64>,
    /// `ETag` field, verbatim.
    pub etag: Option<String>,
    /// `Last-Modified` field, verbatim.
    pub last_modified: Option<String>,
    /// Cacheable-by-default status (RFC 9111 §3).
    pub default_cacheable: bool,
}

impl CachePolicy {
    /// Build a policy from a response status and header list.
    ///
    /// All `Cache-Control` fields are parsed and merged (first directive
    /// occurrence wins). Header lookups are case-insensitive. `Age` is
    /// saturated at `u64::MAX`; negative or unparseable ages are absent.
    pub fn from_headers(status: u16, headers: &[(String, String)]) -> Self {
        let mut cache_control = CacheControl::default();
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("cache-control") {
                cache_control.merge(parse_cache_control(value));
            }
        }
        let age = header(headers, "age").and_then(|v| {
            let t = v.trim();
            if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut n: u64 = 0;
            for b in t.bytes() {
                n = n.saturating_mul(10).saturating_add((b - b'0') as u64);
            }
            Some(n)
        });
        Self {
            cache_control,
            date: header(headers, "date").and_then(parse_http_date),
            age,
            expires: header(headers, "expires").and_then(parse_http_date),
            etag: header(headers, "etag").map(str::to_string),
            last_modified: header(headers, "last-modified").map(str::to_string),
            default_cacheable: status_cacheable_by_default(status),
        }
    }

    /// RFC 9111 §4.2.1 freshness lifetime (seconds).
    ///
    /// Precedence: `s-maxage` > `max-age` > `Expires - Date` > heuristic
    /// (10% of `Date - Last-Modified`, capped at 24 h, only when the
    /// response is cacheable by default). `None` means no usable lifetime.
    pub fn freshness_lifetime_secs(&self) -> Option<u64> {
        if let Some(max) = self.cache_control.s_maxage.or(self.cache_control.max_age) {
            return Some(max);
        }
        if let (Some(expires), Some(date)) = (self.expires, self.date) {
            return Some(expires.saturating_sub(date));
        }
        if !self.default_cacheable {
            return None;
        }
        let lm = self.last_modified.as_deref().and_then(parse_http_date)?;
        heuristic_freshness_secs(Some(lm), self.date)
    }

    /// Current age of the response at `now_secs` (RFC 9111 §4.2.3, with a
    /// zero response delay and a single caller-supplied clock reading).
    pub fn current_age_secs(&self, now_secs: u64) -> u64 {
        let apparent = self.date.map_or(0, |date| now_secs.saturating_sub(date));
        apparent.saturating_add(self.age.unwrap_or(0))
    }

    /// True when the response is still fresh at `now_secs`.
    ///
    /// `no-cache` and `no-store` are always stale. Otherwise the response
    /// is fresh exactly when `freshness_lifetime > current_age`
    /// (RFC 9111 §4.2): equality is already stale.
    pub fn is_fresh(&self, now_secs: u64) -> bool {
        if self.cache_control.no_cache || self.cache_control.no_store {
            return false;
        }
        match self.freshness_lifetime_secs() {
            Some(lifetime) => lifetime > self.current_age_secs(now_secs),
            None => false,
        }
    }

    /// Request header fields for a conditional revalidation fetch.
    ///
    /// `If-None-Match` carries the response's ETag verbatim (weak ETags
    /// are usable for GET/HEAD revalidation, RFC 9111 §3.2). `If-Modified-
    /// Since` carries the Last-Modified field verbatim. Both are emitted
    /// when present; an empty vector means an unconditional fetch.
    pub fn conditional_headers(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(2);
        if let Some(etag) = &self.etag
            && !etag.is_empty()
        {
            out.push(("If-None-Match".into(), etag.clone()));
        }
        if let Some(lm) = &self.last_modified
            && !lm.is_empty()
        {
            out.push(("If-Modified-Since".into(), lm.clone()));
        }
        out
    }
}

/// Heuristic freshness lifetime from `Last-Modified` and `Date`
/// (RFC 9111 §4.2.2): 10% of the time since last modification, capped at
/// 24 hours. Both arguments are epoch seconds.
///
/// Returns `None` when either time is absent or when `last_modified` is in
/// the future relative to `date` (no positive age to scale). The result is
/// saturating; no wall clock is read.
pub fn heuristic_freshness_secs(last_modified: Option<u64>, date: Option<u64>) -> Option<u64> {
    let lm = last_modified?;
    let date = date?;
    if lm > date {
        return None;
    }
    Some((date - lm) / 10).map(|n| n.min(HEURISTIC_CAP_SECS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(n, v)| ((*n).to_string(), (*v).to_string()))
            .collect()
    }

    const D: &str = "Sun, 06 Nov 1994 08:49:37 GMT"; // 784111777

    #[test]
    fn parse_cache_control_is_case_insensitive_and_trims_ows() {
        let cc = parse_cache_control("  MAX-AGE = 60 , No-Store , Must-Revalidate  ");
        assert_eq!(cc.max_age, Some(60));
        assert!(cc.no_store);
        assert!(cc.must_revalidate);
        assert!(!cc.no_cache);
    }

    #[test]
    fn parse_cache_control_handles_quoted_values_and_escapes() {
        let cc = parse_cache_control(r#"no-cache="Set-Cookie, x", max-age="120""#);
        assert!(cc.no_cache);
        assert_eq!(cc.max_age, Some(120));
        let cc2 = parse_cache_control(r#"private="a\"b,c""#);
        assert!(cc2.private);
    }

    #[test]
    fn parse_cache_control_saturates_delta_seconds() {
        let cc = parse_cache_control("max-age=99999999999999999999999, s-maxage=0");
        assert_eq!(cc.max_age, Some(u64::MAX));
        assert_eq!(cc.s_maxage, Some(0));
        let cc = parse_cache_control("max-age=-1, s-maxage=abc");
        assert_eq!(cc.max_age, None);
        assert_eq!(cc.s_maxage, None);
    }

    #[test]
    fn parse_cache_control_duplicates_keep_first_and_unknown_ignored() {
        let cc = parse_cache_control("max-age=10, max-age=20, x-what=7");
        assert_eq!(cc.max_age, Some(10));
    }

    #[test]
    fn cache_control_merge_keeps_first_occurrence_across_fields() {
        let mut cc = parse_cache_control("max-age=10");
        cc.merge(parse_cache_control("max-age=99, no-cache"));
        assert_eq!(cc.max_age, Some(10));
        assert!(cc.no_cache);
    }

    #[test]
    fn parse_http_date_accepts_all_three_forms() {
        let expected = 784_111_777;
        assert_eq!(parse_http_date(D), Some(expected));
        assert_eq!(
            parse_http_date("Sunday, 06-Nov-94 08:49:37 GMT"),
            Some(expected)
        );
        assert_eq!(parse_http_date("Sun Nov  6 08:49:37 1994"), Some(expected));
        assert_eq!(parse_http_date("not a date"), None);
        assert_eq!(parse_http_date("Sun, 31 Feb 1994 08:49:37 GMT"), None);
    }

    #[test]
    fn age_field_saturates_and_malformed_is_absent() {
        let p = CachePolicy::from_headers(200, &headers(&[("Age", "99999999999999999999999")]));
        assert_eq!(p.age, Some(u64::MAX));
        let p = CachePolicy::from_headers(200, &headers(&[("Age", "-3")]));
        assert_eq!(p.age, None);
    }

    #[test]
    fn max_age_freshness_boundary_is_strictly_less() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[("Cache-Control", "max-age=60"), ("Date", D)]),
        );
        let start = 784_111_777 + 59;
        assert!(p.is_fresh(start));
        assert!(!p.is_fresh(start + 1)); // age == 60 → stale
    }

    #[test]
    fn current_age_includes_date_and_age() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[("Cache-Control", "max-age=100"), ("Date", D), ("Age", "20")]),
        );
        assert_eq!(p.current_age_secs(784_111_777 + 30), 50);
        assert!(p.is_fresh(784_111_777 + 30)); // 50 < 100
        assert!(!p.is_fresh(784_111_777 + 80)); // 100 == 100
    }

    #[test]
    fn s_maxage_overrides_max_age() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[("Cache-Control", "max-age=10, s-maxage=100")]),
        );
        assert_eq!(p.freshness_lifetime_secs(), Some(100));
    }

    #[test]
    fn expires_minus_date_provides_lifetime() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[("Date", D), ("Expires", "Sun, 06 Nov 1994 09:49:37 GMT")]),
        );
        assert_eq!(p.freshness_lifetime_secs(), Some(3600));
        assert!(p.is_fresh(784_111_777 + 3599));
        assert!(!p.is_fresh(784_111_777 + 3600));
    }

    #[test]
    fn expires_without_date_is_not_usable() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[("Expires", "Sun, 06 Nov 1994 09:49:37 GMT")]),
        );
        assert_eq!(p.freshness_lifetime_secs(), None);
        assert!(!p.is_fresh(0));
    }

    #[test]
    fn no_cache_and_no_store_are_always_stale() {
        for directive in ["no-cache", "no-store", "no-cache=\"Set-Cookie\""] {
            let p = CachePolicy::from_headers(
                200,
                &headers(&[("Cache-Control", directive), ("Date", D), ("Age", "0")]),
            );
            assert!(!p.is_fresh(784_111_777), "{directive}");
        }
    }

    #[test]
    fn must_revalidate_does_not_affect_freshness() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[
                ("Cache-Control", "max-age=60, must-revalidate"),
                ("Date", D),
            ]),
        );
        assert!(p.is_fresh(784_111_777));
        assert!(!p.is_fresh(784_111_777 + 60));
    }

    #[test]
    fn heuristic_is_ten_percent_capped_at_one_day() {
        let date = 1_000_000;
        assert_eq!(
            heuristic_freshness_secs(Some(date - 3600), Some(date)),
            Some(360)
        );
        assert_eq!(
            heuristic_freshness_secs(Some(0), Some(date)),
            Some(HEURISTIC_CAP_SECS)
        );
        assert_eq!(heuristic_freshness_secs(Some(date + 1), Some(date)), None);
        assert_eq!(heuristic_freshness_secs(None, Some(date)), None);
        assert_eq!(heuristic_freshness_secs(Some(0), None), None);
    }

    #[test]
    fn heuristic_used_only_for_default_cacheable_status() {
        let hs = headers(&[
            ("Date", D),
            ("Last-Modified", "Sun, 06 Nov 1994 07:49:37 GMT"),
        ]);
        let good = CachePolicy::from_headers(200, &hs);
        assert_eq!(good.freshness_lifetime_secs(), Some(360));
        let bad = CachePolicy::from_headers(500, &hs);
        assert_eq!(bad.freshness_lifetime_secs(), None);
        assert!(!bad.is_fresh(784_111_777));
    }

    #[test]
    fn conditional_headers_include_etag_and_last_modified() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[
                ("ETag", "W/\"v1\""),
                ("Last-Modified", D),
                ("Cache-Control", "max-age=0"),
            ]),
        );
        assert_eq!(
            p.conditional_headers(),
            vec![
                ("If-None-Match".to_string(), "W/\"v1\"".to_string()),
                ("If-Modified-Since".to_string(), D.to_string()),
            ]
        );
        let bare = CachePolicy::from_headers(200, &[]);
        assert!(bare.conditional_headers().is_empty());
    }

    #[test]
    fn multiple_cache_control_fields_are_combined() {
        let p = CachePolicy::from_headers(
            200,
            &headers(&[
                ("cache-control", "max-age=60"),
                ("CACHE-CONTROL", "no-cache, must-revalidate"),
            ]),
        );
        assert_eq!(p.cache_control.max_age, Some(60));
        assert!(p.cache_control.no_cache);
        assert!(p.cache_control.must_revalidate);
        assert!(!p.is_fresh(0));
    }

    #[test]
    fn explicit_freshness_overrides_non_cacheable_default_status() {
        let p = CachePolicy::from_headers(
            500,
            &headers(&[("Cache-Control", "max-age=60"), ("Date", D)]),
        );
        assert_eq!(p.freshness_lifetime_secs(), Some(60));
        assert!(p.is_fresh(784_111_777));
    }
}
