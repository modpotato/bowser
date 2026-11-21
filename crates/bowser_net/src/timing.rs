//! Pure navigation-timing accumulation over [`crate::fetch::FetchTrace`].
//!
//! A [`FetchTrace`] lists every URL a fetch actually hit, in order, but
//! carries no clocks: `fetch.rs` records hop identity, not hop timing. This
//! module supplies the missing half as a small, clock-injected accumulator:
//!
//! * [`NavigationTimingRecorder`] is poked by whatever drives the fetch
//!   (`bowser_app::navigation`, or a future streaming reader) at each phase
//!   boundary it already knows about — it never reads a clock itself, so it
//!   is pure and deterministic.
//! * [`NavigationTimingRecorder::finish`] takes the resulting `FetchTrace`
//!   and produces a [`NavigationTiming`]: the phase table a
//!   `PerformanceNavigationTiming` entry needs, with the spec's own member
//!   names (see [`NavigationTiming::js_numeric_members`]).
//!
//! The trace contributes three things, and they are the only three things it
//! can contribute:
//!
//! 1. **`redirectCount`** — `hops.len() - 1`. `fetch.rs` pushes a hop for the
//!    initial URL and for every redirect target, including method-rewritten
//!    307/308 hops, so the count is exact rather than inferred.
//! 2. **The final URL** — `hops.last()`. Its scheme decides whether
//!    `secureConnectionStart` is meaningful (`https` only) and, with
//!    [`ConnectionKind::Multiplexed`], what `nextHopProtocol` must be.
//! 3. **Whether the chain redirected at all** — a single-hop trace forces the
//!    redirect section to zero, per the Resource Timing processing model.
//!
//! Phases are reported in milliseconds as offsets from the navigation start
//! the recorder was built with, matching
//! [`startTime`](https://www.w3.org/TR/navigation-timing-2/#dom-performancenavigationtiming-starttime)
//! = 0 for a navigation entry.
//!
//! # What this module does *not* own
//!
//! `domInteractive`, `domContentLoadedEventStart/End`, `domComplete`, and
//! `loadEventStart/End` are document/parser milestones, not network ones.
//! They live in `bowser_app::navigation` (which drives parse →
//! `DOMContentLoaded` → `load`, and defers `load` past the first layout when
//! `tab.defer_load` is set). The JS island composes them with this record;
//! see the wiring notes below.
//!
//! # Connection reuse
//!
//! The Resource Timing processing model collapses the name-resolution and
//! connection phases onto `fetchStart` when the connection was not dialed for
//! this request. That distinction is real in this codebase — `fetch.rs`
//! distinguishes a fresh dial from `pool.take(&key)` (already-established
//! HTTP/1.1 or resumed HTTP/2) and from `pool.take_shared_h2` (a stream
//! multiplexed onto an open session) — so the caller reports it and `finish`
//! applies the rule instead of trusting whatever the recorder saw:
//!
//! | [`ConnectionKind`] | `domainLookupStart/End` | `connectStart/End` | `secureConnectionStart` |
//! |---|---|---|---|
//! | `Fresh` | as recorded | as recorded | as recorded (`https`), else 0 |
//! | `Pooled` | `fetchStart` | `fetchStart` | `fetchStart` (`https`), else 0 |
//! | `Multiplexed` | `fetchStart` | `fetchStart` | `fetchStart` (`https`), else 0 |
//!
//! A caller that never says otherwise gets `Fresh`, the conservative answer.
//!
//! # Deliberate limitations
//!
//! * **An unrecorded phase reports `0`, not an estimate.** The spec uses 0 for
//!   "not available" (`secureConnectionStart` when there was no TLS hop is the
//!   everyday example), so a driver that pokes only some boundaries gets a
//!   table with zeros rather than invented numbers. `redirectCount > 0` with a
//!   zero redirect span means the driver failed to report it; browsers never
//!   produce that combination.
//! * **No `timing allow check`.** Cross-origin resources zero their phases
//!   unless allowed by `Timing-Allow-Origin`; a *navigation* entry is
//!   same-origin with the document by construction, so the check is not
//!   modelled here. Reusing this record for a subresource would need it.
//! * **Interim 1xx responses are not phases.** `fetch.rs` skips up to
//!   `MAX_INTERIM_RESPONSES` of them before the final head; they fall inside
//!   the request span.
//! * **One record per hop chain, not per hop.** The redirect section is
//!   coalesced exactly as the spec coalesces it. Per-hop breakdowns would need
//!   clocks inside `fetch.rs`, which is the wiring this module is waiting on.
//! * **A failed fetch has no trace.** `fetch.rs` drops the partial trace with
//!   the error, so an error path has nothing to pass here. Drivers should hand
//!   `finish` a one-hop trace naming the URL they attempted
//!   (`FetchTrace { hops: vec![url] }`), which is what `bowser_app`'s own tests
//!   already construct.
//!
//! # WIRING
//!
//! This file changes no call sites. Add `pub mod timing;` to
//! `crates/bowser_net/src/lib.rs`. Then:
//!
//! 1. In `bowser_app::navigation::run_loader` (or `load_document_blocking`),
//!    build `NavigationTimingRecorder::new(Instant::now())` at the top of the
//!    navigation, and hand it to the loader so the fetch path can poke
//!    `dns`/`connect`/`secure_connection_start`/`request_start`/
//!    `response_start`/`response_end`. The cheapest honest milestone set today
//!    is `fetch_start` (before `fetch_with_trace…`), `response_start` and
//!    `response_end` around the response — `fetch.rs` already computes
//!    `sent_at` and the head/body boundary; exposing them as a `&mut
//!    NavigationTimingRecorder` argument is the follow-up patch that makes the
//!    DNS/connect/TLS rows non-zero.
//! 2. Store the finished record on `LoadedDocument` next to the trace it came
//!    from, and pass it to the install (`install_loaded_document`) so the page
//!    realm can answer `performance.getEntriesByType("navigation")`.
//! 3. In `bowser_js`, mint a `PerformanceNavigationTiming`-shaped object from
//!    [`NavigationTiming::js_numeric_members`] plus `name` = `final_url` and
//!    `entryType` = [`JS_ENTRY_TYPE`]. Two `bowser_js` sites to touch:
//!
//!    * `bindings_performance.rs::n_get_entries_by_type` filters the retained
//!      entry list by `entryType`, and that list only ever holds `mark` and
//!      `measure`; a navigation entry needs its own slot alongside the
//!      `TIMING_HOSTS` table (one per context, replaced on each navigation).
//!    * `bindings_performance_observer.rs` hard-codes `name == "mark" ||
//!      name == "measure"` in BOTH arms of its `observe()` option parsing
//!      (`entryTypes` list and single `type`); `"navigation"` must be admitted
//!      there or a page observing it silently gets nothing.
//!
//!    The document milestones (`domInteractive`,
//!    `domContentLoadedEventStart/End`, `domComplete`, `loadEventStart/End`)
//!    are appended by the same binding from marks `bowser_app::navigation`
//!    takes; this module never sees them.
//!
//! Standard-library Rust only: no clock reads, no I/O, no allocation beyond
//! one `String` per finished record. See /AGENTS.md.

use std::time::Instant;

use bowser_url::Url;

use crate::fetch::FetchTrace;

/// `PerformanceEntry.entryType` for a navigation timing entry.
pub const JS_ENTRY_TYPE: &str = "navigation";

/// Default `nextHopProtocol` when the driver recorded nothing: every request
/// this client sends starts as HTTP/1.1, and ALPN may upgrade it to `h2`.
pub const DEFAULT_NEXT_HOP_PROTOCOL: &str = "http/1.1";

/// The protocol id reported for a stream multiplexed on an open HTTP/2
/// session, regardless of what the driver recorded: the session's ALPN
/// negotiation already happened on an earlier fetch.
pub const MULTIPLEXED_NEXT_HOP_PROTOCOL: &str = "h2";

// ---------------------------------------------------------------------------
// Span
// ---------------------------------------------------------------------------

/// A recorded interval, in milliseconds from the navigation start.
///
/// `start <= end` always holds; constructors clamp, so a driver that reports
/// boundaries out of order cannot produce a negative duration. An all-zero
/// span means "not recorded" (see [`Span::is_recorded`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    /// Interval start, in milliseconds from the navigation start.
    pub start: f64,
    /// Interval end, in milliseconds from the navigation start.
    pub end: f64,
}

impl Span {
    /// The "not recorded" span.
    pub const ZERO: Self = Self {
        start: 0.0,
        end: 0.0,
    };

    /// A span from `start` to `end`, clamped to be non-negative and ordered.
    ///
    /// Non-finite inputs collapse to [`Span::ZERO`]: a `NaN` from a bad
    /// `Instant` subtraction must not poison the whole record.
    pub fn new(start: f64, end: f64) -> Self {
        if !start.is_finite() || !end.is_finite() {
            return Self::ZERO;
        }
        let start = start.max(0.0);
        let end = end.max(start);
        Self { start, end }
    }

    /// The span's length in milliseconds (`0` for [`Span::ZERO`]).
    pub fn duration(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }

    /// Whether the driver recorded anything for this phase.
    ///
    /// A span that legitimately starts *and* ends at exactly the navigation
    /// start is indistinguishable from an unrecorded one; both mean "nothing
    /// to report here", which is how the spec's 0 already reads.
    pub fn is_recorded(&self) -> bool {
        self.start > 0.0 || self.end > 0.0
    }
}

// ---------------------------------------------------------------------------
// ConnectionKind
// ---------------------------------------------------------------------------

/// How the final hop's connection was obtained.
///
/// This is exactly the `Fresh` / `pool.take` / `pool.take_shared_h2`
/// trichotomy in `fetch.rs`, in the terms the Resource Timing model needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConnectionKind {
    /// Dialed for this request: DNS, TCP, and (for `https`) TLS all happened
    /// inside the measured window.
    #[default]
    Fresh,
    /// Taken from the connection pool: the socket already existed, so
    /// resolution and connection establishment are not attributable to this
    /// fetch.
    Pooled,
    /// A stream multiplexed on an already-open HTTP/2 session: the whole
    /// connection phase belongs to whichever fetch opened the session.
    Multiplexed,
}

impl ConnectionKind {
    /// Whether the name-resolution and connection phases are attributable to
    /// this fetch. `false` means `finish` collapses them onto `fetchStart`.
    pub fn dialed_for_this_fetch(self) -> bool {
        matches!(self, Self::Fresh)
    }
}

// ---------------------------------------------------------------------------
// NavigationTiming
// ---------------------------------------------------------------------------

/// A finished navigation timing record: the phase table a
/// `PerformanceNavigationTiming` entry is built from.
///
/// Every field is milliseconds from the navigation start. Zeros mean "not
/// recorded" (or "not applicable"), never "instantaneous" — see the module
/// docs. Fields are public so a caller can adjust one row (a driver poking a
/// phase the recorder has no setter for) without rebuilding the record.
#[derive(Clone, Debug, PartialEq)]
pub struct NavigationTiming {
    /// The URL actually fetched last: the trace's final hop.
    pub final_url: Url,
    /// Number of redirects followed (`hops.len() - 1`), never negative.
    pub redirect_count: u32,
    /// Whether the final hop's scheme was `https`, which is what makes
    /// `secure_connection_start` meaningful.
    pub secure: bool,
    /// ALPN protocol id of the final hop's connection.
    pub next_hop_protocol: String,
    /// `workerStart`: always `0` — this engine has no service workers, so the
    /// document realm is the fetch realm (the spec's "no worker" value).
    pub worker_start: f64,
    /// `fetchStart`: when the fetch was initiated.
    pub fetch_start: f64,
    /// `domainLookupStart`.
    pub domain_lookup_start: f64,
    /// `domainLookupEnd`.
    pub domain_lookup_end: f64,
    /// `connectStart`.
    pub connect_start: f64,
    /// `connectEnd`.
    pub connect_end: f64,
    /// `secureConnectionStart`: `https` only; `0` on a plaintext hop or when
    /// the connection was reused.
    pub secure_connection_start: f64,
    /// `requestStart`: when the request head started going out.
    pub request_start: f64,
    /// `responseStart`: first byte of the response head.
    pub response_start: f64,
    /// `responseEnd`: last byte of the response body.
    pub response_end: f64,
}

impl NavigationTiming {
    /// `startTime`, which is `0` by definition for a navigation entry
    /// (Navigation Timing 2 §3.2): every other member is an offset from the
    /// navigation start.
    pub const START_TIME: f64 = 0.0;

    /// Head-byte allowance added to an encoded body size to approximate
    /// `transferSize`. Chrome reports 300 for a response it knows nothing
    /// about; the same figure keeps this record's number comparable.
    pub const HEAD_ALLOWANCE: u64 = 300;

    /// `duration` = `responseEnd - startTime`.
    pub fn duration(&self) -> f64 {
        (self.response_end - Self::START_TIME).max(0.0)
    }

    /// `redirectStart`: the first byte leaving on the initial hop. The spec
    /// says `0` when nothing redirected, so a single-hop trace reports `0`
    /// even if the driver recorded a request start.
    pub fn redirect_start(&self) -> f64 {
        if self.redirect_count == 0 {
            0.0
        } else {
            self.request_start
        }
    }

    /// `redirectEnd`: `responseEnd` of the last redirect response. The trace
    /// cannot date individual hops, so the whole redirect section is
    /// coalesced onto the final response end; with no redirects it is `0`.
    pub fn redirect_end(&self) -> f64 {
        if self.redirect_count == 0 {
            0.0
        } else {
            self.response_end
        }
    }

    /// `transferSize` for a response whose on-the-wire body was
    /// `encoded_body_size` bytes: the body plus [`Self::HEAD_ALLOWANCE`],
    /// per the Resource Timing §4.3 note that a size of 0 means "unknown"
    /// (so a real transfer can never be reported as 0).
    ///
    /// Byte counts are not this record's data — the caller owns the
    /// `Response` — which is why this is an associated function taking the
    /// size rather than a getter.
    pub fn transfer_size(encoded_body_size: u64) -> u64 {
        encoded_body_size.saturating_add(Self::HEAD_ALLOWANCE)
    }

    /// The `DOMHighResTimeStamp` members a `PerformanceNavigationTiming` entry
    /// exposes, in the order the spec defines them.
    ///
    /// Not in this table, because they are not timestamps or not network
    /// data: `name` (the final URL), `entryType` ([`JS_ENTRY_TYPE`]),
    /// `initiatorType` (`"navigation"`), `nextHopProtocol`, `type`
    /// (a `NavigationType` string) and `redirectCount` (a number) —
    /// [`Self::redirect_count`] is a `u32` here and must be emitted as a
    /// plain number. `domInteractive`, `domContentLoadedEventStart/End`,
    /// `domComplete` and `loadEventStart/End` are document milestones owned
    /// by `bowser_app::navigation`; a binding appends them after this table.
    pub fn js_numeric_members(&self) -> [(&'static str, f64); 14] {
        [
            ("startTime", Self::START_TIME),
            ("duration", self.duration()),
            ("redirectStart", self.redirect_start()),
            ("redirectEnd", self.redirect_end()),
            ("workerStart", self.worker_start),
            ("fetchStart", self.fetch_start),
            ("domainLookupStart", self.domain_lookup_start),
            ("domainLookupEnd", self.domain_lookup_end),
            ("connectStart", self.connect_start),
            ("connectEnd", self.connect_end),
            ("secureConnectionStart", self.secure_connection_start),
            ("requestStart", self.request_start),
            ("responseStart", self.response_start),
            ("responseEnd", self.response_end),
        ]
    }

    /// `unloadEventStart`/`unloadEventEnd`: not measured — this engine
    /// replaces the document wholesale on navigation rather than running
    /// unload handlers against a live predecessor, so there is no honest
    /// value. Both reported as `0`, which the spec already defines as
    /// "no previous document, or cross-origin".
    pub fn unload_span(&self) -> Span {
        Span::ZERO
    }
}

// ---------------------------------------------------------------------------
// NavigationTimingRecorder
// ---------------------------------------------------------------------------

/// Accumulates navigation timing phases from a caller-supplied clock.
///
/// The recorder holds no `Instant::now()` calls: every setter takes the mark
/// the driver already took. That keeps it testable without sleeping and
/// avoids a second clock read at each boundary (which would add drift between
/// this record and any other measurement of the same navigation).
///
/// Set a boundary by calling the matching method with the `Instant` the phase
/// began or ended; the recorder converts to milliseconds from its start. Only
/// the FIRST call for a phase is kept — a retried or redirected hop that
/// re-reports `response_start` cannot move an already-recorded mark, which
/// matches "the initial hop's phases are the ones reported".
#[derive(Clone, Debug)]
pub struct NavigationTimingRecorder {
    start: Instant,
    fetch_start: Option<Instant>,
    domain_lookup_start: Option<Instant>,
    domain_lookup_end: Option<Instant>,
    connect_start: Option<Instant>,
    connect_end: Option<Instant>,
    secure_connection_start: Option<Instant>,
    request_start: Option<Instant>,
    response_start: Option<Instant>,
    response_end: Option<Instant>,
    connection_kind: ConnectionKind,
    next_hop_protocol: Option<String>,
}

impl NavigationTimingRecorder {
    /// Start a record at `start`, the navigation start every phase is
    /// reported relative to.
    ///
    /// Pass the mark taken when the navigation was initiated, not
    /// `Instant::now()` at construction if those differ: the whole table is
    /// an offset from this instant.
    pub fn new(start: Instant) -> Self {
        Self {
            start,
            fetch_start: None,
            domain_lookup_start: None,
            domain_lookup_end: None,
            connect_start: None,
            connect_end: None,
            secure_connection_start: None,
            request_start: None,
            response_start: None,
            response_end: None,
            connection_kind: ConnectionKind::Fresh,
            next_hop_protocol: None,
        }
    }

    /// The navigation start this record is relative to.
    pub fn start(&self) -> Instant {
        self.start
    }

    /// Convert an absolute mark to milliseconds since the navigation start.
    ///
    /// A mark *before* the start (a driver that recorded a clock an instant
    /// early) saturates to `0` rather than going negative: `Instant` is
    /// monotonic so this cannot arise from `Instant::now()`, but a caller
    /// passing a captured mark from another clock could produce it, and a
    /// negative `DOMHighResTimeStamp` would be nonsense.
    fn offset(&self, mark: Option<Instant>) -> f64 {
        match mark {
            None => 0.0,
            Some(m) => m.saturating_duration_since(self.start).as_secs_f64() * 1000.0,
        }
    }

    /// Record when the fetch was initiated (before DNS, i.e. before the first
    /// dial or pool take).
    pub fn fetch_start(&mut self, at: Instant) {
        Self::set_once(&mut self.fetch_start, at);
    }

    /// Record the start of name resolution. On a reused connection this is
    /// ignored at `finish` time — see [`ConnectionKind`].
    pub fn domain_lookup_start(&mut self, at: Instant) {
        Self::set_once(&mut self.domain_lookup_start, at);
    }

    /// Record the end of name resolution.
    pub fn domain_lookup_end(&mut self, at: Instant) {
        Self::set_once(&mut self.domain_lookup_end, at);
    }

    /// Record the start of TCP connection establishment (including a proxy
    /// tunnel's dial, which is when the socket work begins).
    pub fn connect_start(&mut self, at: Instant) {
        Self::set_once(&mut self.connect_start, at);
    }

    /// Record the end of TCP connection establishment.
    pub fn connect_end(&mut self, at: Instant) {
        Self::set_once(&mut self.connect_end, at);
    }

    /// Record the start of the TLS handshake, which is what
    /// `secureConnectionStart` means. Ignored on a non-`https` final hop.
    pub fn secure_connection_start(&mut self, at: Instant) {
        Self::set_once(&mut self.secure_connection_start, at);
    }

    /// Record when the request head started going out.
    pub fn request_start(&mut self, at: Instant) {
        Self::set_once(&mut self.request_start, at);
    }

    /// Record the first byte of the response head.
    pub fn response_start(&mut self, at: Instant) {
        Self::set_once(&mut self.response_start, at);
    }

    /// Record the last byte of the response body.
    pub fn response_end(&mut self, at: Instant) {
        Self::set_once(&mut self.response_end, at);
    }

    /// Declare how the final hop's connection was obtained. Defaults to
    /// [`ConnectionKind::Fresh`].
    pub fn set_connection_kind(&mut self, kind: ConnectionKind) {
        self.connection_kind = kind;
    }

    /// Declare the ALPN protocol id of the final hop's connection (`"h2"`,
    /// `"http/1.1"`). Overrides the default; a
    /// [`ConnectionKind::Multiplexed`] record reports `"h2"` regardless.
    pub fn set_next_hop_protocol(&mut self, protocol: impl Into<String>) {
        self.next_hop_protocol = Some(protocol.into());
    }

    /// The connection kind reported so far.
    pub fn connection_kind(&self) -> ConnectionKind {
        self.connection_kind
    }

    /// Keep the first mark reported for a phase. A retried or redirected hop
    /// that re-reports a boundary must not move an already-recorded one.
    fn set_once(slot: &mut Option<Instant>, at: Instant) {
        if slot.is_none() {
            *slot = Some(at);
        }
    }

    /// Close the record against the trace the fetch produced.
    ///
    /// The trace supplies the redirect count and the final URL; everything
    /// else comes from the recorded marks, with the resource-timing
    /// connection-reuse rule applied. An empty trace (a `FetchTrace` built by
    /// hand on an error path) is treated as one hop naming the placeholder
    /// URL `about:blank` so the record is still well-formed.
    pub fn finish(&self, trace: &FetchTrace) -> NavigationTiming {
        let hops = trace.hops.len();
        let redirect_count = hops.saturating_sub(1) as u32;
        let final_url =
            trace.hops.last().cloned().unwrap_or_else(|| {
                bowser_url::parse("about:blank", None).expect("about:blank parses")
            });
        let secure = final_url.scheme() == "https";
        let fresh = self.connection_kind.dialed_for_this_fetch();
        let fetch_start = self.offset(self.fetch_start);

        // A reused connection has no attributable resolution or connection
        // phase: the spec collapses both onto fetchStart so the waterfall
        // still shows where the request began.
        let collapse = |recorded: f64| if fresh { recorded } else { fetch_start };

        let domain_lookup_start = collapse(self.offset(self.domain_lookup_start));
        let domain_lookup_end = collapse(self.offset(self.domain_lookup_end));
        let connect_start = collapse(self.offset(self.connect_start));
        let connect_end = collapse(self.offset(self.connect_end));
        let secure_connection_start = if secure {
            collapse(self.offset(self.secure_connection_start))
        } else {
            // Plaintext hop: the spec's "no TLS" value.
            0.0
        };

        let next_hop_protocol = match self.connection_kind {
            ConnectionKind::Multiplexed => MULTIPLEXED_NEXT_HOP_PROTOCOL.to_string(),
            _ => self
                .next_hop_protocol
                .clone()
                .unwrap_or_else(|| DEFAULT_NEXT_HOP_PROTOCOL.to_string()),
        };

        NavigationTiming {
            final_url,
            redirect_count,
            secure,
            next_hop_protocol,
            worker_start: 0.0,
            fetch_start,
            domain_lookup_start,
            domain_lookup_end,
            connect_start,
            connect_end,
            secure_connection_start,
            request_start: self.offset(self.request_start),
            response_start: self.offset(self.response_start),
            response_end: self.offset(self.response_end),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn url(s: &str) -> Url {
        bowser_url::parse(s, None).expect("test URL parses")
    }

    /// A trace of one hop.
    fn one_hop(u: &str) -> FetchTrace {
        FetchTrace { hops: vec![url(u)] }
    }

    /// A trace with `n` hops: `https://a.test/` then `/r1`..`/r{n-1}`.
    fn chain(n: usize) -> FetchTrace {
        let mut hops = vec![url("https://a.test/")];
        for i in 1..n {
            hops.push(url(&format!("https://a.test/r{i}")));
        }
        FetchTrace { hops }
    }

    /// A recorder whose start is `t0`, plus `t0` itself so tests can express
    /// marks as offsets.
    ///
    /// Marks are built with `t0 + Duration::from_millis(..)` rather than a
    /// real clock so every assertion is exact.
    fn recorder_at(t0: Instant, marks: &[(&str, u64)]) -> NavigationTimingRecorder {
        let mut r = NavigationTimingRecorder::new(t0);
        for (phase, ms) in marks {
            let at = t0 + Duration::from_millis(*ms);
            match *phase {
                "fetch" => r.fetch_start(at),
                "dns_start" => r.domain_lookup_start(at),
                "dns_end" => r.domain_lookup_end(at),
                "connect_start" => r.connect_start(at),
                "connect_end" => r.connect_end(at),
                "tls" => r.secure_connection_start(at),
                "request" => r.request_start(at),
                "response_start" => r.response_start(at),
                "response_end" => r.response_end(at),
                other => panic!("unknown phase {other}"),
            }
        }
        r
    }

    /// Every phase of a cold `https` navigation, in order.
    fn full_cold_https(t0: Instant) -> NavigationTimingRecorder {
        recorder_at(
            t0,
            &[
                ("fetch", 1),
                ("dns_start", 2),
                ("dns_end", 12),
                ("connect_start", 12),
                ("connect_end", 40),
                ("tls", 40),
                ("request", 70),
                ("response_start", 90),
                ("response_end", 150),
            ],
        )
    }

    #[test]
    fn span_clamps_order_and_rejects_non_finite() {
        let s = Span::new(30.0, 10.0);
        assert_eq!(
            s,
            Span {
                start: 30.0,
                end: 30.0
            }
        );
        assert_eq!(s.duration(), 0.0);

        // Negative starts saturate at the navigation start.
        let s = Span::new(-5.0, 12.0);
        assert_eq!((s.start, s.end), (0.0, 12.0));
        assert_eq!(s.duration(), 12.0);

        // NaN / infinity collapse to the "not recorded" span.
        assert_eq!(Span::new(f64::NAN, 5.0), Span::ZERO);
        assert_eq!(Span::new(0.0, f64::INFINITY), Span::ZERO);
        assert!(!Span::ZERO.is_recorded());
        assert!(Span::new(0.0, 1.0).is_recorded());
    }

    #[test]
    fn connection_kind_defaults_to_fresh_and_only_fresh_is_dialed() {
        let t0 = Instant::now();
        assert_eq!(
            NavigationTimingRecorder::new(t0).connection_kind(),
            ConnectionKind::Fresh
        );
        assert_eq!(ConnectionKind::default(), ConnectionKind::Fresh);
        assert!(ConnectionKind::Fresh.dialed_for_this_fetch());
        assert!(!ConnectionKind::Pooled.dialed_for_this_fetch());
        assert!(!ConnectionKind::Multiplexed.dialed_for_this_fetch());
    }

    #[test]
    fn unrecorded_phases_report_zero_not_an_estimate() {
        // A driver that poked nothing: every phase is 0, and the record is
        // still well-formed (final URL + redirect count from the trace).
        let t0 = Instant::now();
        let rec = NavigationTimingRecorder::new(t0);
        let nt = rec.finish(&one_hop("https://example.test/x"));

        assert_eq!(nt.final_url, url("https://example.test/x"));
        assert_eq!(nt.redirect_count, 0);
        assert!(nt.secure);
        for (name, value) in nt.js_numeric_members() {
            assert_eq!(value, 0.0, "{name} must be 0 when unrecorded");
        }
        assert_eq!(nt.duration(), 0.0);
    }

    #[test]
    fn cold_https_navigation_reports_every_phase_verbatim() {
        let t0 = Instant::now();
        let nt = full_cold_https(t0).finish(&one_hop("https://example.test/"));

        assert_eq!(nt.fetch_start, 1.0);
        assert_eq!(nt.domain_lookup_start, 2.0);
        assert_eq!(nt.domain_lookup_end, 12.0);
        assert_eq!(nt.connect_start, 12.0);
        assert_eq!(nt.connect_end, 40.0);
        assert_eq!(nt.secure_connection_start, 40.0);
        assert_eq!(nt.request_start, 70.0);
        assert_eq!(nt.response_start, 90.0);
        assert_eq!(nt.response_end, 150.0);

        assert_eq!(nt.next_hop_protocol, DEFAULT_NEXT_HOP_PROTOCOL);
        assert_eq!(nt.worker_start, 0.0);
        assert!(nt.secure);
        assert_eq!(nt.duration(), 150.0);
    }

    #[test]
    fn pooled_connection_collapses_resolution_and_connect_onto_fetch_start() {
        let t0 = Instant::now();
        let mut rec = full_cold_https(t0);
        rec.set_connection_kind(ConnectionKind::Pooled);
        let nt = rec.finish(&one_hop("https://example.test/"));

        assert_eq!(nt.fetch_start, 1.0);
        // Both phases collapse to fetchStart, per the reuse rule.
        assert_eq!(nt.domain_lookup_start, 1.0);
        assert_eq!(nt.domain_lookup_end, 1.0);
        assert_eq!(nt.connect_start, 1.0);
        assert_eq!(nt.connect_end, 1.0);
        assert_eq!(nt.secure_connection_start, 1.0);
        // The request/response phases are still this fetch's own.
        assert_eq!(nt.request_start, 70.0);
        assert_eq!(nt.response_end, 150.0);
    }

    #[test]
    fn multiplexed_stream_forces_h2_and_collapses_connection_phases() {
        let t0 = Instant::now();
        let mut rec = full_cold_https(t0);
        rec.set_connection_kind(ConnectionKind::Multiplexed);
        // A driver that misreports the protocol must not win: the session's
        // ALPN negotiation happened on an earlier fetch.
        rec.set_next_hop_protocol("http/1.1");
        let nt = rec.finish(&one_hop("https://example.test/"));

        assert_eq!(nt.next_hop_protocol, MULTIPLEXED_NEXT_HOP_PROTOCOL);
        assert_eq!(nt.connect_start, 1.0);
        assert_eq!(nt.connect_end, 1.0);
    }

    #[test]
    fn plaintext_hop_reports_no_secure_connection_start() {
        let t0 = Instant::now();
        // The driver reports TLS marks anyway (a redirect chain that started
        // on https and ended on http, or a sloppy caller): plaintext wins.
        let rec = full_cold_https(t0);
        let nt = rec.finish(&one_hop("http://example.test/"));

        assert!(!nt.secure);
        assert_eq!(nt.secure_connection_start, 0.0);
        // Everything else is unchanged.
        assert_eq!(nt.connect_end, 40.0);
    }

    #[test]
    fn redirect_count_comes_from_the_trace_and_gates_the_redirect_section() {
        let t0 = Instant::now();

        // No redirects: the redirect section is 0 even though request_start
        // was recorded.
        let nt = full_cold_https(t0).finish(&one_hop("https://a.test/"));
        assert_eq!(nt.redirect_count, 0);
        assert_eq!(nt.redirect_start(), 0.0);
        assert_eq!(nt.redirect_end(), 0.0);

        // Three hops = two redirects: the section opens at requestStart and
        // closes at responseEnd (coalesced — the trace cannot date hops).
        let nt = full_cold_https(t0).finish(&chain(3));
        assert_eq!(nt.redirect_count, 2);
        assert_eq!(nt.redirect_start(), 70.0);
        assert_eq!(nt.redirect_end(), 150.0);
        assert_eq!(nt.final_url, url("https://a.test/r2"));
    }

    #[test]
    fn trace_contributes_final_url_and_secure_flag() {
        let t0 = Instant::now();
        let rec = NavigationTimingRecorder::new(t0);

        // A chain that ends on https is secure even if it started on http.
        let trace = FetchTrace {
            hops: vec![url("http://a.test/"), url("https://a.test/")],
        };
        let nt = rec.finish(&trace);
        assert!(nt.secure);
        assert_eq!(nt.final_url, url("https://a.test/"));
        assert_eq!(nt.redirect_count, 1);

        // ...and the reverse is not.
        let trace = FetchTrace {
            hops: vec![url("https://a.test/"), url("http://b.test/")],
        };
        let nt = rec.finish(&trace);
        assert!(!nt.secure);
        assert_eq!(nt.final_url, url("http://b.test/"));
    }

    #[test]
    fn first_reported_mark_wins_for_each_phase() {
        // A retried/redirected hop re-reporting a phase must not move the
        // recorded mark: the reported phase is the initial hop's.
        let t0 = Instant::now();
        let mut rec = NavigationTimingRecorder::new(t0);
        rec.response_start(t0 + Duration::from_millis(90));
        rec.response_start(t0 + Duration::from_millis(120));
        rec.response_end(t0 + Duration::from_millis(150));
        rec.response_end(t0 + Duration::from_millis(999));

        let nt = rec.finish(&one_hop("https://a.test/"));
        assert_eq!(nt.response_start, 90.0);
        assert_eq!(nt.response_end, 150.0);
    }

    #[test]
    fn marks_before_the_navigation_start_saturate_to_zero() {
        // `Instant` is monotonic, so this needs a mark captured from an
        // earlier clock; it must still not produce a negative timestamp.
        let t0 = Instant::now();
        let mut rec = NavigationTimingRecorder::new(t0 + Duration::from_millis(50));
        rec.fetch_start(t0);
        let nt = rec.finish(&one_hop("https://a.test/"));
        assert_eq!(nt.fetch_start, 0.0);
    }

    #[test]
    fn js_numeric_members_are_ordered_complete_and_consistent() {
        let t0 = Instant::now();
        let nt = full_cold_https(t0).finish(&chain(2));
        let members = nt.js_numeric_members();

        let names: Vec<&str> = members.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            vec![
                "startTime",
                "duration",
                "redirectStart",
                "redirectEnd",
                "workerStart",
                "fetchStart",
                "domainLookupStart",
                "domainLookupEnd",
                "connectStart",
                "connectEnd",
                "secureConnectionStart",
                "requestStart",
                "responseStart",
                "responseEnd",
            ]
        );

        // Every value is a finite, non-negative DOMHighResTimeStamp.
        for (name, value) in members {
            assert!(value.is_finite(), "{name} is not finite");
            assert!(value >= 0.0, "{name} is negative: {value}");
        }

        // The table agrees with the individual accessors.
        let by = |n: &str| members.iter().find(|(k, _)| *k == n).unwrap().1;
        assert_eq!(by("duration"), nt.duration());
        assert_eq!(by("redirectStart"), nt.redirect_start());
        assert_eq!(by("redirectEnd"), nt.redirect_end());
        assert_eq!(by("responseEnd"), nt.response_end);
    }

    #[test]
    fn phases_are_monotonic_for_a_well_behaved_driver() {
        // Not enforced by the type (a driver may legitimately report only some
        // phases), but a full cold navigation must read as a waterfall. The
        // phases are named explicitly rather than read off the JS member table:
        // that table is in spec order, where `duration` (the total) comes second
        // and the redirect section is coalesced to 0 for a single hop, so a
        // positional check over it would be checking the wrong thing.
        let t0 = Instant::now();
        let nt = full_cold_https(t0).finish(&one_hop("https://a.test/"));

        let waterfall = [
            ("fetchStart", nt.fetch_start),
            ("domainLookupStart", nt.domain_lookup_start),
            ("domainLookupEnd", nt.domain_lookup_end),
            ("connectStart", nt.connect_start),
            ("connectEnd", nt.connect_end),
            ("secureConnectionStart", nt.secure_connection_start),
            ("requestStart", nt.request_start),
            ("responseStart", nt.response_start),
            ("responseEnd", nt.response_end),
        ];
        for pair in waterfall.windows(2) {
            let ((a_name, a), (b_name, b)) = (pair[0], pair[1]);
            assert!(b >= a, "{b_name} ({b}) before {a_name} ({a})");
        }
        // `duration` is the total, so it equals the last phase.
        assert_eq!(nt.duration(), nt.response_end);
    }

    #[test]
    fn transfer_size_adds_a_head_allowance_and_saturates() {
        assert_eq!(NavigationTiming::transfer_size(0), 300);
        assert_eq!(NavigationTiming::transfer_size(1024), 1324);
        assert_eq!(
            NavigationTiming::transfer_size(u64::MAX),
            u64::MAX,
            "saturation, not overflow"
        );
    }

    #[test]
    fn unload_span_is_always_unmeasured() {
        let t0 = Instant::now();
        let nt = full_cold_https(t0).finish(&chain(3));
        assert_eq!(nt.unload_span(), Span::ZERO);
    }
}
