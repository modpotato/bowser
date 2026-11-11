//! Embedder-side session-history glue for `popstate`.
//!
//! The page's `history` object is a stub owned by `bowser_js`
//! (`bindings_storage.rs`): it keeps a per-context entry list of
//! `(url, state_json)` and applies `pushState`/`replaceState`/`back`/`go`
//! immediately. The tab keeps its own [`SessionHistory`], which owns the
//! entries a real navigation commits. The two must not drift, and a
//! traversal must surface to the page as a `popstate` event — but the JS
//! crate cannot reach the tab and the tab cannot reach the JS crate's
//! thread-local, so the seam is a queue: the JS side records what it did,
//! the embedder drains it after the script task and converges the mirror.
//!
//! # What converges, and what does not
//!
//! [`SessionHistory`] entries are bare [`Url`]s — there is no per-entry
//! `state` slot. The mirror therefore tracks **URLs and the index only**;
//! `history.state` stays authoritative in the JS stub. That is enough for
//! [`PopstateDispatch`] because each queued op carries the serialized state
//! the page must see, so no state has to be stored here.
//!
//! Known divergences, both deliberate and both reported rather than papered
//! over:
//!
//! * **Cap.** The JS stub bounds itself at `MAX_HISTORY` (50) entries and
//!   drops the oldest, shifting its index. [`SessionHistory`] is an
//!   unbounded `Vec<Url>` with no way to remove an entry, so a tab that
//!   pushes past 50 diverges. Converging needs a `SessionHistory` change
//!   (see "What `tab.rs` would need" below).
//! * **Clamping.** Traversal clamps against each side's own length, so once
//!   the two lengths differ the clamped targets can differ too.
//!
//! # What `tab.rs` would need
//!
//! Converging further than URLs and the index needs three additions to
//! [`SessionHistory`], none of which exist today (its fields are private and
//! its API is `push`/`replace`/`back`/`forward` only):
//!
//! 1. `pub fn set_index(&mut self, index: usize)` (clamped) — turns a
//!    traversal into one assignment instead of `|delta|` steps. Cosmetic:
//!    [`apply_delta`] is already correct without it.
//! 2. `pub fn truncate_front(&mut self, n: usize)` plus a `MAX_ENTRIES`
//!    const — required to mirror the JS stub's 50-entry cap. Without it a
//!    long-lived tab drifts from the page's own `history.length`.
//! 3. `pub fn set_state(&mut self, index: usize, state_json: Option<String>)`
//!    — only if the tab ever needs `history.state` without asking the JS
//!    side. Not needed today: every [`PopstateDispatch`] carries the state.
//!
//! Until then the mirror is honest about the cap: it tracks every entry the
//! tab has and lets [`PopstateDispatch`] carry the state the page must see.
//!
//! # Wiring
//!
//! The embedder drains after each script task that could have touched
//! history, then forwards the records whose [`PopstateDispatch::fires_popstate`]
//! is true to the page's `popstate` listeners (that dispatch is the window
//! worker's job, not this module's).
//!
//! ```ignore
//! // in `impl Tab` (tab.rs)
//! pub fn drain_pending_popstate(
//!     &mut self,
//!     pending: &mut Vec<PendingHistoryOp>,
//! ) -> Vec<PopstateDispatch> {
//!     crate::tab_history::drain_pending_popstate(pending, &mut self.history)
//! }
//! ```
//!
//! Awaiting app integration: `lib.rs` declares `pub mod tab_history;`, but
//! nothing calls the drain yet — the call site in `tab.rs` lands with the
//! queue wiring, so these items stay unreachable from the browser binary
//! until then.
#![allow(dead_code)]

use bowser_url::Url;

use crate::tab::SessionHistory;

/// Which history mutation a queued op represents.
///
/// The kind decides whether the page sees a `popstate`: per HTML, only a
/// traversal fires it — `pushState`/`replaceState` deliberately do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryOpKind {
    /// `history.pushState(...)`: append an entry, dropping forward entries.
    Push,
    /// `history.replaceState(...)`: rewrite the current entry in place.
    Replace,
    /// `history.back()` / `history.forward()` / `history.go(n)`: move the
    /// current index.
    Traverse,
}

/// One history mutation the JS side already applied to its stub, queued for
/// the tab mirror to converge onto.
///
/// `url` is the entry URL the JS side resolved and serialized (absolute); a
/// `None` URL means `pushState`/`replaceState` was called without one, which
/// keeps the current entry's URL. `state_json` is `history.state` serialized
/// at call time, `None` when the value serializes to nothing (a top-level
/// `undefined`, function or symbol) and reads back as `null`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingHistoryOp {
    /// A queued `pushState`.
    Push {
        /// Resolved entry URL, or `None` to keep the current entry's URL.
        url: Option<String>,
        /// Serialized `history.state` for the new entry.
        state_json: Option<String>,
    },
    /// A queued `replaceState`.
    Replace {
        /// Resolved entry URL, or `None` to keep the current entry's URL.
        url: Option<String>,
        /// Serialized `history.state` for the rewritten entry.
        state_json: Option<String>,
    },
    /// A queued traversal. `delta` is the signed step (`back` is `-1`,
    /// `forward` is `+1`, `go(n)` is `n`); it is clamped on apply.
    Traverse {
        /// Signed step: negative goes older, positive goes newer.
        delta: i32,
        /// Serialized `history.state` of the entry the page lands on.
        state_json: Option<String>,
    },
}

impl PendingHistoryOp {
    /// A queued `pushState`.
    pub fn push(url: Option<String>, state_json: Option<String>) -> Self {
        PendingHistoryOp::Push { url, state_json }
    }

    /// A queued `replaceState`.
    pub fn replace(url: Option<String>, state_json: Option<String>) -> Self {
        PendingHistoryOp::Replace { url, state_json }
    }

    /// A queued traversal of `delta` entries.
    pub fn traverse(delta: i32, state_json: Option<String>) -> Self {
        PendingHistoryOp::Traverse { delta, state_json }
    }

    /// Which mutation this op is.
    pub fn kind(&self) -> HistoryOpKind {
        match self {
            PendingHistoryOp::Push { .. } => HistoryOpKind::Push,
            PendingHistoryOp::Replace { .. } => HistoryOpKind::Replace,
            PendingHistoryOp::Traverse { .. } => HistoryOpKind::Traverse,
        }
    }

    /// The serialized `history.state` the page should observe.
    pub fn state_json(&self) -> Option<&str> {
        match self {
            PendingHistoryOp::Push { state_json, .. }
            | PendingHistoryOp::Replace { state_json, .. }
            | PendingHistoryOp::Traverse { state_json, .. } => state_json.as_deref(),
        }
    }
}

/// One event record for the window worker to forward to the page.
///
/// Produced in queue order, one per drained op. `state_json` is the state the
/// page's `popstate` handler must see as `event.state`; `index_changed` reports
/// whether the mirror's current index actually moved (a traversal clamped at
/// an edge moves nothing and fires nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopstateDispatch {
    /// Serialized `history.state` for the entry the page is now on.
    pub state_json: Option<String>,
    /// Whether the mirror's current index moved as a result of the op.
    pub index_changed: bool,
    /// Which mutation produced this record. [`HistoryOpKind::Push`] and
    /// [`HistoryOpKind::Replace`] never fire `popstate`; they are recorded
    /// because the page's `location`/`history.state` view still needs
    /// re-syncing.
    pub kind: HistoryOpKind,
}

impl PopstateDispatch {
    /// Whether this record is one the page must observe as a `popstate`
    /// event: a traversal that actually moved.
    pub fn fires_popstate(&self) -> bool {
        self.kind == HistoryOpKind::Traverse && self.index_changed
    }
}

/// Drain the JS side's queued history mutations into `history`, returning one
/// [`PopstateDispatch`] per op in queue order.
///
/// The queue is emptied (`std::mem::take`), so a caller that drains every
/// script task keeps it bounded. Convergence uses only [`SessionHistory`]'s
/// public API: `push` for `pushState` (it already truncates forward entries),
/// `replace` at the current index for `replaceState`, and `back`/`forward`
/// steps for a traversal, which clamp at the edges exactly as the JS stub does.
pub fn drain_pending_popstate(
    pending: &mut Vec<PendingHistoryOp>,
    history: &mut SessionHistory,
) -> Vec<PopstateDispatch> {
    let ops = std::mem::take(pending);
    let mut out = Vec::with_capacity(ops.len());
    for op in &ops {
        let moved = match op {
            PendingHistoryOp::Push { url, .. } => apply_push(history, url.as_deref()),
            PendingHistoryOp::Replace { url, .. } => apply_replace(history, url.as_deref()),
            PendingHistoryOp::Traverse { delta, .. } => apply_delta(history, *delta),
        };
        out.push(PopstateDispatch {
            state_json: op.state_json().map(str::to_owned),
            index_changed: moved,
            kind: op.kind(),
        });
    }
    out
}

/// Apply a `pushState` to the mirror: truncate forward entries, append, and
/// make the new entry current. Returns whether the current index moved.
///
/// A `None` URL keeps the current entry's URL, per the spec's "no URL
/// argument" case. With an empty mirror there is no current entry to repeat,
/// so the entry list is left alone and the op reports `index_changed: false`:
/// a loaded document always has one history entry, so that only happens if
/// the embedder drained before the first commit.
pub fn apply_push(history: &mut SessionHistory, url: Option<&str>) -> bool {
    let before = history.index();
    let Some(entry_url) = resolve_entry_url(history, url) else {
        return false;
    };
    history.push(entry_url);
    index_changed(before, history.index())
}

/// Apply a `replaceState` to the mirror: rewrite the current entry in place.
/// Returns whether the current index moved — always `false`, since a replace
/// never moves it. The URL changed, so the page's `location` view still needs
/// re-syncing from the entry.
pub fn apply_replace(history: &mut SessionHistory, url: Option<&str>) -> bool {
    let index = history.index();
    if history.entry(index).is_none() {
        return false;
    }
    let Some(entry_url) = resolve_entry_url(history, url) else {
        return false;
    };
    history.replace(index, entry_url);
    false
}

/// Move the mirror's current index by `delta`, clamped to the available
/// entries. Returns whether the index moved.
///
/// [`SessionHistory`] has no `set_index`, so the target from
/// [`next_index_for_delta`] is reached by single steps; each step is itself
/// edge-safe, so a clamped `delta` costs `|delta|` cheap index updates and
/// can never overshoot.
pub fn apply_delta(history: &mut SessionHistory, delta: i32) -> bool {
    let before = history.index();
    let target = next_index_for_delta(before, delta, history.len());
    while history.index() > target && history.back().is_some() {}
    while history.index() < target && history.forward().is_some() {}
    index_changed(before, history.index())
}

/// The index a traversal of `delta` entries lands on, clamped to
/// `0..len`.
///
/// An empty history has no entry to land on, so it yields `0` (the index of a
/// history with nothing committed). `delta` is widened to `i64` first, so
/// `i32::MIN` saturates instead of wrapping.
pub fn next_index_for_delta(current: usize, delta: i32, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let target = current as i64 + delta as i64;
    target.clamp(0, len as i64 - 1) as usize
}

/// Whether a traversal from `current` to `next` moved the current index.
pub fn index_changed(current: usize, next: usize) -> bool {
    current != next
}

/// Resolve an op's entry URL against the mirror: an explicit URL is parsed
/// (relative forms resolve against the current entry, though the JS side
/// always sends an absolute serialization), and a missing one repeats the
/// current entry's URL. `None` when the string does not parse or the mirror is
/// empty — the op is then skipped rather than corrupting the entry list.
fn resolve_entry_url(history: &SessionHistory, url: Option<&str>) -> Option<Url> {
    match url {
        Some(s) => bowser_url::parse(s, history.current()).ok(),
        None => history.current().cloned(),
    }
}

/// Convert one queued JS-side op into the embedder's mirror enum.
/// [`JsHistoryOp`] ([`bowser_js::JsHistoryOp`]) and [`PendingHistoryOp`]
/// carry the same fields; this is the mechanical bridge the window worker
/// wraps around [`bowser_js::take_pending_history_ops`] before converging
/// the tab's [`SessionHistory`].
impl From<bowser_js::JsHistoryOp> for PendingHistoryOp {
    fn from(op: bowser_js::JsHistoryOp) -> Self {
        match op {
            bowser_js::JsHistoryOp::Push { url, state_json } => {
                PendingHistoryOp::Push { url, state_json }
            }
            bowser_js::JsHistoryOp::Replace { url, state_json } => {
                PendingHistoryOp::Replace { url, state_json }
            }
            bowser_js::JsHistoryOp::Traverse { delta, state_json } => {
                PendingHistoryOp::Traverse { delta, state_json }
            }
        }
    }
}

/// Drain the JS stub's queued mutations for `ctx` into `pending`, converting
/// them through [`From`]. The window worker calls this before
/// [`drain_pending_popstate`]: the JS side records ops at native-call time
/// (inside `pushState`/`back()`), while the mirror apply + `popstate`
/// dispatch belong to the pump, after the script task ends.
pub fn collect_pending_history_ops(ctx: u32, pending: &mut Vec<PendingHistoryOp>) {
    for op in bowser_js::take_pending_history_ops(ctx) {
        pending.push(op.into());
    }
}

/// Quote a JSON document for embedding inside a JS string literal: wrap
/// in double quotes and escape `"`, `\`, and control characters using
/// JSON's own escapes (the state documents handled here come from the
/// engine's JSON serializer, but a quoting pass is cheaper than trusting
/// that and one `"` short-circuits a dispatch's payload). Line/paragraph
/// separators (U+2028/U+2029) escape too: the engine's string lexer
/// rejects them inside a literal, and the engine serializer leaves them
/// unescaped in its output.
pub fn js_quoted(json: &str) -> String {
    // Fast path: nothing to escape (the common case — small state
    // documents of plain ASCII keys).
    if !json
        .as_bytes()
        .iter()
        .any(|&b| b == b'"' || b == b'\\' || b < 0x20)
        && !json.contains('\u{2028}')
        && !json.contains('\u{2029}')
    {
        return format!("\"{json}\"");
    }
    let mut out = String::with_capacity(json.len() + 2);
    out.push('"');
    for ch in json.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                // JSON only defines \uXXXX for the remaining controls.
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(path: &str) -> Url {
        bowser_url::parse(&format!("http://example.com{path}"), None).expect("test url")
    }

    fn href(path: &str) -> Option<String> {
        Some(url(path).serialize())
    }

    fn history(paths: &[&str]) -> SessionHistory {
        let mut h = SessionHistory::new();
        for p in paths {
            h.push(url(p));
        }
        h
    }

    #[test]
    fn empty_pending_queue_is_a_noop() {
        let mut pending = Vec::new();
        let mut h = history(&["/a", "/b"]);
        let out = drain_pending_popstate(&mut pending, &mut h);
        assert!(out.is_empty());
        assert_eq!(h.len(), 2);
        assert_eq!(h.index(), 1);
        assert_eq!(h.current().map(Url::path), Some("/b"));

        // An empty mirror stays empty.
        let mut empty = SessionHistory::new();
        assert!(drain_pending_popstate(&mut pending, &mut empty).is_empty());
        assert!(empty.is_empty());
    }

    #[test]
    fn push_appends_entry_and_records_dispatch() {
        let mut h = history(&["/a"]);
        let mut pending = vec![PendingHistoryOp::push(href("/b"), Some("{\"n\":1}".into()))];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 2);
        assert_eq!(h.index(), 1);
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));
        assert_eq!(
            out,
            vec![PopstateDispatch {
                state_json: Some("{\"n\":1}".into()),
                index_changed: true,
                kind: HistoryOpKind::Push,
            }]
        );
        assert!(!out[0].fires_popstate(), "pushState never fires popstate");
        assert!(pending.is_empty(), "drain empties the queue");
    }

    #[test]
    fn push_truncates_forward_entries() {
        let mut h = history(&["/a", "/b", "/c"]);
        assert_eq!(h.back().map(Url::path), Some("/b"));
        let mut pending = vec![PendingHistoryOp::push(href("/d"), None)];
        drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(
            h.len(),
            3,
            "truncate at index+1 keeps /a,/b, then appends /d"
        );
        assert_eq!(h.index(), 2);
        assert_eq!(h.entry(2).map(Url::path), Some("/d"));
        assert_eq!(h.entry(0).map(Url::path), Some("/a"));
        assert_eq!(h.entry(1).map(Url::path), Some("/b"), "/c was truncated");
        assert!(!h.can_go_forward());
    }

    #[test]
    fn replace_updates_current_entry_in_place() {
        let mut h = history(&["/a", "/b"]);
        let mut pending = vec![PendingHistoryOp::replace(href("/b2"), Some("null".into()))];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 2, "replace never grows the list");
        assert_eq!(h.index(), 1, "replace never moves the index");
        assert_eq!(h.entry(0).map(Url::path), Some("/a"));
        assert_eq!(h.entry(1).map(Url::path), Some("/b2"));
        assert_eq!(out.len(), 1);
        assert!(!out[0].index_changed);
        assert_eq!(out[0].kind, HistoryOpKind::Replace);
        assert_eq!(out[0].state_json.as_deref(), Some("null"));
        assert!(!out[0].fires_popstate());
    }

    #[test]
    fn push_and_replace_without_a_url_keep_the_current_entry_url() {
        let mut h = history(&["/a", "/b"]);
        let mut pending = vec![
            PendingHistoryOp::push(None, Some("1".into())),
            PendingHistoryOp::replace(None, Some("2".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 3);
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));
        assert_eq!(h.entry(2).map(Url::path), Some("/b"));
        assert_eq!(out.len(), 2);

        // An empty mirror has no current entry to repeat: the op is skipped.
        let mut empty = SessionHistory::new();
        let mut pending = vec![PendingHistoryOp::push(None, None)];
        let out = drain_pending_popstate(&mut pending, &mut empty);
        assert!(empty.is_empty());
        assert!(!out[0].index_changed);

        // An unparseable URL is skipped instead of corrupting the list.
        let mut h = history(&["/a"]);
        let mut pending = vec![PendingHistoryOp::push(Some("http://".into()), None)];
        let out = drain_pending_popstate(&mut pending, &mut h);
        assert_eq!(h.len(), 1);
        assert!(!out[0].index_changed);
    }

    #[test]
    fn duplicate_state_pushes_stay_distinct_entries() {
        let mut h = history(&["/a"]);
        let state = Some("{\"same\":true}".to_owned());
        let mut pending = vec![
            PendingHistoryOp::push(href("/a"), state.clone()),
            PendingHistoryOp::push(href("/a"), state.clone()),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 3, "same URL and state still appends");
        assert_eq!(h.index(), 2);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|d| d.state_json == state));
        assert_eq!(h.entry(1), h.entry(2), "entries compare by URL, not state");
    }

    #[test]
    fn traverse_moves_the_index_and_fires_popstate() {
        let mut h = history(&["/a", "/b", "/c"]);
        let mut pending = vec![
            PendingHistoryOp::traverse(-1, Some("\"b\"".into())),
            PendingHistoryOp::traverse(-1, Some("\"a\"".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.index(), 0);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|d| d.fires_popstate()));
        assert_eq!(out[1].state_json.as_deref(), Some("\"a\""));
    }

    #[test]
    fn traverse_clamps_at_both_edges() {
        let mut h = history(&["/a", "/b", "/c"]);
        let mut pending = vec![
            PendingHistoryOp::traverse(9, Some("newest".into())),
            PendingHistoryOp::traverse(9, Some("still-newest".into())),
            PendingHistoryOp::traverse(-9, Some("oldest".into())),
            PendingHistoryOp::traverse(i32::MIN, Some("still-oldest".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 3, "a clamped traversal never drops entries");
        assert_eq!(h.index(), 0);
        assert_eq!(
            out.iter().map(|d| d.index_changed).collect::<Vec<_>>(),
            vec![false, false, true, false]
        );
        assert_eq!(
            out.iter().map(|d| d.fires_popstate()).collect::<Vec<_>>(),
            vec![false, false, true, false],
            "a traversal that moves nothing fires nothing"
        );

        // Empty history: a traversal is a no-op, not a panic.
        let mut empty = SessionHistory::new();
        let mut pending = vec![PendingHistoryOp::traverse(3, None)];
        let out = drain_pending_popstate(&mut pending, &mut empty);
        assert!(empty.is_empty());
        assert!(!out[0].index_changed);
    }

    #[test]
    fn next_index_for_delta_clamps() {
        assert_eq!(next_index_for_delta(2, 0, 3), 2);
        assert_eq!(next_index_for_delta(0, 1, 3), 1);
        assert_eq!(next_index_for_delta(2, 1, 3), 2, "newest edge");
        assert_eq!(next_index_for_delta(0, -1, 3), 0, "oldest edge");
        assert_eq!(next_index_for_delta(1, -5, 3), 0);
        assert_eq!(next_index_for_delta(1, 5, 3), 2);
        assert_eq!(next_index_for_delta(0, i32::MAX, 3), 2);
        assert_eq!(next_index_for_delta(2, i32::MIN, 3), 0);
        assert_eq!(next_index_for_delta(0, 1, 0), 0, "empty history");
        assert_eq!(next_index_for_delta(7, -1, 1), 0, "len 1 has one target");

        assert!(!index_changed(2, 2));
        assert!(index_changed(2, 1));
    }

    #[test]
    fn drain_preserves_queue_order() {
        let mut h = history(&["/a"]);
        let mut pending = vec![
            PendingHistoryOp::push(href("/b"), Some("1".into())),
            PendingHistoryOp::traverse(-1, Some("0".into())),
            PendingHistoryOp::replace(href("/a2"), Some("2".into())),
            PendingHistoryOp::traverse(1, Some("3".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(
            out.iter().map(|d| d.kind).collect::<Vec<_>>(),
            vec![
                HistoryOpKind::Push,
                HistoryOpKind::Traverse,
                HistoryOpKind::Replace,
                HistoryOpKind::Traverse,
            ]
        );
        assert_eq!(
            out.iter()
                .map(|d| d.state_json.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("1"), Some("0"), Some("2"), Some("3")]
        );
        // Order matters: the traversal saw /b before the replace rewrote /a.
        assert_eq!(h.len(), 2);
        assert_eq!(h.entry(0).map(Url::path), Some("/a2"));
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));
        assert_eq!(h.index(), 1);
    }

    #[test]
    fn drain_ordering_fires_popstate_only_for_moved_traversals() {
        let mut h = history(&["/a"]);
        let mut pending = vec![
            PendingHistoryOp::push(href("/b"), Some("\"b\"".into())),
            PendingHistoryOp::traverse(-1, Some("\"a\"".into())),
            PendingHistoryOp::traverse(1, Some("\"b\"".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(h.len(), 2);
        assert_eq!(h.index(), 1);
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));
        assert_eq!(
            out.iter().map(|d| d.kind).collect::<Vec<_>>(),
            vec![
                HistoryOpKind::Push,
                HistoryOpKind::Traverse,
                HistoryOpKind::Traverse,
            ]
        );
        assert_eq!(
            out.iter().map(|d| d.index_changed).collect::<Vec<_>>(),
            vec![true, true, true]
        );
        assert_eq!(
            out.iter().map(|d| d.fires_popstate()).collect::<Vec<_>>(),
            vec![false, true, true],
            "pushState re-syncs silently; both traversals moved, so both fire"
        );
    }

    #[test]
    fn traversal_from_oldest_clamps_and_does_not_fire() {
        let mut h = history(&["/a", "/b", "/c"]);
        assert_eq!(h.back().map(Url::path), Some("/b"));
        assert_eq!(h.back().map(Url::path), Some("/a"));
        assert_eq!(h.index(), 0);

        let mut pending = vec![PendingHistoryOp::traverse(-5, Some("\"a\"".into()))];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(out.len(), 1);
        assert!(!out[0].index_changed, "-5 from index 0 clamps to 0");
        assert!(!out[0].fires_popstate());
        assert_eq!(h.len(), 3, "a clamped traversal never drops entries");
        assert_eq!(h.index(), 0);
    }

    #[test]
    fn apply_push_without_a_url_repeats_the_current_entry() {
        let mut h = history(&["/a", "/b"]);
        assert!(apply_push(&mut h, None), "appending past the end moves");
        assert_eq!(h.len(), 3);
        assert_eq!(h.index(), 2);
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));
        assert_eq!(
            h.entry(2).map(Url::path),
            Some("/b"),
            "None URL repeats the current entry, not the newest"
        );
    }

    #[test]
    fn apply_push_on_an_empty_mirror_does_not_move() {
        // Without a current entry there is no URL to repeat, so nothing is
        // appended and the index cannot move.
        let mut empty = SessionHistory::new();
        assert!(!apply_push(&mut empty, None));
        assert!(empty.is_empty());

        // An explicit URL does append, but the index was already 0, so the
        // record still reports "did not move" (no popstate on push anyway).
        let mut fresh = SessionHistory::new();
        assert!(!apply_push(&mut fresh, href("/a").as_deref()));
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh.index(), 0);
    }

    #[test]
    fn apply_replace_rewrites_the_url_at_the_current_index_only() {
        let mut h = history(&["/a", "/b", "/c"]);
        assert_eq!(h.index(), 2);
        assert!(!apply_replace(&mut h, href("/c2").as_deref()));
        assert_eq!(h.len(), 3);
        assert_eq!(h.index(), 2);
        assert_eq!(h.entry(2).map(Url::path), Some("/c2"));
        assert_eq!(h.entry(0).map(Url::path), Some("/a"));
        assert_eq!(h.entry(1).map(Url::path), Some("/b"));

        // Rewriting while the index is not at the newest entry leaves the
        // forward entries alone.
        assert_eq!(h.back().map(Url::path), Some("/b"));
        assert!(!apply_replace(&mut h, href("/b2").as_deref()));
        assert_eq!(h.index(), 1);
        assert_eq!(h.entry(1).map(Url::path), Some("/b2"));
        assert_eq!(h.entry(2).map(Url::path), Some("/c2"));
        assert!(h.can_go_forward());
    }

    #[test]
    fn apply_delta_steps_and_clamps() {
        let mut h = history(&["/a", "/b", "/c", "/d"]);
        assert_eq!(h.index(), 3, "a fresh push leaves the newest entry current");
        assert!(!apply_delta(&mut h, 2), "already at the newest entry");
        assert_eq!(h.index(), 3);
        assert!(apply_delta(&mut h, -3));
        assert_eq!(h.index(), 0);
        assert!(!apply_delta(&mut h, -1), "already at the oldest entry");
        assert!(!apply_delta(&mut h, 0));
        assert!(apply_delta(&mut h, 2));
        assert_eq!(h.index(), 2);
        assert_eq!(h.len(), 4, "traversal never mutates the entry list");
    }

    #[test]
    fn mirror_tracks_every_entry_past_the_js_stub_cap() {
        // PINNED DIVERGENCE: `bowser_js::bindings_storage` caps its stub at
        // MAX_HISTORY = 50 entries and drops the oldest, while
        // `SessionHistory` is unbounded. The mirror must not silently copy
        // the cap — it reports every entry the tab really has, and the
        // module docs explain why converging the two needs a
        // `SessionHistory::truncate_front`. If this assertion ever fails,
        // the cap was adopted here and the docs above must change too.
        let mut h = SessionHistory::new();
        let mut pending: Vec<PendingHistoryOp> = (0..52)
            .map(|i| PendingHistoryOp::push(href(&format!("/p{i}")), Some(format!("{i}"))))
            .collect();
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(out.len(), 52);
        assert_eq!(h.len(), 52, "mirror is honest: 52 pushes keep 52 entries");
        assert_eq!(h.index(), 51);
        assert_eq!(h.entry(0).map(Url::path), Some("/p0"));
        assert_eq!(h.entry(51).map(Url::path), Some("/p51"));
        assert!(out.iter().all(|d| !d.fires_popstate()));
    }

    #[test]
    fn dispatch_carries_the_op_state_json_verbatim() {
        let payload = Some("{\"a\":[1,2],\"b\":null}".to_owned());
        assert_eq!(
            PendingHistoryOp::push(None, payload.clone()).state_json(),
            payload.as_deref()
        );
        let mut h = history(&["/a", "/b"]);
        let mut pending = vec![
            PendingHistoryOp::push(href("/c"), payload.clone()),
            PendingHistoryOp::replace(href("/c2"), None),
            PendingHistoryOp::traverse(-1, Some("null".into())),
        ];
        let out = drain_pending_popstate(&mut pending, &mut h);

        assert_eq!(out[0].state_json, payload, "state text is not rewritten");
        assert_eq!(out[1].state_json, None, "unserializable state stays None");
        assert_eq!(out[2].state_json.as_deref(), Some("null"));
        assert_eq!(out[2].kind, HistoryOpKind::Traverse);
    }

    #[test]
    fn js_quoted_escapes_for_string_embedding() {
        // Plain ASCII document without quotes or backslashes: fast
        // path, only the wrapping quotes are added.
        assert_eq!(js_quoted("{n:1}"), r#""{n:1}""#);
        // Inner quotes escape.
        assert_eq!(js_quoted(r#"{"n":1}"#), r#""{\"n\":1}""#);
        // A backslash already in the JSON text (an escape sequence)
        // escapes again, so the literal round-trips.
        assert_eq!(js_quoted(r#"{"s":"x\ny"}"#), r#""{\"s\":\"x\\ny\"}""#);
        // Raw control characters escape: \uXXXX, plus the \b/\f/\t/\n
        // short forms.
        assert_eq!(js_quoted("a\u{1}b"), r#""a\u0001b""#);
        assert_eq!(js_quoted("a\u{8}b"), r#""a\bb""#);
        assert_eq!(js_quoted("a\u{c}b"), r#""a\fb""#);
        assert_eq!(js_quoted("a\tb"), r#""a\tb""#);
        assert_eq!(js_quoted("a\nb"), r#""a\nb""#);
        // The output is a valid JS string literal: unescaping in the
        // engine yields the original document back. Checked for the
        // quote/backslash cases above by hand; the empty document needs
        // no escaping at all.
        assert_eq!(js_quoted(""), r#""""#);
    }
}
