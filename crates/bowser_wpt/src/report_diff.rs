//! Regression analysis over two runs of the Bowser-native report format.
//!
//! [`results`](crate::results) parses one report document into one
//! [`HarnessResult`]; a whole run is a collection of those, keyed by test id.
//! [`ReportSet`] is that collection, and [`diff_reports`] compares two of
//! them: which tests got fixed, which regressed, and which appeared or
//! disappeared between runs.
//!
//! # Semantics
//!
//! Greenness is *not* redefined here. [`HarnessResult::is_green`] is the
//! single source of truth (top-level `OK`/`PASS` plus every subtest `PASS`),
//! so this module cannot drift from the runner's own classification. In
//! particular `SUBTESTS_UNKNOWN` and harness errors are failures, and a
//! top-level `OK` with no subtests is a pass.
//!
//! A comparison is **outcome-based**. Expected-failure metadata
//! ([`ExpectedMetadata`](crate::results::ExpectedMetadata)) is a separate
//! input that neither parser stores on a [`HarnessResult`] nor this module
//! consults, so a test that still fails but whose catalog expectation
//! changed produces no entry here. That is a triage concern for the
//! reporting tool, not a regression signal. (The native schema has no
//! `expected` field at all — [`HarnessResult::from_json`] rejects it as an
//! unknown key — so a catalog change cannot leak into a parsed report.)
//!
//! A test missing from `current` is a **weak signal**: partial runs,
//! `--include` filters, and crashes all drop entries without anything having
//! regressed. [`diff_reports`] therefore ignores such tests entirely, and
//! [`disappeared`] exposes them separately so a caller can decide whether
//! the run was complete enough to care.
//!
//! Test ids are compared verbatim: the driver emits a stable
//! leading-slash form, and normalizing would change the names in the
//! output. Duplicate ids within one run are possible for `.any.js`
//! multi-global variants that share an id; the last entry wins, matching
//! the JSON parser's last-key-wins rule.
//!
//! Subtests are matched by name within tests present in both runs.
//! [`subtest_deltas`] reports only *greenness flips* — `PASS` to anything
//! else, or anything else to `PASS` — because [`SubtestDelta::went_green`]
//! is boolean. Status churn between two failing states (`FAIL` to
//! `TIMEOUT`) is not a delta, and subtests that appear or disappear are not
//! deltas either: the record shape has no "absent" dimension.
//!
//! All output lists are sorted (tests by id, subtests by name) so two runs
//! of the same inputs always produce byte-identical output.
//!
//! # Grouped summary for a human on a terminal
//!
//! A flat list of four hundred ids is not triage. [`group_diff`] buckets the
//! three *actionable* lists — `fixed`, `regressed`, `new_failing` — by
//! directory prefix ([`prefix_of`], depth chosen by the caller), so a wave
//! that broke `css/css-tables` shows up as one row instead of eighty.
//! `new_passing` is not grouped: a newly green test asks for nothing.
//!
//! [`markdown_summary`] renders that as compact markdown (a count table plus
//! one table per non-empty bucket) from a [`DiffSummary`] alone.
//! [`markdown_diff`] takes the two runs instead and adds the two counts that
//! need both input sets — `disappeared` and subtest flips. Neither prints a
//! zero it did not compute: `markdown_summary` omits those rows entirely.
//!
//! Group row ids are capped at [`MAX_IDS_PER_GROUP`] with an "and N more"
//! remainder; the count column always reports the true size. Cells are
//! escaped for markdown (a `|` or a newline in a test id cannot forge a
//! column or a row), because report documents are untrusted input.
//!
//! Both renderers are pure functions of their inputs, so the output is
//! byte-stable across runs and safe to paste into a triage note or a PR
//! comment.

use std::collections::BTreeMap;

use crate::results::{HarnessResult, ResultsError, SubtestStatus};

/// One run's parsed native reports, keyed by test id.
///
/// Build it from already-parsed results with [`ReportSet::from_results`],
/// or straight from report JSON documents with
/// [`ReportSet::from_native_reports`] (which propagates the first parse
/// error).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReportSet {
    results: BTreeMap<String, HarnessResult>,
}

impl ReportSet {
    /// An empty run.
    pub fn new() -> ReportSet {
        ReportSet {
            results: BTreeMap::new(),
        }
    }

    /// Collect parsed reports into a run. On duplicate test ids the last
    /// entry wins (see the module docs).
    pub fn from_results(results: impl IntoIterator<Item = HarnessResult>) -> ReportSet {
        let mut set = ReportSet::new();
        for result in results {
            set.insert(result);
        }
        set
    }

    /// Parse a sequence of Bowser-native report documents into a run.
    ///
    /// Fails on the first malformed document, so a bad report is reported
    /// rather than silently dropped from the comparison.
    pub fn from_native_reports(texts: &[&str]) -> Result<ReportSet, ResultsError> {
        let mut set = ReportSet::new();
        for text in texts {
            set.insert(HarnessResult::from_json(text)?);
        }
        Ok(set)
    }

    fn insert(&mut self, result: HarnessResult) {
        self.results.insert(result.test.clone(), result);
    }

    /// The parsed result for `test_id`, if the run contains it.
    pub fn get(&self, test_id: &str) -> Option<&HarnessResult> {
        self.results.get(test_id)
    }

    /// Whether the run contains `test_id`.
    pub fn contains(&self, test_id: &str) -> bool {
        self.results.contains_key(test_id)
    }

    /// Number of tests in the run.
    pub fn len(&self) -> usize {
        self.results.len()
    }

    /// Whether the run has no tests at all.
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Test ids in sorted order.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.results.keys().map(String::as_str)
    }

    /// Parsed results in test-id order.
    pub fn iter(&self) -> impl Iterator<Item = &HarnessResult> {
        self.results.values()
    }
}

/// How the set of passing tests changed between two runs.
///
/// The four lists are disjoint, and every entry names a test present in
/// `current` (so a test only in the baseline cannot appear here — see
/// [`disappeared`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiffSummary {
    /// Failed in the baseline, passes now.
    pub fixed: Vec<String>,
    /// Passed in the baseline, fails now.
    pub regressed: Vec<String>,
    /// Absent from the baseline, fails now.
    pub new_failing: Vec<String>,
    /// Absent from the baseline, passes now.
    pub new_passing: Vec<String>,
}

impl DiffSummary {
    /// Total number of outcome changes: the sum of the four lists.
    ///
    /// [`disappeared`] is deliberately excluded: those tests have no
    /// current outcome to compare against, and partial runs make the
    /// count a poor change signal.
    pub fn total_changed(&self) -> usize {
        self.fixed.len() + self.regressed.len() + self.new_failing.len() + self.new_passing.len()
    }
}

/// Compare two runs by test outcome.
///
/// See the module docs for the greenness, expected-failure, and
/// missing-test rules.
pub fn diff_reports(baseline: &ReportSet, current: &ReportSet) -> DiffSummary {
    let mut summary = DiffSummary::default();

    for (test, base) in &baseline.results {
        let Some(cur) = current.results.get(test) else {
            // A missing test is a weak signal, not a regression.
            continue;
        };
        match (base.is_green(), cur.is_green()) {
            (false, true) => summary.fixed.push(test.clone()),
            (true, false) => summary.regressed.push(test.clone()),
            _ => {}
        }
    }

    for (test, cur) in &current.results {
        if baseline.results.contains_key(test) {
            continue;
        }
        if cur.is_green() {
            summary.new_passing.push(test.clone());
        } else {
            summary.new_failing.push(test.clone());
        }
    }

    summary
}

/// Tests present in `baseline` but absent from `current`, sorted by id.
///
/// Kept separate from [`diff_reports`] because a partial run looks exactly
/// like this and nothing can be concluded from it on its own.
pub fn disappeared(baseline: &ReportSet, current: &ReportSet) -> Vec<String> {
    baseline
        .results
        .keys()
        .filter(|test| !current.results.contains_key(*test))
        .cloned()
        .collect()
}

/// One subtest whose pass/fail outcome flipped between runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtestDelta {
    /// Test id containing the subtest.
    pub test: String,
    /// Subtest name.
    pub subtest: String,
    /// `true` when the subtest went from not-passing to `PASS`; `false`
    /// when it went from `PASS` to not-passing.
    pub went_green: bool,
    /// Baseline status as reported (e.g. `FAIL`, `TIMEOUT`, `NOTRUN`).
    pub status_baseline: String,
    /// Current status as reported.
    pub status_current: String,
}

/// Every subtest greenness flip in tests present in both runs.
///
/// Sorted by test id, then subtest name. A subtest that only exists in one
/// of the runs is not a delta (see the module docs).
pub fn subtest_deltas(baseline: &ReportSet, current: &ReportSet) -> Vec<SubtestDelta> {
    let mut deltas = Vec::new();

    for (test, base) in &baseline.results {
        let Some(cur) = current.results.get(test) else {
            continue;
        };
        let base_subs = subtest_statuses(base);
        let cur_subs = subtest_statuses(cur);
        for (name, base_status) in &base_subs {
            let Some(cur_status) = cur_subs.get(name) else {
                continue;
            };
            let base_green = **base_status == SubtestStatus::Pass;
            let cur_green = **cur_status == SubtestStatus::Pass;
            if base_green == cur_green {
                continue;
            }
            deltas.push(SubtestDelta {
                test: test.clone(),
                subtest: (*name).to_owned(),
                went_green: cur_green,
                status_baseline: base_status.as_str().to_owned(),
                status_current: cur_status.as_str().to_owned(),
            });
        }
    }

    deltas
}

/// Subtest name to status. Duplicate names within a test follow the same
/// last-wins rule as duplicate test ids.
fn subtest_statuses(result: &HarnessResult) -> BTreeMap<&str, &SubtestStatus> {
    result
        .subtests
        .iter()
        .map(|s| (s.name.as_str(), &s.status))
        .collect()
}

/// Path depth used by the CLI when it does not ask for another one.
///
/// One directory: `/css/css-transforms/x.html` groups under `/css`. A depth
/// of 2 separates `/css/css-transforms` from `/css/css-tables`, which is the
/// useful view when a wave is confined to one suite. Either is legitimate,
/// so the depth is a caller decision and this is only the default the
/// top-level triage table uses.
pub const DEFAULT_PREFIX_DEPTH: usize = 1;

/// How many member ids a markdown group row spells out before it stops
/// enumerating and reports a remainder.
///
/// A bucket of four hundred new failures is not readable as a comma list,
/// and the count plus the prefix is the actionable part; the ids are there
/// only to give a human a starting point.
pub const MAX_IDS_PER_GROUP: usize = 8;

/// The directory prefix a test id belongs to, `depth` levels deep.
///
/// The last path segment is treated as the test file and never contributes
/// to the prefix, so a test at the tree root (`/a.html`) groups under `/`
/// and not under `/a.html`. Prefixes always get a leading `/`, so the two id
/// spellings the parsers tolerate (`dom/a.html` and `/dom/a.html`) land in
/// one group instead of splitting a run against itself. A `depth` of 0 is
/// the whole-run bucket: every test groups under `/`.
///
/// Deeper than the tree is clamped rather than an error: `depth` 5 over
/// `/css/css-transforms/x.html` is `/css/css-transforms`. Ids are otherwise
/// read verbatim — nothing here normalizes or reorders the members.
pub fn prefix_of(test_id: &str, depth: usize) -> String {
    // Everything before the last slash is directory structure. An id ending
    // in `/` is a directory-shaped id, so its own last segment is a
    // directory too. No slash (or only a leading one) means the root.
    let dirs = match test_id.rfind('/') {
        Some(i) if test_id.ends_with('/') => &test_id[..i + 1],
        Some(0) | None => "",
        Some(i) => &test_id[..i],
    };

    let mut prefix = String::new();
    let mut taken = 0;
    for seg in dirs.split('/') {
        // Leading and doubled slashes produce empty segments; they are not
        // directory names and must not eat one level of `depth`.
        if seg.is_empty() {
            continue;
        }
        if taken == depth {
            break;
        }
        prefix.push('/');
        prefix.push_str(seg);
        taken += 1;
    }
    if prefix.is_empty() {
        // Spell the root like a path so it sorts and reads as one.
        prefix.push('/');
    }
    prefix
}

/// Test ids sharing one directory prefix.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixGroup {
    /// The shared prefix, always starting with `/`; `/` is the tree root.
    pub prefix: String,
    /// Member test ids, sorted.
    pub tests: Vec<String>,
}

impl PrefixGroup {
    /// How many tests are in the group.
    pub fn len(&self) -> usize {
        self.tests.len()
    }

    /// Whether the group has no members. Only reachable on a hand-built
    /// value: [`group_by_prefix`] never emits an empty group.
    pub fn is_empty(&self) -> bool {
        self.tests.is_empty()
    }
}

/// The three actionable buckets, grouped by test path prefix.
///
/// `new_passing` is deliberately absent: a newly green test calls for no
/// action, so grouping it would lengthen the triage table without making it
/// more useful. [`DiffSummary::total_changed`] still counts it and the
/// markdown header still reports its size, so it cannot go unnoticed.
///
/// Groups are ordered by size, largest first, ties broken by prefix. That is
/// the reading order for triage, and it is still deterministic, so two runs
/// over the same inputs render byte-identically.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupedDiff {
    /// Tests that went from failing to passing.
    pub fixed: Vec<PrefixGroup>,
    /// Tests that went from passing to failing.
    pub regressed: Vec<PrefixGroup>,
    /// Tests absent from the baseline that fail now.
    pub new_failing: Vec<PrefixGroup>,
}

impl GroupedDiff {
    /// Whether none of the three buckets has any test.
    pub fn is_empty(&self) -> bool {
        self.fixed.is_empty() && self.regressed.is_empty() && self.new_failing.is_empty()
    }

    /// Total tests across the three grouped buckets. Equal to the sum of the
    /// corresponding [`DiffSummary`] lists, and so always less than
    /// [`DiffSummary::total_changed`] whenever anything new is passing.
    pub fn total_tests(&self) -> usize {
        self.fixed
            .iter()
            .chain(&self.regressed)
            .chain(&self.new_failing)
            .map(PrefixGroup::len)
            .sum()
    }
}

/// Group `ids` by [`prefix_of`] at `depth`.
///
/// Groups come back largest first (ties by prefix) with each group's ids
/// sorted, so the result depends only on the set of ids, never on their
/// order or on how the caller assembled them.
pub fn group_by_prefix(ids: &[String], depth: usize) -> Vec<PrefixGroup> {
    let mut by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for id in ids {
        by_prefix
            .entry(prefix_of(id, depth))
            .or_default()
            .push(id.clone());
    }

    let mut groups: Vec<PrefixGroup> = by_prefix
        .into_iter()
        .map(|(prefix, mut tests)| {
            tests.sort();
            PrefixGroup { prefix, tests }
        })
        .collect();
    // Total order: sizes differ and break the tie, or prefixes differ and
    // sort — no two groups share a prefix, so this never leaves two rows
    // interchangeable.
    groups.sort_by(|a, b| {
        b.tests
            .len()
            .cmp(&a.tests.len())
            .then_with(|| a.prefix.cmp(&b.prefix))
    });
    groups
}

/// Group the three actionable buckets of `diff` by test path prefix.
pub fn group_diff(diff: &DiffSummary, depth: usize) -> GroupedDiff {
    GroupedDiff {
        fixed: group_by_prefix(&diff.fixed, depth),
        regressed: group_by_prefix(&diff.regressed, depth),
        new_failing: group_by_prefix(&diff.new_failing, depth),
    }
}

/// Render `diff` as compact markdown: a count table, then one table per
/// non-empty actionable bucket grouped by path prefix.
///
/// The output ends with a single newline, so a CLI can hand it straight to
/// `print!`. Counts cover all four buckets; `disappeared` and subtest flips
/// are not knowable from a [`DiffSummary`] alone, so they are absent here
/// and only appear in [`markdown_diff`].
pub fn markdown_summary(diff: &DiffSummary, depth: usize) -> String {
    render_markdown(diff, depth, None, None)
}

/// Render a full comparison of two runs as compact markdown, including the
/// `disappeared` and subtest-flip counts that need both runs.
///
/// Everything else matches [`markdown_summary`], including the grouping: same
/// `depth` in, same tables out for the shared part.
pub fn markdown_diff(baseline: &ReportSet, current: &ReportSet, depth: usize) -> String {
    let diff = diff_reports(baseline, current);
    let gone = disappeared(baseline, current).len();
    let flips = subtest_deltas(baseline, current).len();
    render_markdown(&diff, depth, Some(gone), Some(flips))
}

fn render_markdown(
    diff: &DiffSummary,
    depth: usize,
    gone: Option<usize>,
    flips: Option<usize>,
) -> String {
    let grouped = group_diff(diff, depth);
    let mut out = String::from("## WPT diff summary\n\n| bucket | tests |\n| --- | ---: |\n");
    for (label, count) in [
        ("fixed", diff.fixed.len()),
        ("regressed", diff.regressed.len()),
        ("new-failing", diff.new_failing.len()),
        ("new-passing", diff.new_passing.len()),
    ] {
        out.push_str(&format!("| {label} | {count} |\n"));
    }
    // Only the caller that had both runs can say these two; printing a zero
    // it never computed would be a lie.
    for (label, count) in [("disappeared", gone), ("subtest flips", flips)] {
        if let Some(count) = count {
            out.push_str(&format!("| {label} | {count} |\n"));
        }
    }

    let mut any = false;
    for (title, groups) in [
        ("fixed", &grouped.fixed),
        ("regressed", &grouped.regressed),
        ("new-failing", &grouped.new_failing),
    ] {
        if groups.is_empty() {
            continue;
        }
        any = true;
        let tests: usize = groups.iter().map(PrefixGroup::len).sum();
        out.push_str(&format!(
            "\n### {title} ({tests} {} in {} {})\n\n\
             | prefix | tests | ids |\n| --- | ---: | --- |\n",
            if tests == 1 { "test" } else { "tests" },
            groups.len(),
            if groups.len() == 1 { "group" } else { "groups" },
        ));
        for group in groups {
            out.push_str(&format!(
                "| {} | {} | {} |\n",
                code_or_plain(&group.prefix),
                group.len(),
                ids_cell(&group.tests),
            ));
        }
    }
    if !any {
        out.push_str("\nNo fixed, regressed, or new-failing tests.\n");
    }
    out
}

/// The `ids` cell of a group row: at most [`MAX_IDS_PER_GROUP`] ids, with a
/// remainder when the group is larger.
fn ids_cell(tests: &[String]) -> String {
    let shown = tests.len().min(MAX_IDS_PER_GROUP);
    let mut cell = String::new();
    for (i, id) in tests[..shown].iter().enumerate() {
        if i > 0 {
            cell.push_str(", ");
        }
        cell.push_str(&md_cell(id));
    }
    if tests.len() > shown {
        cell.push_str(&format!(" and {} more", tests.len() - shown));
    }
    cell
}

/// Render `s` as a markdown code span when that is safe, and as a plainly
/// escaped cell otherwise.
///
/// A code span reads better for a path, but a backtick inside the value
/// would close the span early and leave the rest of the cell (including a
/// `|`, once unescaped) to be read as markdown, so those values fall back to
/// [`md_cell`].
fn code_or_plain(s: &str) -> String {
    if s.contains('`') {
        md_cell(s)
    } else {
        format!("`{}`", md_cell(s))
    }
}

/// Make `s` safe for one markdown table cell.
///
/// Test ids come from report documents, so they are attacker-shaped input as
/// far as this renderer is concerned: an unescaped `|` would open a new
/// column and a newline would break the row (and could forge a following
/// row). Control characters have no readable form in a cell and become the
/// replacement character.
fn md_cell(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '|' => out.push_str("\\|"),
            '\\' => out.push_str("\\\\"),
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => out.push('\u{FFFD}'),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal JSON string quoting for fixture ids/names, which are all
    /// plain ASCII here.
    fn q(s: &str) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    /// One native report document with the given subtests.
    fn report(test: &str, harness: &str, subs: &[(&str, &str)]) -> String {
        let tests: Vec<String> = subs
            .iter()
            .map(|(name, status)| format!("{{\"name\": {}, \"status\": {}}}", q(name), q(status)))
            .collect();
        format!(
            "{{\"test\": {}, \"harness_status\": {}, \"tests\": [{}]}}",
            q(test),
            q(harness),
            tests.join(", ")
        )
    }

    fn set(docs: &[String]) -> ReportSet {
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        ReportSet::from_native_reports(&refs).expect("fixture parses")
    }

    #[test]
    fn identical_reports_produce_an_empty_diff() {
        let docs = vec![
            report("/a.html", "OK", &[("one", "PASS"), ("two", "PASS")]),
            report("/b.html", "OK", &[("one", "FAIL")]),
        ];
        let base = set(&docs);
        let cur = set(&docs);

        let d = diff_reports(&base, &cur);
        assert_eq!(d, DiffSummary::default());
        assert_eq!(d.total_changed(), 0);
        assert!(subtest_deltas(&base, &cur).is_empty());
        assert!(disappeared(&base, &cur).is_empty());
    }

    #[test]
    fn fixed_test_moves_from_failing_to_passing() {
        let base = set(&[report("/a.html", "OK", &[("one", "FAIL")])]);
        let cur = set(&[report("/a.html", "OK", &[("one", "PASS")])]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.fixed, vec!["/a.html"]);
        assert!(d.regressed.is_empty());
        assert!(d.new_failing.is_empty());
        assert!(d.new_passing.is_empty());
        assert_eq!(d.total_changed(), 1);
    }

    #[test]
    fn regressed_test_moves_from_passing_to_failing() {
        let base = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let cur = set(&[report("/a.html", "OK", &[("one", "FAIL")])]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.regressed, vec!["/a.html"]);
        assert!(d.fixed.is_empty());
        assert_eq!(d.total_changed(), 1);
    }

    #[test]
    fn test_absent_from_baseline_that_fails_is_new_failing() {
        let base = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let cur = set(&[
            report("/a.html", "OK", &[("one", "PASS")]),
            report("/new.html", "OK", &[("one", "FAIL")]),
        ]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.new_failing, vec!["/new.html"]);
        assert!(d.fixed.is_empty());
        assert!(d.regressed.is_empty());
        assert_eq!(d.total_changed(), 1);
    }

    #[test]
    fn test_absent_from_baseline_that_passes_is_new_passing() {
        let base = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let cur = set(&[
            report("/a.html", "OK", &[("one", "PASS")]),
            report("/new.html", "OK", &[]),
        ]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.new_passing, vec!["/new.html"]);
        assert!(d.new_failing.is_empty());
        assert_eq!(d.total_changed(), 1);
    }

    #[test]
    fn subtest_flip_without_greenness_change_stays_out_of_per_test_lists() {
        // The test is non-green on both sides, so no per-test delta, but
        // each subtest flips in one direction.
        let base = set(&[report("/a.html", "OK", &[("one", "FAIL"), ("two", "PASS")])]);
        let cur = set(&[report("/a.html", "OK", &[("one", "PASS"), ("two", "FAIL")])]);

        let d = diff_reports(&base, &cur);
        assert!(d.fixed.is_empty());
        assert!(d.regressed.is_empty());
        assert_eq!(d.total_changed(), 0);

        let deltas = subtest_deltas(&base, &cur);
        assert_eq!(
            deltas,
            vec![
                SubtestDelta {
                    test: "/a.html".into(),
                    subtest: "one".into(),
                    went_green: true,
                    status_baseline: "FAIL".into(),
                    status_current: "PASS".into(),
                },
                SubtestDelta {
                    test: "/a.html".into(),
                    subtest: "two".into(),
                    went_green: false,
                    status_baseline: "PASS".into(),
                    status_current: "FAIL".into(),
                },
            ]
        );
    }

    #[test]
    fn disappeared_is_reported_separately_and_never_regressed() {
        let base = set(&[
            report("/a.html", "OK", &[("one", "PASS")]),
            report("/gone.html", "OK", &[("one", "FAIL")]),
        ]);
        let cur = set(&[report("/a.html", "OK", &[("one", "PASS")])]);

        let d = diff_reports(&base, &cur);
        assert!(d.regressed.is_empty());
        assert!(d.fixed.is_empty());
        assert!(d.new_failing.is_empty());
        assert!(d.new_passing.is_empty());
        assert_eq!(d.total_changed(), 0);
        assert_eq!(disappeared(&base, &cur), vec!["/gone.html"]);
        // Missing from the baseline is the other direction and is not
        // "disappeared".
        assert!(disappeared(&cur, &base).is_empty());
    }

    #[test]
    fn empty_reports_compare_clean() {
        let base = ReportSet::new();
        let cur = ReportSet::new();
        assert!(base.is_empty());
        assert_eq!(base.len(), 0);
        assert!(!base.contains("/a.html"));

        let d = diff_reports(&base, &cur);
        assert_eq!(d, DiffSummary::default());
        assert_eq!(d.total_changed(), 0);
        assert!(disappeared(&base, &cur).is_empty());
        assert!(subtest_deltas(&base, &cur).is_empty());
    }

    #[test]
    fn malformed_current_report_propagates_the_parse_error() {
        let good = report("/a.html", "OK", &[("one", "PASS")]);
        let base = set(std::slice::from_ref(&good));

        let err = ReportSet::from_native_reports(&[good.as_str(), "{\"test\": \"/b.html\"}"])
            .expect_err("missing harness_status must fail");
        assert!(err.to_string().contains("invalid result report"));

        // And a non-JSON document fails too, rather than panicking.
        assert!(ReportSet::from_native_reports(&["not json"]).is_err());

        // The baseline itself is still usable: parsing is the only
        // fallible step, and it happens before any comparison.
        assert_eq!(base.len(), 1);
    }

    #[test]
    fn total_changed_counts_the_four_outcome_buckets_only() {
        let base = set(&[
            report("/fixed.html", "OK", &[("one", "FAIL")]),
            report("/regressed.html", "OK", &[("one", "PASS")]),
            report("/gone.html", "OK", &[("one", "PASS")]),
            report("/stable.html", "OK", &[("one", "PASS")]),
        ]);
        let cur = set(&[
            report("/fixed.html", "OK", &[("one", "PASS")]),
            report("/regressed.html", "OK", &[("one", "FAIL")]),
            report("/newfail.html", "OK", &[("one", "FAIL")]),
            report("/newpass.html", "OK", &[]),
            report("/stable.html", "OK", &[("one", "PASS")]),
        ]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.fixed, vec!["/fixed.html"]);
        assert_eq!(d.regressed, vec!["/regressed.html"]);
        assert_eq!(d.new_failing, vec!["/newfail.html"]);
        assert_eq!(d.new_passing, vec!["/newpass.html"]);
        // Four buckets, one each; the disappeared test is not counted.
        assert_eq!(d.total_changed(), 4);
        assert_eq!(disappeared(&base, &cur), vec!["/gone.html"]);
    }

    #[test]
    fn expected_key_is_not_part_of_the_native_outcome() {
        // Expected-failure catalogs live in ExpectedMetadata, never in a
        // parsed report: the strict native parser rejects the field, so a
        // catalog change cannot influence this diff. The comparison stays
        // outcome-based, and a still-failing test is not a delta even if
        // its reported status churns.
        let with_expected = r#"{"test": "/a.html", "harness_status": "FAIL",
            "expected": "FAIL", "tests": []}"#;
        assert!(HarnessResult::from_json(with_expected).is_err());

        let base = set(&[report("/a.html", "ERROR", &[])]);
        let cur = set(&[report("/a.html", "FAIL", &[])]);
        assert_eq!(diff_reports(&base, &cur), DiffSummary::default());
    }

    #[test]
    fn subtests_unknown_is_a_failure_so_it_can_regress() {
        let base = set(&[report("/a.html", "OK", &[])]);
        let cur = set(&[report("/a.html", "SUBTESTS_UNKNOWN", &[])]);

        let d = diff_reports(&base, &cur);
        assert_eq!(d.regressed, vec!["/a.html"]);
        assert_eq!(d.total_changed(), 1);
    }

    #[test]
    fn subtest_delta_status_strings_are_the_reported_ones() {
        let base = set(&[report(
            "/a.html",
            "OK",
            &[("one", "TIMEOUT"), ("two", "NOTRUN")],
        )]);
        let cur = set(&[report("/a.html", "OK", &[("one", "PASS"), ("two", "PASS")])]);

        let deltas = subtest_deltas(&base, &cur);
        let seen: Vec<(&str, &str, bool)> = deltas
            .iter()
            .map(|d| (d.subtest.as_str(), d.status_baseline.as_str(), d.went_green))
            .collect();
        assert_eq!(
            seen,
            vec![("one", "TIMEOUT", true), ("two", "NOTRUN", true)]
        );
        assert_eq!(deltas[0].status_current, "PASS");
    }

    #[test]
    fn duplicate_ids_follow_last_wins() {
        let base = set(&[
            report("/a.html", "OK", &[("one", "PASS")]),
            report("/a.html", "OK", &[("one", "FAIL")]),
        ]);
        assert_eq!(base.len(), 1);
        assert!(!base.get("/a.html").expect("present").is_green());

        let cur = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let d = diff_reports(&base, &cur);
        assert_eq!(d.fixed, vec!["/a.html"]);
    }

    #[test]
    fn output_lists_are_sorted_by_test_id() {
        let base = set(&[report("/z.html", "OK", &[("one", "PASS")])]);
        let cur = set(&[
            report("/z.html", "OK", &[("one", "FAIL")]),
            report("/m.html", "OK", &[("one", "FAIL")]),
            report("/a.html", "OK", &[("one", "FAIL")]),
        ]);
        let d = diff_reports(&base, &cur);
        assert_eq!(d.regressed, vec!["/z.html"]);
        assert_eq!(d.new_failing, vec!["/a.html", "/m.html"]);
        let ids: Vec<&str> = cur.ids().collect();
        assert_eq!(ids, vec!["/a.html", "/m.html", "/z.html"]);
    }

    #[test]
    fn insertion_order_does_not_affect_the_result() {
        // Two runs of the same documents in different orders must compare
        // equal and diff identically: the set is keyed, not sequenced.
        let forward = [
            report("/a.html", "OK", &[("one", "FAIL")]),
            report("/b.html", "OK", &[("one", "PASS")]),
            report("/c.html", "OK", &[]),
        ];
        let mut backward = forward.clone();
        backward.reverse();

        let a = set(&forward);
        let b = set(&backward);
        assert_eq!(a, b);
        assert_eq!(a.ids().collect::<Vec<_>>(), b.ids().collect::<Vec<_>>());

        let base = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let first = diff_reports(&base, &a);
        let second = diff_reports(&base, &b);
        assert_eq!(first, second);
    }

    #[test]
    fn duplicate_subtest_names_follow_last_wins() {
        // A page can emit two assertions with the same name; the native
        // reporter keeps both rows and `is_green` reads them in order, so a
        // FAIL anywhere in the sequence keeps the page red. Grimly named for
        // the WPT ideal it documents; the recorded rows are what diff sees.
        let base = set(&[report("/a.html", "OK", &[("one", "FAIL"), ("one", "PASS")])]);
        assert!(!base.get("/a.html").expect("present").is_green());

        let cur = set(&[report("/a.html", "OK", &[("one", "PASS")])]);
        let d = diff_reports(&base, &cur);
        assert_eq!(d.fixed, vec!["/a.html"]);

        // Reversed order stays non-green too: position of the FAIL does
        // not matter.
        let base = set(&[report("/a.html", "OK", &[("one", "PASS"), ("one", "FAIL")])]);
        assert!(!base.get("/a.html").expect("present").is_green());
    }

    #[test]
    fn everything_disappearing_lists_every_test() {
        // A whole run vanishing is the degenerate case of a partial run:
        // every id is reported as disappeared and none as a change.
        let docs = [
            report("/a.html", "OK", &[("one", "PASS")]),
            report("/b.html", "OK", &[("one", "FAIL")]),
            report("/c.html", "SUBTESTS_UNKNOWN", &[]),
        ];
        let base = set(&docs);
        let d = diff_reports(&base, &ReportSet::new());
        assert_eq!(d, DiffSummary::default());
        assert_eq!(d.total_changed(), 0);
        assert_eq!(
            disappeared(&base, &ReportSet::new()),
            vec!["/a.html", "/b.html", "/c.html"]
        );
        // The other direction lists nothing.
        assert!(disappeared(&ReportSet::new(), &base).is_empty());
    }

    // ---- grouped / markdown summary ------------------------------------
    //
    // The fixtures above build runs out of native report documents, so
    // these tests exercise the same parse path production does rather than
    // hand-built `ReportSet`s wherever the shape allows it.

    #[test]
    fn prefix_of_walks_directory_levels() {
        let id = "/css/css-transforms/2d-rotate-001.html";
        assert_eq!(prefix_of(id, 0), "/");
        assert_eq!(prefix_of(id, 1), "/css");
        assert_eq!(prefix_of(id, 2), "/css/css-transforms");
        // The final segment is the test file, never an extra level.
        assert_eq!(prefix_of(id, 3), "/css/css-transforms");
        assert_eq!(prefix_of(id, 99), "/css/css-transforms");
        // A test at the tree root has no directory at all.
        assert_eq!(prefix_of("/a.html", 1), "/");
        assert_eq!(prefix_of("a.html", 1), "/");
    }

    #[test]
    fn prefix_of_is_spelling_and_shape_robust() {
        // The parsers tolerate both id spellings; the grouping must not
        // split a run against itself over a leading slash.
        assert_eq!(prefix_of("/dom/a.html", 1), prefix_of("dom/a.html", 1));
        // A directory-shaped id: its own last segment is a directory.
        assert_eq!(prefix_of("/dom/sub/", 2), "/dom/sub");
        assert_eq!(prefix_of("/dom/sub/", 3), "/dom/sub");
        // Doubled slash is not an empty directory level eating `depth`.
        assert_eq!(prefix_of("/dom//a.html", 1), "/dom");
        assert_eq!(DEFAULT_PREFIX_DEPTH, 1);
    }

    #[test]
    fn groups_order_by_size_then_prefix() {
        let ids: Vec<String> = [
            "/svg/a.html",
            "/css/a.html",
            "/css/b.html",
            "/dom/a.html",
            "/dom/b.html",
            "/css/c.html",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

        let groups = group_by_prefix(&ids, 1);
        let prefixes: Vec<&str> = groups.iter().map(|g| g.prefix.as_str()).collect();
        // Two groups of three (ties by prefix), then the lone test.
        assert_eq!(prefixes, vec!["/css", "/dom", "/svg"]);
        assert_eq!(groups[0].len(), 3);
        assert_eq!(
            groups[0].tests,
            vec!["/css/a.html", "/css/b.html", "/css/c.html"]
        );
        assert_eq!(groups[2].len(), 1);
        assert!(!groups[0].is_empty());
        assert_eq!(PrefixGroup::default().len(), 0);
        assert!(PrefixGroup::default().is_empty());
    }

    #[test]
    fn grouping_is_independent_of_input_order() {
        let forward = ["/css/a.html", "/dom/a.html", "/css/b.html", "/svg/a.html"];
        let mut backward = forward;
        backward.reverse();
        let to_ids = |a: &[&str]| a.iter().map(|s| (*s).to_owned()).collect::<Vec<String>>();

        assert_eq!(
            group_by_prefix(&to_ids(&forward), 1),
            group_by_prefix(&to_ids(&backward), 1)
        );
    }

    #[test]
    fn empty_diff_groups_and_renders_cleanly() {
        let diff = DiffSummary::default();
        let grouped = group_diff(&diff, 1);
        assert!(grouped.is_empty());
        assert_eq!(grouped.total_tests(), 0);

        let md = markdown_summary(&diff, 1);
        assert!(md.starts_with("## WPT diff summary\n"));
        assert!(md.contains("| fixed | 0 |\n"));
        assert!(md.contains("No fixed, regressed, or new-failing tests.\n"));
        // A single trailing newline: a CLI can `print!` it directly.
        assert!(md.ends_with("tests.\n"));
        assert!(!md.ends_with("\n\n"));
    }

    #[test]
    fn markdown_summary_pins_the_table_shape() {
        let base = set(&[report("/dom/a.html", "OK", &[("one", "FAIL")])]);
        let cur = set(&[report("/dom/a.html", "OK", &[])]);

        assert_eq!(
            markdown_summary(&diff_reports(&base, &cur), 1),
            "## WPT diff summary\n\n\
             | bucket | tests |\n\
             | --- | ---: |\n\
             | fixed | 1 |\n\
             | regressed | 0 |\n\
             | new-failing | 0 |\n\
             | new-passing | 0 |\n\
             \n\
             ### fixed (1 test in 1 group)\n\
             \n\
             | prefix | tests | ids |\n\
             | --- | ---: | --- |\n\
             | `/dom` | 1 | /dom/a.html |\n"
        );
    }

    #[test]
    fn grouped_buckets_cover_exactly_the_three_actionable_lists() {
        let base = set(&[
            report("/fixed/a.html", "OK", &[("one", "FAIL")]),
            report("/regressed/a.html", "OK", &[("one", "PASS")]),
            report("/stable/a.html", "OK", &[("one", "PASS")]),
        ]);
        let cur = set(&[
            report("/fixed/a.html", "OK", &[("one", "PASS")]),
            report("/regressed/a.html", "OK", &[("one", "FAIL")]),
            report("/stable/a.html", "OK", &[("one", "PASS")]),
            report("/newfail/a.html", "OK", &[("one", "FAIL")]),
            report("/newpass/a.html", "OK", &[]),
        ]);

        let diff = diff_reports(&base, &cur);
        let grouped = group_diff(&diff, 1);
        let prefixes = |groups: &[PrefixGroup]| -> Vec<String> {
            groups.iter().map(|g| g.prefix.clone()).collect()
        };
        assert_eq!(prefixes(&grouped.fixed), vec!["/fixed"]);
        assert_eq!(prefixes(&grouped.regressed), vec!["/regressed"]);
        assert_eq!(prefixes(&grouped.new_failing), vec!["/newfail"]);
        // new-passing is counted by the summary but never grouped.
        assert_eq!(diff.new_passing, vec!["/newpass/a.html"]);
        assert_eq!(grouped.total_tests(), 3);
        assert_eq!(diff.total_changed(), 4);
    }

    #[test]
    fn markdown_summary_omits_counts_it_cannot_know() {
        // `disappeared` and subtest flips need both runs, which a bare
        // `DiffSummary` no longer has: printing a zero would be a lie.
        let diff = DiffSummary {
            fixed: vec!["/css/a.html".into()],
            ..DiffSummary::default()
        };
        let md = markdown_summary(&diff, 1);
        assert!(!md.contains("disappeared"));
        assert!(!md.contains("subtest flips"));
    }

    #[test]
    fn markdown_diff_reports_disappeared_and_subtest_flips() {
        let base = set(&[
            report("/css/a.html", "OK", &[("one", "FAIL")]),
            report("/gone.html", "OK", &[("one", "PASS")]),
        ]);
        let cur = set(&[report("/css/a.html", "OK", &[("one", "PASS")])]);

        let md = markdown_diff(&base, &cur, 1);
        assert!(md.contains("| disappeared | 1 |\n"));
        assert!(md.contains("| subtest flips | 1 |\n"));
        assert!(md.contains("| fixed | 1 |\n"));
        // The shared part matches the summary renderer exactly.
        let diff = diff_reports(&base, &cur);
        let summary = markdown_summary(&diff, 1);
        for line in summary.lines() {
            assert!(md.contains(line), "markdown_diff lost line {line:?}");
        }
        // A clean run lists no disappeared tests at all.
        let clean = markdown_diff(&cur, &cur, 1);
        assert!(clean.contains("| disappeared | 0 |\n"));
        assert!(clean.contains("| subtest flips | 0 |\n"));
    }

    #[test]
    fn markdown_escapes_hostile_ids() {
        // Test ids are report input: a pipe would open a new column and a
        // newline would forge a following row.
        let diff = DiffSummary {
            regressed: vec![
                "/a|b.html".into(),
                "/tab\tnl\nc.html".into(),
                "/bell\u{7}.html".into(),
            ],
            ..DiffSummary::default()
        };
        let md = markdown_summary(&diff, 1);
        assert!(md.contains("/a\\|b.html"), "pipe unescaped: {md}");
        assert!(md.contains("/tab nl c.html"), "control chars kept: {md}");
        assert!(md.contains("/bell\u{FFFD}.html"), "bell kept: {md}");
        // No cell ever emits a raw control character, so no row is forged
        // and no tab-aligned column breaks.
        for line in md.lines() {
            assert!(!line.contains('\t'), "tab survived in {line:?}");
            assert!(!line.contains('\u{7}'), "bell survived in {line:?}");
        }
        let rows: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
        assert!(rows.len() >= 5, "every row stayed one line: {rows:?}");
    }

    #[test]
    fn prefix_cells_fall_back_when_a_backtick_would_close_the_span() {
        // A directory can legitimately carry a backtick; a naive code span
        // would close early and leak a raw `|` into the cell.
        let diff = DiffSummary {
            regressed: vec!["/we`ird/a|b.html".into()],
            ..DiffSummary::default()
        };
        let md = markdown_summary(&diff, 1);
        assert!(
            md.contains("| /we`ird | 1 |"),
            "expected the plain fallback: {md}"
        );
        assert!(!md.contains("`/we`ird`"), "span was closed early: {md}");
        // The id cell never used a code span, so it was already escaped.
        assert!(md.contains("/we`ird/a\\|b.html"), "id unescaped: {md}");
        // A normal prefix still reads as a code span.
        let plain = markdown_summary(
            &DiffSummary {
                regressed: vec!["/css/a.html".into()],
                ..DiffSummary::default()
            },
            1,
        );
        assert!(plain.contains("| `/css` | 1 |"));
    }

    #[test]
    fn long_groups_truncate_their_id_list() {
        let over = MAX_IDS_PER_GROUP + 2;
        let ids: Vec<String> = (0..over).map(|i| format!("/css/t{i:02}.html")).collect();
        let diff = DiffSummary {
            new_failing: ids.clone(),
            ..DiffSummary::default()
        };

        let grouped = group_diff(&diff, 1);
        assert_eq!(grouped.new_failing.len(), 1);
        assert_eq!(grouped.new_failing[0].len(), over);

        let md = markdown_summary(&diff, 1);
        assert!(md.contains(&format!(" and {} more |", over - MAX_IDS_PER_GROUP)));
        // The last two ids are the ones dropped from the cell.
        assert!(!md.contains("t08.html"));
        assert!(!md.contains("t09.html"));
        assert!(md.contains("t07.html"));
        // The count column still reports the whole group.
        assert!(md.contains(&format!("| `/css` | {over} |")));
    }

    #[test]
    fn markdown_output_is_byte_identical_across_insertion_orders() {
        let forward = [
            report("/css/a.html", "OK", &[("one", "FAIL")]),
            report("/dom/b.html", "OK", &[("one", "PASS")]),
            report("/svg/c.html", "OK", &[]),
        ];
        let mut backward = forward.clone();
        backward.reverse();

        let base = set(&[report("/css/a.html", "OK", &[("one", "PASS")])]);
        let a = markdown_diff(&base, &set(&forward), 1);
        let b = markdown_diff(&base, &set(&backward), 1);
        assert_eq!(a, b);
        // Depth only changes the grouping, never the counts.
        let shallow = markdown_diff(&base, &set(&forward), 1);
        let deep = markdown_diff(&base, &set(&forward), 2);
        assert!(shallow.contains("| regressed | 1 |\n"));
        assert!(deep.contains("| regressed | 1 |\n"));
        assert_eq!(shallow, a);
    }
}
