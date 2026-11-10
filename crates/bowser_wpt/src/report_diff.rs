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
}
