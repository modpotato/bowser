//! End-to-end tests for the `diff` subcommand of `bowser-wpt-run`.
//!
//! These drive the real binary through `CARGO_BIN_EXE_*` and read its
//! stdout, stderr, and exit status, because the Markdown report *is* the
//! deliverable: a unit test on the renderer would not notice a flag that
//! never reaches it, a stdout that is truncated, or an exit code the shell
//! cannot use. Fixtures are written to a scratch directory and removed by
//! [`TempDir`]'s destructor.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const EXE: &str = env!("CARGO_BIN_EXE_bowser-wpt-run");

static TREE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory that removes itself.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = TREE_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "bowser_wpt_diff_cli_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        TempDir(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, text).expect("write fixture");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Minimal JSON string quoting; every id and name in these fixtures is
/// plain ASCII.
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

/// A `(name, status)` subtest pair.
type Sub<'a> = (&'a str, &'a str);

/// One wptreport row: `(test, status, subtests)`.
type Row<'a> = (&'a str, &'a str, &'a [Sub<'a>]);

/// A `wpt run --log-wptreport` document from [`Row`]s.
fn wptreport(rows: &[Row<'_>]) -> String {
    let entries: Vec<String> = rows
        .iter()
        .map(|(test, status, subs)| {
            let subtests: Vec<String> = subs
                .iter()
                .map(|(name, sub_status)| {
                    format!("{{\"name\": {}, \"status\": {}}}", q(name), q(sub_status))
                })
                .collect();
            format!(
                "{{\"test\": {}, \"status\": {}, \"subtests\": [{}]}}",
                q(test),
                q(status),
                subtests.join(", ")
            )
        })
        .collect();
    format!("{{\"results\": [{}]}}", entries.join(", "))
}

/// One Bowser-native report: a single test per file.
fn native(test: &str, harness: &str, subs: &[Sub<'_>]) -> String {
    let subtests: Vec<String> = subs
        .iter()
        .map(|(name, status)| format!("{{\"name\": {}, \"status\": {}}}", q(name), q(status)))
        .collect();
    format!(
        "{{\"test\": {}, \"harness_status\": {}, \"tests\": [{}]}}",
        q(test),
        q(harness),
        subtests.join(", ")
    )
}

/// Run the binary and capture everything it said.
fn run(args: &[&str]) -> Output {
    Command::new(EXE)
        .args(args)
        .output()
        .expect("run the binary")
}

/// `diff MODE_ARGS BASE CUR`, returning the captured output.
fn run_diff(mode: &str, base: &Path, cur: &Path) -> Output {
    run(&[
        mode,
        base.to_str().expect("utf-8 path"),
        cur.to_str().expect("utf-8 path"),
    ])
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is utf-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is utf-8")
}

/// The exit code, asserting the process was not killed by a signal.
fn code(output: &Output) -> i32 {
    output
        .status
        .code()
        .unwrap_or_else(|| panic!("no exit code; stderr was: {}", stderr(output)))
}

/// The non-blank body lines of the `## <heading>` section of a report,
/// stopping at the next `## ` heading or at the final verdict line. Blank
/// lines are dropped so an assertion names the entries, not the Markdown's
/// air.
fn section(out: &str, heading: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut in_section = false;
    for line in out.lines() {
        if in_section && (line.starts_with("## ") || line.starts_with("**Result:**")) {
            break;
        }
        if line == heading {
            in_section = true;
            continue;
        }
        if in_section && !line.is_empty() {
            found.push(line.to_owned());
        }
    }
    found
}
/// The whole document, end to end: header, per-run table, every count,
/// every bucket section, the flips table, and the verdict.
///
/// Three tests change outcome in each of the ways the diff can report, and
/// one disappears, so all six rows of the summary carry a distinct
/// non-trivial value.
#[test]
fn diff_renders_a_full_markdown_report() {
    let tmp = TempDir::new("full");
    let base = tmp.write(
        "base.json",
        &wptreport(&[
            ("/dom/a.html", "OK", &[("one", "FAIL")]),
            ("/dom/b.html", "OK", &[("keep", "PASS")]),
            ("/dom/gone.html", "OK", &[("x", "PASS")]),
        ]),
    );
    let cur = tmp.write(
        "cur.json",
        &wptreport(&[
            ("/dom/a.html", "OK", &[("one", "PASS")]),
            ("/dom/b.html", "OK", &[("keep", "FAIL")]),
            ("/dom/new.html", "OK", &[("t", "FAIL")]),
        ]),
    );

    let out = run_diff("diff", &base, &cur);
    assert_eq!(code(&out), 1, "a regression must fail the command");
    let text = stdout(&out);

    let header: Vec<String> = text.lines().take(7).map(str::to_owned).collect();
    assert_eq!(
        header,
        vec![
            "# WPT report diff".to_owned(),
            String::new(),
            "| run | file | tests |".to_owned(),
            "| --- | --- | --- |".to_owned(),
            format!("| baseline | `{}` | 3 |", base.display()),
            format!("| current | `{}` | 3 |", cur.display()),
            String::new(),
        ]
    );

    // The summary table counts, in a fixed order.
    assert_eq!(
        section(&text, "## Summary"),
        vec![
            "| outcome | count |",
            "| --- | --- |",
            "| Fixed | 1 |",
            "| Regressed | 1 |",
            "| New failing | 1 |",
            "| New passing | 0 |",
            "| Disappeared | 1 |",
            "| Subtest flips | 2 |",
        ]
    );

    assert_eq!(section(&text, "## Fixed (1)"), vec!["- `/dom/a.html`"]);
    assert_eq!(section(&text, "## Regressed (1)"), vec!["- `/dom/b.html`"]);
    assert_eq!(
        section(&text, "## New failing (1)"),
        vec!["- `/dom/new.html`"]
    );
    assert_eq!(section(&text, "## New passing (0)"), vec!["_none_"]);
    assert_eq!(
        section(&text, "## Disappeared (1)"),
        vec!["- `/dom/gone.html`"]
    );
    assert_eq!(
        section(&text, "## Subtest flips (2)"),
        vec![
            "| test | subtest | baseline | current |",
            "| --- | --- | --- | --- |",
            "| `/dom/a.html` | `one` | FAIL | PASS |",
            "| `/dom/b.html` | `keep` | PASS | FAIL |",
        ]
    );

    assert!(text.ends_with("**Result:** 1 regressed, 1 new failing\n"));
    assert!(stderr(&out).is_empty(), "stderr: {}", stderr(&out));
}

/// Nothing changed: exit 0, every bucket empty, and the empty buckets say
/// so rather than vanishing.
#[test]
fn diff_reports_no_change_for_identical_runs() {
    let tmp = TempDir::new("same");
    let report = wptreport(&[
        ("/dom/a.html", "OK", &[("one", "PASS")]),
        ("/dom/b.html", "OK", &[("two", "FAIL")]),
    ]);
    let base = tmp.write("base.json", &report);
    let cur = tmp.write("cur.json", &report);

    let out = run_diff("diff", &base, &cur);
    assert_eq!(code(&out), 0);
    let text = stdout(&out);

    for heading in [
        "## Fixed (0)",
        "## Regressed (0)",
        "## New failing (0)",
        "## New passing (0)",
        "## Disappeared (0)",
        "## Subtest flips (0)",
    ] {
        assert_eq!(section(&text, heading), vec!["_none_"], "{heading}");
    }
    assert!(text.ends_with("**Result:** no regressions\n"));

    // The plain summary agrees, and its verdict names the exit code the
    // Markdown deliberately leaves out.
    let plain = run_diff("--diff", &base, &cur);
    assert_eq!(code(&plain), 0);
    assert!(stdout(&plain).ends_with("result: no regressions (exit 0)\n"));
}

/// A missing file is a usage-level failure: exit 2, nothing on stdout, and
/// the reason on stderr.
#[test]
fn diff_exits_2_with_empty_stdout_when_a_file_cannot_be_read() {
    let tmp = TempDir::new("missing");
    let good = tmp.write(
        "good.json",
        &wptreport(&[("/a.html", "OK", &[("one", "PASS")])]),
    );
    let missing = tmp.0.join("nope.json");

    let out = run_diff("diff", &good, &missing);
    assert_eq!(code(&out), 2);
    assert!(
        stdout(&out).is_empty(),
        "a broken input must not print a partial report, got: {}",
        stdout(&out)
    );
    let err = stderr(&out);
    assert!(err.contains("cannot read"), "stderr was: {err}");
    assert!(err.contains("nope.json"), "stderr was: {err}");

    // An unparseable file is the same class of failure, and names both
    // schemas it tried.
    let garbage = tmp.write("garbage.json", "not json at all");
    let out = run_diff("diff", &good, &garbage);
    assert_eq!(code(&out), 2);
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("not a Bowser-native report"), "stderr: {err}");
    assert!(err.contains("and not a wptreport"), "stderr: {err}");
}

/// Arguments are checked before any file is read, so a typo cannot look
/// like a successful comparison.
#[test]
fn diff_rejects_a_missing_or_extra_argument_with_usage() {
    let tmp = TempDir::new("args");
    let base = tmp.write(
        "base.json",
        &wptreport(&[("/a.html", "OK", &[("one", "PASS")])]),
    );
    let cur = tmp.write(
        "cur.json",
        &wptreport(&[("/a.html", "OK", &[("one", "FAIL")])]),
    );

    let only_one = run(&["diff", base.to_str().expect("utf-8 path")]);
    assert_eq!(code(&only_one), 2);
    assert!(stdout(&only_one).is_empty());
    assert!(
        stderr(&only_one).contains("usage: bowser-wpt-run"),
        "stderr was: {}",
        stderr(&only_one)
    );

    let extra = run(&[
        "diff",
        base.to_str().expect("utf-8 path"),
        cur.to_str().expect("utf-8 path"),
        "--list",
    ]);
    assert_eq!(code(&extra), 2);
    assert!(stdout(&extra).is_empty());
    let err = stderr(&extra);
    assert!(
        err.contains("diff takes exactly two report paths"),
        "stderr was: {err}"
    );

    // `--diff` keeps its own name in the same message.
    let extra_flag = run(&[
        "--diff",
        base.to_str().expect("utf-8 path"),
        cur.to_str().expect("utf-8 path"),
        "--list",
    ]);
    assert_eq!(code(&extra_flag), 2);
    assert!(
        stderr(&extra_flag).contains("--diff takes exactly two report paths"),
        "stderr was: {}",
        stderr(&extra_flag)
    );
}

/// Test ids and subtest names are code-spanned, and a `|` must not split a
/// table cell while a backtick must not end the span early.
#[test]
fn diff_escapes_pipes_and_backticks_in_ids_and_names() {
    let tmp = TempDir::new("escape");
    let base = tmp.write(
        "base.json",
        &wptreport(&[("/a.html", "OK", &[("a|b", "FAIL")])]),
    );
    let cur = tmp.write(
        "cur.json",
        &wptreport(&[("/a.html", "OK", &[("a|b", "PASS")])]),
    );
    let out = run_diff("diff", &base, &cur);
    assert_eq!(code(&out), 0, "a subtest fix alone does not fail the run");
    let text = stdout(&out);

    // In a table the pipe is backslash-escaped so the row keeps four
    // cells; GFM strips the backslash on render, even inside a code span.
    assert!(
        text.contains("| `/a.html` | `a\\|b` | FAIL | PASS |"),
        "flips row missing or unescaped:\n{text}"
    );
    for line in text.lines().filter(|l| l.starts_with("| `")) {
        assert!(
            line.matches(" | ").count() >= 3,
            "row lost its cell separators: {line}"
        );
    }

    // A backtick in an id gets a longer fence rather than closing the span.
    let backtick_base = tmp.write(
        "bt-base.json",
        &wptreport(&[("/we`ird.html", "OK", &[("one", "PASS")])]),
    );
    let backtick_cur = tmp.write(
        "bt-cur.json",
        &wptreport(&[("/we`ird.html", "OK", &[("one", "FAIL")])]),
    );
    let out = run_diff("diff", &backtick_base, &backtick_cur);
    assert_eq!(code(&out), 1);
    assert_eq!(
        section(&stdout(&out), "## Regressed (1)"),
        vec!["- ``/we`ird.html``"]
    );
}

/// Both output modes render one comparison, so their counts cannot
/// disagree — including when the two files are in different schemas.
#[test]
fn diff_and_diff_flag_agree_on_counts_across_schemas() {
    let tmp = TempDir::new("parity");
    // A Bowser-native single-test file (one test per document) against a
    // multi-test wptreport log.
    let base = tmp.write(
        "base.json",
        &native("/dom/a.html", "OK", &[("one", "FAIL"), ("two", "PASS")]),
    );
    let cur = tmp.write(
        "cur.json",
        &wptreport(&[
            ("/dom/a.html", "OK", &[("one", "PASS"), ("two", "FAIL")]),
            ("/dom/b.html", "PASS", &[]),
        ]),
    );

    let markdown = run_diff("diff", &base, &cur);
    let plain = run_diff("--diff", &base, &cur);
    assert_eq!(code(&markdown), code(&plain));

    let counts = section(&stdout(&markdown), "## Summary");
    let plain_text = stdout(&plain);
    for (label, line_label) in [
        ("Fixed", "fixed"),
        ("Regressed", "regressed"),
        ("New failing", "new-failing"),
        ("New passing", "new-passing"),
        ("Disappeared", "disappeared"),
        ("Subtest flips", "subtest flips"),
    ] {
        let row = counts
            .iter()
            .find(|l| l.starts_with(&format!("| {label} | ")))
            .unwrap_or_else(|| panic!("no {label} row in: {counts:?}"));
        let md_count = row
            .trim_end_matches(" |")
            .rsplit(" | ")
            .next()
            .expect("count cell");
        let plain_row = plain_text
            .lines()
            .find(|l| l.starts_with(&format!("{line_label}: ")))
            .unwrap_or_else(|| panic!("no {line_label} line in: {plain_text}"));
        let plain_count = plain_row
            .strip_prefix(&format!("{line_label}: "))
            .expect("prefix");
        assert_eq!(md_count, plain_count, "{label} disagreed between modes");
    }

    // Cross-schema comparison still found the reftest entry as new-passing.
    assert_eq!(
        section(&stdout(&markdown), "## New passing (1)"),
        vec!["- `/dom/b.html`"]
    );
}

/// Two runs of the same comparison must be byte-identical: the report is
/// meant to be committed or pasted, so churn is noise.
#[test]
fn diff_output_is_reproducible_and_line_oriented() {
    let tmp = TempDir::new("stable");
    let base = tmp.write(
        "base.json",
        &wptreport(&[
            ("/z.html", "OK", &[("one", "PASS")]),
            ("/a.html", "OK", &[("one", "PASS")]),
        ]),
    );
    let cur = tmp.write(
        "cur.json",
        &wptreport(&[
            ("/m.html", "OK", &[("one", "FAIL")]),
            ("/z.html", "OK", &[("one", "FAIL")]),
            ("/a.html", "OK", &[("one", "PASS")]),
        ]),
    );

    let first = run_diff("diff", &base, &cur);
    let second = run_diff("diff", &base, &cur);
    assert_eq!(code(&first), 1);
    assert_eq!(stdout(&first), stdout(&second));
    assert_eq!(stderr(&first), stderr(&second));

    let text = stdout(&first);
    assert!(text.ends_with('\n'), "a document should end with a newline");
    assert!(!text.contains("\n\n\n"), "no runs of blank lines:\n{text}");
    // Sorted by id, so the report does not follow fixture order.
    assert_eq!(
        section(&text, "## New failing (1)"),
        vec!["- `/m.html`"],
        "new-failing is id-sorted"
    );
}
