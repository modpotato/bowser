//! `bowser-wpt-run`: enumerate and (eventually) run WPT tests.
//!
//! Today the only driver is the stub, so `--list` works and a real run
//! reports every test as a driver failure. That is expected: the point right
//! now is manifest handling, filtering, and report plumbing.
//!
//! `diff BASE CUR` and its older spelling `--diff BASE CUR` are the other
//! mode: compare two saved report files and print what changed between them
//! (tests fixed, regressed, or newly failing, plus per-subtest greenness
//! flips). Both run the same comparison; `diff` writes a Markdown document
//! for an issue or a CI summary, `--diff` writes a plain-text summary.
//! Exit status is 0 when nothing regressed, 1 when a test regressed
//! or is newly failing, 2 on a usage, IO, or parse error.
//!
//! ```sh
//! bowser-wpt-run --wpt-root ../wpt --list --kind testharness --include dom/
//! bowser-wpt-run --manifest ../wpt/MANIFEST.json --include css/
//! bowser-wpt-run --diff old-report.json new-report.json
//! bowser-wpt-run diff old-report.json new-report.json
//! ```

use std::path::{Path, PathBuf};
use std::time::Duration;

use bowser_wpt::driver::StubDriver;
use bowser_wpt::manifest::{Manifest, TestKind};
use bowser_wpt::report_diff::{
    DiffSummary, ReportSet, SubtestDelta, diff_reports, disappeared, subtest_deltas,
};
use bowser_wpt::results::{HarnessResult, parse_wptreport};
use bowser_wpt::runner::{RunConfig, Runner};

/// Which rendering of the same comparison a diff invocation asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffMode {
    /// `--diff`: the plain-text summary.
    Human,
    /// `diff`: a Markdown document.
    Markdown,
}

impl DiffMode {
    /// The flag or subcommand name, for error messages.
    fn label(self) -> &'static str {
        match self {
            DiffMode::Human => "--diff",
            DiffMode::Markdown => "diff",
        }
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: bowser-wpt-run (diff BASE CUR | --diff BASE CUR | --wpt-root DIR | --manifest FILE) [options]\n\
         \n\
         modes:\n  \
         diff BASE CUR       compare two report files and print a Markdown report\n  \
         --diff BASE CUR     compare two report files and print a plain-text summary\n  \
                             (both take the same exit codes: 0 = no regressions,\n  \
                             1 = regressions or new failures, 2 = usage or IO error)\n\
         \n\
         options (manifest mode)\n  \
         --list               print \"<id> <kind>\" for every selected test and exit\n  \
         --include SUB        only run tests whose id contains SUB (repeatable)\n  \
         --exclude SUB        skip tests whose id contains SUB (repeatable)\n  \
         --kind KIND          only run tests of KIND (repeatable;\n  \
                              testharness|reftest|print-reftest|manual|crashtest)\n  \
         --timeout-secs N     per-test timeout for testharness tests (default 180)"
    );
    std::process::exit(2);
}

/// One report file loaded for a `--diff` comparison.
///
/// `skipped_entries` is the wptreport skip count from [`parse_wptreport`]:
/// entries too malformed to parse take no part in the comparison, so
/// the CLI reports them instead of letting them read as silently
/// "disappeared" tests.
#[derive(Debug)]
struct LoadedReport {
    set: ReportSet,
    skipped_entries: usize,
}

/// Parse one report file into a run.
///
/// Both schemas the lib knows are accepted: a single Bowser-native
/// report (`results::HarnessResult::from_json`, one test per file) or
/// a `wpt run --log-wptreport` document (`results::parse_wptreport`,
/// many tests per file). Trying both cannot misread one as the other:
/// each parser is strict about its own field names and rejects the
/// other's (see the `results` module docs), so whichever parses is the
/// schema the file was in.
fn load_report(path: &Path) -> Result<LoadedReport, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let native_err = match HarnessResult::from_json(&text) {
        Ok(one) => {
            return Ok(LoadedReport {
                set: ReportSet::from_results([one]),
                skipped_entries: 0,
            });
        }
        Err(e) => e,
    };
    match parse_wptreport(&text) {
        Ok((results, skipped)) => Ok(LoadedReport {
            set: ReportSet::from_results(results),
            skipped_entries: skipped,
        }),
        Err(wpt_err) => Err(format!(
            "cannot parse {}: not a Bowser-native report ({native_err}) \
             and not a wptreport ({wpt_err})",
            path.display()
        )),
    }
}

/// Both loaded runs plus the three computed views of their delta.
///
/// [`compare`] builds this once and both output modes render it, so the
/// plain summary and the Markdown report cannot disagree about what
/// changed — they differ only in how the change is written down.
#[derive(Debug)]
struct Comparison {
    base: LoadedReport,
    cur: LoadedReport,
    diff: DiffSummary,
    gone: Vec<String>,
    flips: Vec<SubtestDelta>,
}

/// Load both report files and compute every view of the delta.
///
/// Warnings about malformed wptreport entries go to stderr: they explain
/// why a test looks absent, and neither output mode has a natural place
/// for that caveat in its body.
fn compare(base_path: &Path, cur_path: &Path) -> Result<Comparison, String> {
    let base = load_report(base_path)?;
    let cur = load_report(cur_path)?;
    for (path, run) in [(base_path, &base), (cur_path, &cur)] {
        if run.skipped_entries > 0 {
            eprintln!(
                "warning: {}: skipped {} malformed wptreport entries; they take no part in the comparison",
                path.display(),
                run.skipped_entries
            );
        }
    }
    let diff = diff_reports(&base.set, &cur.set);
    let gone = disappeared(&base.set, &cur.set);
    let flips = subtest_deltas(&base.set, &cur.set);
    Ok(Comparison {
        base,
        cur,
        diff,
        gone,
        flips,
    })
}

/// The count rows of the human summary.
///
/// `new-passing` is printed even though a pass is not a delta anyone
/// must act on: otherwise a brand-new green test would be mentioned
/// nowhere at all, while `disappeared` names only baseline ids.
fn count_lines(diff: &DiffSummary, gone: &[String], flips: &[SubtestDelta]) -> Vec<String> {
    vec![
        format!("fixed: {}", diff.fixed.len()),
        format!("regressed: {}", diff.regressed.len()),
        format!("new-failing: {}", diff.new_failing.len()),
        format!("new-passing: {}", diff.new_passing.len()),
        format!("disappeared: {}", gone.len()),
        format!("subtest flips: {}", flips.len()),
    ]
}

/// One `[tag] <test-id>` line per changed test, fixes first and
/// regressions last. The lib sorts each list by id.
fn test_lines(diff: &DiffSummary) -> Vec<String> {
    let mut out = Vec::new();
    for (tag, ids) in [
        ("fixed", &diff.fixed),
        ("regressed", &diff.regressed),
        ("new-failing", &diff.new_failing),
        ("new-passing", &diff.new_passing),
    ] {
        for id in ids {
            out.push(format!("[{tag}] {id}"));
        }
    }
    out
}

/// The subtest greenness flips under their own header; no flips means
/// no section at all.
///
/// The tags match the per-test lines: a subtest that went green is a
/// fix, one that stopped passing is a regression — even when its test
/// was already failing on both sides (`report_diff` module docs).
fn flip_section(flips: &[SubtestDelta]) -> Vec<String> {
    let mut out = Vec::new();
    if flips.is_empty() {
        return out;
    }
    out.push("subtest flips:".to_owned());
    for f in flips {
        let tag = if f.went_green { "fixed" } else { "regressed" };
        out.push(format!(
            "  [{tag}] {} :: {} ({} -> {})",
            f.test, f.subtest, f.status_baseline, f.status_current
        ));
    }
    out
}

/// The `--diff` exit code: 0 unless a test regressed or is newly
/// failing. Fixes and new passes do not fail the command.
fn diff_exit_code(diff: &DiffSummary) -> i32 {
    if diff.regressed.is_empty() && diff.new_failing.is_empty() {
        0
    } else {
        1
    }
}

/// The last summary row, naming the exit code so a human can read the
/// verdict the process status will carry.
fn verdict_line(diff: &DiffSummary) -> String {
    if diff.regressed.is_empty() && diff.new_failing.is_empty() {
        "result: no regressions (exit 0)".to_owned()
    } else {
        format!(
            "result: {} regressed, {} new-failing (exit 1)",
            diff.regressed.len(),
            diff.new_failing.len()
        )
    }
}

/// Stands in for the body of a section with no entries.
const MD_EMPTY: &str = "_none_";

/// Wrap `text` in a backtick code span that survives embedded backticks.
///
/// A run of `n` backticks inside the text needs a fence of at least
/// `n + 1`, and CommonMark wants the padding spaces when the text itself
/// starts or ends with a backtick.
fn code_span(text: &str) -> String {
    let mut longest = 0;
    let mut run = 0;
    for c in text.chars() {
        if c == '`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let fence = "`".repeat(longest + 1);
    if text.starts_with('`') || text.ends_with('`') {
        format!("{fence} {text} {fence}")
    } else {
        format!("{fence}{text}{fence}")
    }
}

/// One table cell: a code span with pipes escaped.
///
/// A table splits on `|`, and GitHub's table extension says to escape it
/// "including inside other inline spans" — the backslash is removed on
/// render even within a code span, so the pipe still shows up literally.
fn md_cell(text: &str) -> String {
    code_span(text).replace('|', "\\|")
}

/// The sentence the Markdown ends with.
///
/// The plain summary names the exit code; a document pasted into an issue
/// should not, so this says what happened and leaves the status to CI.
fn markdown_verdict(diff: &DiffSummary) -> String {
    if diff.regressed.is_empty() && diff.new_failing.is_empty() {
        "no regressions".to_owned()
    } else {
        format!(
            "{} regressed, {} new failing",
            diff.regressed.len(),
            diff.new_failing.len()
        )
    }
}

/// One `## <heading> (n)` section listing code-spanned test ids, or
/// [`MD_EMPTY`] when the bucket is empty.
fn md_list_section(out: &mut Vec<String>, heading: &str, ids: &[String]) {
    out.push(String::new());
    out.push(format!("## {heading} ({})", ids.len()));
    out.push(String::new());
    if ids.is_empty() {
        out.push(MD_EMPTY.to_owned());
        return;
    }
    for id in ids {
        out.push(format!("- {}", code_span(id)));
    }
}

/// The whole Markdown document for a comparison, one line per element.
///
/// Line-oriented so the caller can assert on individual rows and a human
/// reading two reports sees a stable diff, rather than one blob.
fn markdown_document(base_path: &Path, cur_path: &Path, cmp: &Comparison) -> Vec<String> {
    let mut out = vec![
        "# WPT report diff".to_owned(),
        String::new(),
        "| run | file | tests |".to_owned(),
        "| --- | --- | --- |".to_owned(),
        format!(
            "| baseline | {} | {} |",
            md_cell(&base_path.display().to_string()),
            cmp.base.set.len()
        ),
        format!(
            "| current | {} | {} |",
            md_cell(&cur_path.display().to_string()),
            cmp.cur.set.len()
        ),
        String::new(),
        "## Summary".to_owned(),
        String::new(),
        "| outcome | count |".to_owned(),
        "| --- | --- |".to_owned(),
    ];
    for (label, count) in [
        ("Fixed", cmp.diff.fixed.len()),
        ("Regressed", cmp.diff.regressed.len()),
        ("New failing", cmp.diff.new_failing.len()),
        ("New passing", cmp.diff.new_passing.len()),
        ("Disappeared", cmp.gone.len()),
        ("Subtest flips", cmp.flips.len()),
    ] {
        out.push(format!("| {label} | {count} |"));
    }
    md_list_section(&mut out, "Fixed", &cmp.diff.fixed);
    md_list_section(&mut out, "Regressed", &cmp.diff.regressed);
    md_list_section(&mut out, "New failing", &cmp.diff.new_failing);
    md_list_section(&mut out, "New passing", &cmp.diff.new_passing);
    md_list_section(&mut out, "Disappeared", &cmp.gone);
    out.push(String::new());
    out.push(format!("## Subtest flips ({})", cmp.flips.len()));
    out.push(String::new());
    if cmp.flips.is_empty() {
        out.push(MD_EMPTY.to_owned());
    } else {
        out.push("| test | subtest | baseline | current |".to_owned());
        out.push("| --- | --- | --- | --- |".to_owned());
        for flip in &cmp.flips {
            out.push(format!(
                "| {} | {} | {} | {} |",
                md_cell(&flip.test),
                md_cell(&flip.subtest),
                flip.status_baseline,
                flip.status_current
            ));
        }
    }
    out.push(String::new());
    out.push(format!("**Result:** {}", markdown_verdict(&cmp.diff)));
    out
}

/// Compare two report files and print the plain-text summary.
///
/// Exit codes: 0 when nothing regressed, 1 when a test regressed or is
/// newly failing, 2 when a file cannot be read or parsed. Both files are
/// loaded and every view of the delta computed before the first line of
/// output, so a broken input never yields a half-printed verdict.
fn run_diff(base_path: &Path, cur_path: &Path) -> i32 {
    let cmp = match compare(base_path, cur_path) {
        Ok(cmp) => cmp,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let Comparison {
        base,
        cur,
        diff,
        gone,
        flips,
    } = cmp;

    println!(
        "diff baseline: {} ({} tests)",
        base_path.display(),
        base.set.len()
    );
    println!(
        "diff current:  {} ({} tests)",
        cur_path.display(),
        cur.set.len()
    );
    println!();
    for row in count_lines(&diff, &gone, &flips) {
        println!("{row}");
    }
    let lines = test_lines(&diff);
    if !lines.is_empty() {
        println!();
        for line in lines {
            println!("{line}");
        }
    }
    let flip_out = flip_section(&flips);
    if !flip_out.is_empty() {
        println!();
        for line in flip_out {
            println!("{line}");
        }
    }
    println!();
    println!("{}", verdict_line(&diff));
    diff_exit_code(&diff)
}

/// Compare two report files and print a Markdown report: the `diff`
/// subcommand, meant for pasting into an issue or a CI summary.
///
/// Same comparison and exit codes as `--diff`; only the rendering differs.
fn run_diff_markdown(base_path: &Path, cur_path: &Path) -> i32 {
    let cmp = match compare(base_path, cur_path) {
        Ok(cmp) => cmp,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    for line in markdown_document(base_path, cur_path, &cmp) {
        println!("{line}");
    }
    diff_exit_code(&cmp.diff)
}

fn main() {
    let mut wpt_root: Option<PathBuf> = None;
    let mut manifest_file: Option<PathBuf> = None;
    let mut list = false;
    let mut include = Vec::new();
    let mut exclude = Vec::new();
    let mut kinds = Vec::new();
    let mut timeout_secs: u64 = 180;

    let mut args = std::env::args().skip(1).peekable();

    // `diff` and `--diff` are their own mode and share nothing with
    // manifest mode, so they are dispatched before any other option can
    // be parsed. Either name appearing anywhere else still exits 2 via the
    // unknown-argument arm below.
    let diff_mode = match args.peek().map(String::as_str) {
        Some("diff") => Some(DiffMode::Markdown),
        Some("--diff") => Some(DiffMode::Human),
        _ => None,
    };
    if let Some(mode) = diff_mode {
        args.next();
        let base = args.next().unwrap_or_else(|| usage());
        let cur = args.next().unwrap_or_else(|| usage());
        if args.next().is_some() {
            eprintln!(
                "{} takes exactly two report paths and no other options",
                mode.label()
            );
            usage();
        }
        let code = match mode {
            DiffMode::Human => run_diff(Path::new(&base), Path::new(&cur)),
            DiffMode::Markdown => run_diff_markdown(Path::new(&base), Path::new(&cur)),
        };
        std::process::exit(code);
    }
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wpt-root" => wpt_root = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
            "--manifest" => {
                manifest_file = Some(PathBuf::from(args.next().unwrap_or_else(|| usage())));
            }
            "--list" => list = true,
            "--include" => include.push(args.next().unwrap_or_else(|| usage())),
            "--exclude" => exclude.push(args.next().unwrap_or_else(|| usage())),
            "--kind" => {
                let k = args.next().unwrap_or_else(|| usage());
                kinds.push(match k.as_str() {
                    "testharness" => TestKind::Testharness,
                    "reftest" => TestKind::Reftest,
                    "print-reftest" => TestKind::PrintReftest,
                    "manual" => TestKind::Manual,
                    "crashtest" => TestKind::Crashtest,
                    _ => {
                        eprintln!("unknown kind: {k}");
                        usage();
                    }
                });
            }
            "--timeout-secs" => {
                timeout_secs = args
                    .next()
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage());
            }
            _ => {
                eprintln!("unknown argument: {arg}");
                usage();
            }
        }
    }

    let manifest = match (wpt_root, manifest_file) {
        (Some(root), None) => Manifest::walk(&root),
        (None, Some(file)) => {
            Manifest::from_json(&std::fs::read_to_string(&file).unwrap_or_else(|e| {
                eprintln!("cannot read {}: {e}", file.display());
                std::process::exit(1);
            }))
        }
        _ => {
            eprintln!("need exactly one of --wpt-root or --manifest");
            usage();
        }
    };
    let manifest = manifest.unwrap_or_else(|e| {
        eprintln!("manifest error: {e}");
        std::process::exit(1);
    });

    let config = RunConfig {
        include,
        exclude,
        kinds,
        timeout: Duration::from_secs(timeout_secs),
        ..RunConfig::default()
    };

    if list {
        for item in manifest.items() {
            if config.wants(item) {
                println!("{} {}", item.id, item.kind);
            }
        }
        return;
    }

    let mut runner = Runner::new(StubDriver, config);
    let report = runner.run(&manifest);
    for r in &report.reports {
        let status = match &r.outcome {
            bowser_wpt::runner::TestOutcome::Harness(h) => {
                format!(
                    "harness {} ({}/{} pass)",
                    h.status.as_str(),
                    h.passed(),
                    h.subtests.len()
                )
            }
            bowser_wpt::runner::TestOutcome::Reftest { passed, .. } => {
                format!("reftest {}", if *passed { "PASS" } else { "FAIL" })
            }
            bowser_wpt::runner::TestOutcome::Crashtest { passed } => {
                format!("crashtest {}", if *passed { "PASS" } else { "FAIL" })
            }
            bowser_wpt::runner::TestOutcome::DriverTimeout { after, .. } => {
                format!("WATCHDOG-TIMEOUT (no harness report after {after:?})")
            }
            bowser_wpt::runner::TestOutcome::Skipped { reason } => format!("SKIP ({reason})"),
            bowser_wpt::runner::TestOutcome::DriverFailed(e) => format!("DRIVER-FAIL ({e})"),
            bowser_wpt::runner::TestOutcome::FilesystemFailure(e) => format!("FS-FAIL ({e})"),
        };
        println!("{} [{}] {status}", r.id, r.kind);
    }
    println!();
    println!("{}", report.summary_text());
    if manifest.skipped > 0 {
        println!(
            "note: {} manifest entries had an unknown shape",
            manifest.skipped
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal JSON string quoting for ids and names, which are plain
    /// ASCII in these fixtures.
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

    /// One Bowser-native report document: a single test per file.
    fn native(test: &str, harness: &str, subs: &[(&str, &str)]) -> String {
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

    /// One `wpt run --log-wptreport` entry.
    fn wpt_entry(test: &str, status: &str, subs: &[(&str, &str)]) -> String {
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
    }

    /// A whole wptreport document from its entries.
    fn wptreport_doc(entries: &[String]) -> String {
        format!("{{\"results\": [{}]}}", entries.join(", "))
    }

    /// A run parsed from inline native documents.
    fn set_from_native(docs: &[String]) -> ReportSet {
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        ReportSet::from_native_reports(&refs).expect("fixture parses")
    }

    /// A run parsed from an inline wptreport document.
    fn set_from_wptreport(text: &str) -> ReportSet {
        let (results, _skipped) = parse_wptreport(text).expect("wptreport parses");
        ReportSet::from_results(results)
    }

    #[test]
    fn count_rows_match_the_lib_diff_counts() {
        let base = set_from_native(&[
            native("/a.html", "OK", &[("one", "FAIL")]),
            native("/gone.html", "OK", &[("one", "PASS")]),
        ]);
        let cur = set_from_native(&[
            native("/a.html", "OK", &[("one", "PASS")]),
            native("/b.html", "OK", &[("one", "FAIL")]),
        ]);
        let diff = diff_reports(&base, &cur);
        let gone = disappeared(&base, &cur);
        let flips = subtest_deltas(&base, &cur);

        assert_eq!(
            count_lines(&diff, &gone, &flips),
            vec![
                "fixed: 1",
                "regressed: 0",
                "new-failing: 1",
                "new-passing: 0",
                "disappeared: 1",
                "subtest flips: 1",
            ]
        );
    }

    #[test]
    fn per_test_lines_tag_each_bucket_in_order() {
        let diff = DiffSummary {
            fixed: vec!["/fixed.html".into()],
            regressed: vec!["/regressed.html".into()],
            new_failing: vec!["/new-fail-1.html".into(), "/new-fail-2.html".into()],
            new_passing: vec!["/new-pass.html".into()],
        };

        assert_eq!(
            test_lines(&diff),
            vec![
                "[fixed] /fixed.html",
                "[regressed] /regressed.html",
                "[new-failing] /new-fail-1.html",
                "[new-failing] /new-fail-2.html",
                "[new-passing] /new-pass.html",
            ]
        );
        assert_eq!(test_lines(&DiffSummary::default()), Vec::<String>::new());
    }

    #[test]
    fn subtest_flips_render_under_their_header() {
        let base = set_from_native(&[native(
            "/a.html",
            "OK",
            &[("went green", "FAIL"), ("went red", "PASS")],
        )]);
        let cur = set_from_native(&[native(
            "/a.html",
            "OK",
            &[("went green", "PASS"), ("went red", "TIMEOUT")],
        )]);
        let flips = subtest_deltas(&base, &cur);
        assert_eq!(flips.len(), 2);

        assert_eq!(
            flip_section(&flips),
            vec![
                "subtest flips:",
                "  [fixed] /a.html :: went green (FAIL -> PASS)",
                "  [regressed] /a.html :: went red (PASS -> TIMEOUT)",
            ]
        );
        // No flips, no header, no stray lines.
        assert_eq!(flip_section(&[]), Vec::<String>::new());
    }

    #[test]
    fn regressions_and_new_failures_set_exit_1_fixes_alone_do_not() {
        let clean = DiffSummary::default();
        assert_eq!(diff_exit_code(&clean), 0);
        assert_eq!(verdict_line(&clean), "result: no regressions (exit 0)");

        let only_fixed = DiffSummary {
            fixed: vec!["/a.html".into()],
            new_passing: vec!["/b.html".into()],
            ..DiffSummary::default()
        };
        assert_eq!(diff_exit_code(&only_fixed), 0);

        let regressed = DiffSummary {
            regressed: vec!["/a.html".into()],
            ..DiffSummary::default()
        };
        assert_eq!(diff_exit_code(&regressed), 1);
        assert_eq!(
            verdict_line(&regressed),
            "result: 1 regressed, 0 new-failing (exit 1)"
        );

        let both = DiffSummary {
            regressed: vec!["/a.html".into(), "/c.html".into()],
            new_failing: vec!["/b.html".into()],
            ..DiffSummary::default()
        };
        assert_eq!(diff_exit_code(&both), 1);
        assert_eq!(
            verdict_line(&both),
            "result: 2 regressed, 1 new-failing (exit 1)"
        );
    }

    #[test]
    fn whole_summary_is_reproducible_from_the_lib_surface() {
        // The two fixtures the e2e check runs, shrunk to the ids that
        // decide the buckets: a fix, a regression, and a new failure
        // in the wptreport schema the real files use.
        let base = set_from_wptreport(&wptreport_doc(&[
            wpt_entry("/dom/nodes/fixed.html", "OK", &[("now passes", "FAIL")]),
            wpt_entry("/dom/nodes/regressed.html", "OK", &[("one", "PASS")]),
        ]));
        let cur = set_from_wptreport(&wptreport_doc(&[
            wpt_entry("/dom/nodes/fixed.html", "OK", &[("now passes", "PASS")]),
            wpt_entry("/dom/nodes/regressed.html", "OK", &[("one", "FAIL")]),
            wpt_entry("/dom/nodes/new.html", "OK", &[("one", "FAIL")]),
        ]));
        let diff = diff_reports(&base, &cur);
        let gone = disappeared(&base, &cur);
        let flips = subtest_deltas(&base, &cur);

        let mut printed = count_lines(&diff, &gone, &flips);
        printed.extend(test_lines(&diff));
        printed.extend(flip_section(&flips));
        printed.push(verdict_line(&diff));

        assert_eq!(
            printed,
            vec![
                "fixed: 1",
                "regressed: 1",
                "new-failing: 1",
                "new-passing: 0",
                "disappeared: 0",
                "subtest flips: 2",
                "[fixed] /dom/nodes/fixed.html",
                "[regressed] /dom/nodes/regressed.html",
                "[new-failing] /dom/nodes/new.html",
                "subtest flips:",
                "  [fixed] /dom/nodes/fixed.html :: now passes (FAIL -> PASS)",
                "  [regressed] /dom/nodes/regressed.html :: one (PASS -> FAIL)",
                "result: 1 regressed, 1 new-failing (exit 1)",
            ]
        );
        assert_eq!(diff_exit_code(&diff), 1);
    }

    /// A fresh temp dir for `load_report` tests, cleaned up on drop.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let dir =
                std::env::temp_dir().join(format!("bowser_wpt_run_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("temp dir");
            TempDir(dir)
        }

        fn write(&self, name: &str, text: &str) -> std::path::PathBuf {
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

    #[test]
    fn load_report_accepts_both_schemas() {
        let tmp = TempDir::new("diff");

        let native_path = tmp.write("one.json", &native("/a.html", "OK", &[("one", "PASS")]));
        let loaded = load_report(&native_path).expect("native report loads");
        assert_eq!(loaded.set.len(), 1);
        assert!(loaded.set.contains("/a.html"));
        assert_eq!(loaded.skipped_entries, 0);

        let wpt_path = tmp.write(
            "run.json",
            &wptreport_doc(&[
                wpt_entry("/a.html", "OK", &[("one", "PASS")]),
                // A reftest-shaped top-level PASS: green with no subtests.
                wpt_entry("/b.html", "PASS", &[]),
            ]),
        );
        let loaded = load_report(&wpt_path).expect("wptreport loads");
        assert_eq!(loaded.set.len(), 2);
        assert!(loaded.set.contains("/b.html"));
        assert_eq!(loaded.skipped_entries, 0);

        // The two loaded runs compare, so the e2e fixture shape works
        // end to end through the same helpers.
        let native = load_report(&native_path).expect("reload native");
        let wpt = load_report(&wpt_path).expect("reload wptreport");
        let diff = diff_reports(&native.set, &wpt.set);
        assert_eq!(diff.new_passing, vec!["/b.html"]);
        assert_eq!(diff_exit_code(&diff), 0);
    }

    #[test]
    fn load_report_reports_unreadable_and_unparseable_files() {
        let tmp = TempDir::new("diffbad");

        let missing = tmp.0.join("missing.json");
        let err = load_report(&missing).expect_err("missing file");
        assert!(err.contains("cannot read"), "error was: {err}");
        assert!(err.contains("missing.json"), "error was: {err}");

        let garbage_path = tmp.write("garbage.json", "not json at all");
        let err = load_report(&garbage_path).expect_err("garbage file");
        assert!(err.contains("cannot parse"), "error was: {err}");
        assert!(err.contains("garbage.json"), "error was: {err}");
        // Both parse errors are named, so the file can be fixed rather
        // than guessed at.
        assert!(
            err.contains("not a Bowser-native report"),
            "error was: {err}"
        );
        assert!(err.contains("and not a wptreport"), "error was: {err}");
    }

    #[test]
    fn load_report_counts_skipped_wptreport_entries() {
        // An entry in the Bowser-native shape is skipped by the
        // wptreport parser, not reinterpreted (results module docs);
        // the CLI must surface that instead of counting the test
        // absent.
        let tmp = TempDir::new("diffskip");
        let path = tmp.write(
            "mixed.json",
            &wptreport_doc(&[
                wpt_entry("/a.html", "OK", &[("one", "PASS")]),
                native("/b.html", "OK", &[("one", "PASS")]),
            ]),
        );
        let loaded = load_report(&path).expect("document parses");
        assert_eq!(loaded.set.len(), 1);
        assert_eq!(loaded.skipped_entries, 1);
        assert!(!loaded.set.contains("/b.html"));
    }
}
