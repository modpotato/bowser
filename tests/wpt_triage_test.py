"""Unit tests for tools/wpt-triage.py.

Standard library only. Run from the repository root:

    python3 -m unittest discover -s tests -p 'wpt_triage_test.py'
    python3 -m unittest tests/wpt_triage_test.py

(The brief for this file named it `wpt-triage_test.py`; unittest's discovery
loader refuses to import module names that are not Python identifiers
(`unittest.loader.VALID_MODULE_NAME`), so a hyphenated basename can never be
discovered. The underscore spelling keeps the suite runnable both ways.)

The tool is a script, not an importable package member, so it is loaded by
path. Fixtures live under tools/fixtures/wpt-triage/ and are shaped exactly
like the wptreport JSON that `bowser-wpt --output-json` writes
(crates/bowser_wpt/src/results.rs: export_wptreport) plus a matching
expected-failure metadata directory (results.rs: ExpectedMetadata::parse).
"""

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "wpt-triage.py"
FIXTURES = REPO_ROOT / "tools" / "fixtures" / "wpt-triage"
REPORT_PASS = FIXTURES / "report-pass.json"
REPORT_FAIL = FIXTURES / "report-fail.json"
NATIVE_REPORT = FIXTURES / "native-report.json"
METADATA_DIR = FIXTURES / "metadata"


def _load_tool():
    """Import tools/wpt-triage.py by path (it lives outside any package)."""
    spec = importlib.util.spec_from_file_location("wpt_triage_under_test", TOOL_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise AssertionError(f"cannot load {TOOL_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRIAGE = _load_tool()


def run_main(*argv):
    """Call main() with an explicit argv, capturing stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = TRIAGE.main([str(a) for a in argv])
    return rc, out.getvalue(), err.getvalue()


def run_main_metadata(entry, metadata):
    """Run main() on a one-entry report against a one-expectation catalog.

    Returns (rc, stdout, stderr). A scratch directory holds both files, so
    the test needs no fixture of its own.
    """
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp, "report.json")
        report.write_text(json.dumps({"results": [entry]}), encoding="utf-8")
        ini_dir = Path(tmp, "metadata")
        ini_dir.mkdir()
        Path(ini_dir, "a.ini").write_text(
            "".join(f"[{k}]\nexpected: {v}\n" for k, v in metadata.items()),
            encoding="utf-8",
        )
        return run_main(report, "--metadata-dir", ini_dir)


def lines_of(text, prefix):
    """Every output line starting with `prefix`."""
    return [ln for ln in text.splitlines() if ln.startswith(prefix)]


def summary_line(text):
    """The `# files: ...` summary line, as a dict of ints."""
    (line,) = lines_of(text, "# files:")
    counts = {}
    for chunk in line[len("# files:") :].split(","):
        words = chunk.split()
        if len(words) >= 2:
            counts[words[1]] = int(words[0])
    return counts


class GreenTests(unittest.TestCase):
    """is_green: OK/PASS file status plus every subtest PASS."""

    def test_ok_with_all_subtests_passing_is_green(self):
        self.assertTrue(
            TRIAGE.is_green(
                {
                    "status": "OK",
                    "subtests": [
                        {"name": "a", "status": "PASS"},
                        {"name": "b", "status": "PASS"},
                    ],
                }
            )
        )

    def test_ok_with_no_subtests_is_green(self):
        # Mirrors HarnessResult::is_green: an empty subtest list is not a
        # failure, so a top-level OK with nothing reported still passes.
        self.assertTrue(TRIAGE.is_green({"status": "OK", "subtests": []}))
        self.assertTrue(TRIAGE.is_green({"status": "OK"}))
        self.assertTrue(TRIAGE.is_green({"status": "PASS"}))

    def test_pass_without_subtests_is_green(self):
        # Reftest/crashtest entries carry the outcome in the file status.
        self.assertTrue(TRIAGE.is_green({"status": "PASS", "subtests": []}))

    def test_every_other_file_status_is_not_green(self):
        for status in (
            "FAIL",
            "TIMEOUT",
            "ERROR",
            "CRASH",
            "SKIP",
            "PRECONDITION_FAILED",
            "SUBTESTS_UNKNOWN",
            "ok",  # statuses are case sensitive
            "",
            None,
            42,
            ["OK"],
        ):
            with self.subTest(status=status):
                self.assertFalse(TRIAGE.is_green({"status": status, "subtests": []}))

    def test_missing_status_is_not_green(self):
        self.assertFalse(TRIAGE.is_green({"subtests": []}))
        self.assertFalse(TRIAGE.is_green({}))

    def test_any_non_pass_subtest_is_not_green(self):
        for sub_status in ("FAIL", "TIMEOUT", "NOTRUN", "WEIRD", None):
            with self.subTest(sub_status=sub_status):
                self.assertFalse(
                    TRIAGE.is_green(
                        {
                            "status": "OK",
                            "subtests": [
                                {"name": "ok", "status": "PASS"},
                                {"name": "bad", "status": sub_status},
                            ],
                        }
                    )
                )

    def test_subtest_without_status_field_is_not_green(self):
        self.assertFalse(
            TRIAGE.is_green({"status": "OK", "subtests": [{"name": "no status"}]})
        )

    def test_null_or_mistyped_subtests_are_treated_as_empty(self):
        # A JSON null (or a string) must not raise: one malformed entry
        # cannot be allowed to abort triage of the whole run.
        self.assertTrue(TRIAGE.is_green({"status": "OK", "subtests": None}))
        self.assertTrue(TRIAGE.is_green({"status": "OK", "subtests": "nope"}))
        self.assertTrue(TRIAGE.is_green({"status": "OK", "subtests": {}}))

    def test_non_object_subtest_is_not_green(self):
        self.assertFalse(TRIAGE.is_green({"status": "OK", "subtests": [None]}))


class SkipTests(unittest.TestCase):
    """is_skip mirrors results.rs HarnessStatus::is_skip.

    Both "SKIP" (bowser's export, for every TestOutcome::Skipped) and
    "PRECONDITION_FAILED" (an upstream `wpt run --log-wptreport` entry
    whose page declared its preconditions unmet) mean the test did not
    run: neutral on every side, never a new failure.
    """

    def test_skip_status_is_skip(self):
        self.assertTrue(TRIAGE.is_skip({"status": "SKIP"}))

    def test_precondition_failed_is_skip(self):
        # The single classification point the Rust runner and the
        # wptreport import path share (classify_harness_result routes it
        # to TestOutcome::Skipped); the Python mirror must not turn it
        # into a phantom NEWF line.
        self.assertTrue(TRIAGE.is_skip({"status": "PRECONDITION_FAILED"}))

    def test_everything_else_is_not_skip(self):
        for status in (
            "OK",
            "PASS",
            "FAIL",
            "TIMEOUT",
            "ERROR",
            "SUBTESTS_UNKNOWN",
            "skip",
            "precondition_failed",
            None,
            0,
        ):
            with self.subTest(status=status):
                self.assertFalse(TRIAGE.is_skip({"status": status}))

    def test_a_catalogued_skip_stays_neutral(self):
        # exp is not None, but the entry is a skip: it must land in the
        # skip bucket, not expected-fail / fixed / changed. Mirror of
        # is_expected_failure's "skips ... never match".
        rc, out, err = run_main_metadata(
            {"test": "/s.html", "status": "PRECONDITION_FAILED", "subtests": []},
            {"s.html": "FAIL"},
        )
        self.assertIn(rc, (0, 1))
        self.assertEqual(lines_of(out, "NEWF:"), [])
        self.assertEqual(lines_of(out, "FIXED:"), [])
        self.assertEqual(lines_of(out, "CHANGED:"), [])
        counts = summary_line(out)
        self.assertEqual(counts["skip"], 1)
        self.assertEqual(
            counts["total"],
            counts["green"]
            + counts["new-fail"]
            + counts["expected-fail"]
            + counts["fixed"]
            + counts["changed-vs-catalog"]
            + counts["skip"],
        )

    def test_missing_status_is_not_skip(self):
        self.assertFalse(TRIAGE.is_skip({}))


class CoveredTests(unittest.TestCase):
    """is_covered mirrors runner::is_expected_failure."""

    def test_expected_fail_matches_a_non_green_harness_run(self):
        self.assertTrue(
            TRIAGE.is_covered({"status": "OK", "subtests": [{"status": "FAIL"}]}, "FAIL")
        )
        self.assertTrue(TRIAGE.is_covered({"status": "FAIL", "subtests": []}, "FAIL"))

    def test_expected_fail_does_not_match_a_green_run(self):
        self.assertFalse(TRIAGE.is_covered({"status": "OK", "subtests": []}, "FAIL"))
        self.assertFalse(
            TRIAGE.is_covered(
                {"status": "OK", "subtests": [{"status": "PASS"}]}, "FAIL"
            )
        )
        self.assertFalse(TRIAGE.is_covered({"status": "PASS"}, "FAIL"))

    def test_expected_fail_does_not_match_other_outcomes(self):
        # Timeouts, errors, crashes, skips and indeterminate statuses each
        # have their own meaning; only FAIL covers them.
        for status in ("TIMEOUT", "ERROR", "CRASH", "SKIP", "PRECONDITION_FAILED", "WEIRD"):
            with self.subTest(status=status):
                self.assertFalse(TRIAGE.is_covered({"status": status}, "FAIL"))

    def test_expected_timeout_matches_timeout_only(self):
        self.assertTrue(TRIAGE.is_covered({"status": "TIMEOUT"}, "TIMEOUT"))
        for status in ("OK", "PASS", "FAIL", "ERROR", "SKIP"):
            with self.subTest(status=status):
                self.assertFalse(TRIAGE.is_covered({"status": status}, "TIMEOUT"))

    def test_expected_error_matches_error_only(self):
        self.assertTrue(TRIAGE.is_covered({"status": "ERROR"}, "ERROR"))
        for status in ("OK", "PASS", "FAIL", "TIMEOUT", "SKIP"):
            with self.subTest(status=status):
                self.assertFalse(TRIAGE.is_covered({"status": status}, "ERROR"))

    def test_unknown_expectation_covers_nothing(self):
        for expected in ("PASS", "CRASH", "OK", "", "fail", None):
            with self.subTest(expected=expected):
                self.assertFalse(
                    TRIAGE.is_covered({"status": "FAIL"}, expected)
                )


class SubtestCountTests(unittest.TestCase):
    def test_counts_every_bucket(self):
        entry = {
            "status": "OK",
            "subtests": [
                {"name": "a", "status": "PASS"},
                {"name": "b", "status": "PASS"},
                {"name": "c", "status": "FAIL"},
                {"name": "d", "status": "TIMEOUT"},
                {"name": "e", "status": "NOTRUN"},
                {"name": "f", "status": "WEIRD"},
                {"name": "g"},
            ],
        }
        self.assertEqual(
            TRIAGE.subtest_counts(entry),
            {"pass": 2, "fail": 1, "timeout": 1, "notrun": 1, "other": 2},
        )

    def test_empty_and_missing_subtests_count_zero(self):
        zero = {"pass": 0, "fail": 0, "timeout": 0, "notrun": 0, "other": 0}
        self.assertEqual(TRIAGE.subtest_counts({"status": "OK"}), zero)
        self.assertEqual(TRIAGE.subtest_counts({"status": "OK", "subtests": []}), zero)
        self.assertEqual(TRIAGE.subtest_counts({"status": "OK", "subtests": None}), zero)


class FailingSubtestTests(unittest.TestCase):
    def test_every_non_pass_subtest_is_reported(self):
        entry = {
            "status": "OK",
            "subtests": [
                {"name": "ok", "status": "PASS"},
                {"name": "f", "status": "FAIL"},
                {"name": "t", "status": "TIMEOUT"},
                {"name": "n", "status": "NOTRUN"},
                {"name": "u", "status": "WEIRD"},
                {"name": "m"},
            ],
        }
        names = [s.get("name") for s in TRIAGE.failing_subtests(entry)]
        # An unknown or absent status keeps the file from being green, so it
        # must surface as a NEWF-SUB line rather than vanish behind fail=0.
        self.assertEqual(names, ["f", "t", "n", "u", "m"])

    def test_no_subtests_means_nothing_failing(self):
        self.assertEqual(TRIAGE.failing_subtests({"status": "OK"}), [])
        self.assertEqual(TRIAGE.failing_subtests({"status": "OK", "subtests": []}), [])


class MetadataTests(unittest.TestCase):
    def test_reads_the_fixture_catalog(self):
        metadata = TRIAGE.load_metadata_dir(str(METADATA_DIR))
        self.assertEqual(len(metadata), 8)
        # A leading "/" in the section name is stripped; "=" works as well
        # as ":"; keys other than `expected` are ignored.
        self.assertEqual(metadata["dom/nodes/catalogued.html"], "FAIL")
        self.assertEqual(metadata["dom/nodes/catalogued-timeout.html"], "TIMEOUT")
        self.assertEqual(metadata["dom/nodes/fixed.html"], "FAIL")
        self.assertEqual(metadata["dom/nodes/meta-only.html"], "FAIL")
        # Nested files are found, matching bowser-wpt's recursive walk.
        self.assertEqual(
            metadata["css/css-transforms/2d-rotate-001.html"], "FAIL"
        )

    def test_missing_directory_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "no-such-dir")
            self.assertEqual(TRIAGE.load_metadata_dir(missing), {})

    def test_a_file_path_is_not_a_directory(self):
        self.assertEqual(TRIAGE.load_metadata_dir(str(METADATA_DIR / "dom.ini")), {})

    def test_ignores_non_ini_comments_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.ini").write_text(
                "# a comment\n"
                "; another comment\n"
                "\n"
                "[x.html]\n"
                "expected: ERROR\n"
                "bug: https://example.com/1\n"
                "flavor: spicy\n",
                encoding="utf-8",
            )
            Path(tmp, "notes.txt").write_text(
                "[ignored.html]\nexpected: FAIL\n", encoding="utf-8"
            )
            self.assertEqual(TRIAGE.load_metadata_dir(tmp), {"x.html": "ERROR"})

    def test_key_value_before_any_section_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.ini").write_text(
                "expected: FAIL\n[x.html]\nexpected: TIMEOUT\n", encoding="utf-8"
            )
            self.assertEqual(TRIAGE.load_metadata_dir(tmp), {"x.html": "TIMEOUT"})

    def test_expected_without_a_value_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.ini").write_text("[x.html]\nexpected:\n", encoding="utf-8")
            self.assertEqual(TRIAGE.load_metadata_dir(tmp), {})

    def test_recurses_and_merges_in_sorted_path_order(self):
        # Later files win on duplicate ids, and "later" is whole-tree sorted
        # path order -- the same order bowser-wpt's load_metadata merges in.
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "sub").mkdir()
            Path(tmp, "sub", "a.ini").write_text(
                "[x.html]\nexpected: FAIL\n", encoding="utf-8"
            )
            Path(tmp, "z.ini").write_text(
                "[x.html]\nexpected: TIMEOUT\n", encoding="utf-8"
            )
            # "…/sub/a.ini" sorts before "…/z.ini", so z.ini wins.
            self.assertEqual(TRIAGE.load_metadata_dir(tmp), {"x.html": "TIMEOUT"})

    def test_duplicate_ids_in_one_file_keep_the_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.ini").write_text(
                "[x.html]\nexpected: FAIL\n[x.html]\nexpected: ERROR\n",
                encoding="utf-8",
            )
            self.assertEqual(TRIAGE.load_metadata_dir(tmp), {"x.html": "ERROR"})


class FixtureShapeTests(unittest.TestCase):
    """The fixtures must stay byte-shaped like the real wptreport export."""

    def _load(self, path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def test_reports_are_wptreport_documents(self):
        for path in (REPORT_PASS, REPORT_FAIL):
            with self.subTest(path=path.name):
                doc = self._load(path)
                self.assertIn("run_info", doc)
                self.assertIsInstance(doc["results"], list)
                for entry in doc["results"]:
                    self.assertIsInstance(entry["test"], str)
                    self.assertIsInstance(entry["status"], str)
                    self.assertIn("subtests", entry)
                    # export_wptreport always emits these two.
                    self.assertEqual(entry["subsuite"], "")
                    self.assertEqual(entry["known_intermittent"], [])
                    for sub in entry["subtests"]:
                        self.assertIsInstance(sub["name"], str)
                        # A status is optional: report-fail.json deliberately
                        # carries one subtest without it, to pin that a
                        # half-formed subtest counts as non-green instead of
                        # crashing the tool.
                        if "status" in sub:
                            self.assertIsInstance(sub["status"], str)

    def test_a_subtest_may_omit_its_status(self):
        doc = self._load(REPORT_FAIL)
        subtest = doc["results"][2]["subtests"][-1]
        self.assertEqual(subtest["name"], "status field dropped")
        self.assertNotIn("status", subtest)

    def test_native_fixture_uses_the_other_schema(self):
        # Deliberately the driver's native per-test shape, so the tool's
        # schema-mismatch diagnostic has something to reject.
        doc = self._load(NATIVE_REPORT)
        self.assertIn("harness_status", doc)
        self.assertIn("tests", doc)
        self.assertNotIn("results", doc)

    def test_fail_fixture_covers_the_cases_the_tool_must_handle(self):
        doc = self._load(REPORT_FAIL)
        by_test = {e["test"]: e for e in doc["results"]}
        self.assertEqual(by_test["/dom/nodes/watchdog.html"]["status"], "TIMEOUT")
        self.assertTrue(
            by_test["/dom/nodes/watchdog.html"]["message"].startswith(
                TRIAGE.WATCHDOG_PREFIX
            )
        )
        self.assertEqual(
            [s["status"] for s in by_test["/dom/nodes/subtest-failure.html"]["subtests"]],
            ["PASS", "FAIL"],
        )


class MainPassTests(unittest.TestCase):
    def test_pass_fixture_triages_clean(self):
        rc, out, err = run_main(REPORT_PASS)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        counts = summary_line(out)
        self.assertEqual(counts["total"], 6)
        self.assertEqual(counts["green"], 3)
        self.assertEqual(counts["new-fail"], 0)
        self.assertEqual(counts["skip"], 1)
        # The catalogued PASS is the only "fixed" entry.
        self.assertEqual(counts["fixed"], 1)
        self.assertEqual(lines_of(out, "NEWF:"), [])
        self.assertEqual(lines_of(out, "NEWF-SUB:"), [])
        self.assertEqual(len(lines_of(out, "FIXED:")), 1)
        self.assertIn("2d-rotate-001.html", lines_of(out, "FIXED:")[0])

    def test_summary_counts_are_self_consistent(self):
        for path in (REPORT_PASS, REPORT_FAIL):
            with self.subTest(path=path.name):
                rc, out, _ = run_main(path)
                counts = summary_line(out)
                self.assertEqual(
                    counts["total"],
                    counts["green"]
                    + counts["new-fail"]
                    + counts["expected-fail"]
                    + counts["fixed"]
                    + counts["changed-vs-catalog"]
                    + counts["skip"],
                )

    def test_subtest_totals_are_reported(self):
        _, out, _ = run_main(REPORT_PASS)
        (line,) = lines_of(out, "# subtests:")
        self.assertEqual(line, "# subtests: 2 pass, 1 not-pass")


class MainFailTests(unittest.TestCase):
    def test_fail_fixture_exits_one(self):
        rc, out, _ = run_main(REPORT_FAIL)
        self.assertEqual(rc, 1)
        # Without a catalog there are five: subtest-failure, the unknown
        # subtest statuses, the watchdog timeout, the reftest FAIL, and
        # meta-only.html -- the last needs the .ini catalog to be classified,
        # which is the point of --metadata-dir (see the metadata test below).
        self.assertEqual(len(lines_of(out, "NEWF:")), 5)

    def test_subtest_level_failure_is_detail_reported(self):
        _, out, _ = run_main(REPORT_FAIL)
        subs = lines_of(out, "NEWF-SUB:")
        self.assertIn(
            "NEWF-SUB: /dom/nodes/subtest-failure.html :: fails status=FAIL", subs
        )

    def test_unknown_subtest_statuses_are_detail_reported(self):
        # Not in BAD_SUBTEST, but they still make the file non-green, so they
        # must not disappear from the report.
        _, out, _ = run_main(REPORT_FAIL)
        subs = lines_of(out, "NEWF-SUB:")
        self.assertIn(
            "NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: "
            "never reported status=NOTRUN",
            subs,
        )
        self.assertIn(
            "NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: "
            "future status status=WEIRD",
            subs,
        )
        self.assertIn(
            "NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: "
            "status field dropped status=None",
            subs,
        )

    def test_watchdog_timeouts_are_flagged_as_environmental(self):
        _, out, _ = run_main(REPORT_FAIL)
        (line,) = [ln for ln in lines_of(out, "NEWF:") if "watchdog.html" in ln]
        self.assertIn("env=watchdog", line)
        self.assertIn("file=TIMEOUT", line)

    def test_harness_failures_are_flagged_as_real(self):
        _, out, _ = run_main(REPORT_FAIL)
        (line,) = [ln for ln in lines_of(out, "NEWF:") if "subtest-failure.html" in ln]
        self.assertIn("env=harness", line)
        self.assertIn("pass=1 fail=1", line)

    def test_catalogued_entries_are_not_new_failures(self):
        _, out, _ = run_main(REPORT_FAIL, "--metadata-dir", METADATA_DIR)
        newf = lines_of(out, "NEWF:")
        self.assertFalse(any("catalogued.html" in ln for ln in newf))
        counts = summary_line(out)
        # Four entries are catalogued; one of them (changed.html) no longer
        # matches its expectation, so it is reported as changed-vs-catalog and
        # counted there instead -- the buckets partition the run rather than
        # overlapping.
        self.assertEqual(counts["expected-fail"], 3)
        self.assertEqual(counts["changed-vs-catalog"], 1)
        self.assertEqual(counts["expected-fail"] + counts["changed-vs-catalog"], 4)

    def test_fixed_and_changed_entries_are_reported(self):
        _, out, _ = run_main(REPORT_FAIL, "--metadata-dir", METADATA_DIR)
        fixed = lines_of(out, "FIXED:")
        changed = lines_of(out, "CHANGED:")
        self.assertEqual(len(fixed), 2)
        self.assertEqual(len(changed), 1)
        self.assertTrue(any("fixed.html" in ln for ln in fixed))
        self.assertTrue(any("meta-changed.html" in ln for ln in fixed))
        self.assertIn("expected=FAIL actual=ERROR", changed[0])
        self.assertIn("changed.html", changed[0])

    def test_metadata_dir_fills_in_unannotated_entries(self):
        # report-fail.json carries no "expected" key on meta-only.html /
        # meta-changed.html / manual.html: only the .ini catalog can classify
        # them, which is what --metadata-dir is for.
        _, without, _ = run_main(REPORT_FAIL)
        _, with_md, _ = run_main(REPORT_FAIL, "--metadata-dir", METADATA_DIR)
        self.assertTrue(
            any("meta-only.html" in ln for ln in lines_of(without, "NEWF:"))
        )
        self.assertFalse(
            any("meta-only.html" in ln for ln in lines_of(with_md, "NEWF:"))
        )
        self.assertEqual(summary_line(with_md)["new-fail"], 4)
        self.assertEqual(summary_line(without)["new-fail"], 5)

    def test_equals_form_of_metadata_dir_is_accepted(self):
        _, out, _ = run_main(REPORT_FAIL, f"--metadata-dir={METADATA_DIR}")
        self.assertEqual(summary_line(out)["new-fail"], 4)

    def test_metadata_dir_is_announced(self):
        _, out, _ = run_main(REPORT_FAIL, "--metadata-dir", METADATA_DIR)
        (line,) = lines_of(out, "# metadata:")
        self.assertIn("8 expectation(s)", line)


class MainEdgeCaseTests(unittest.TestCase):
    def _write(self, tmp, name, text):
        path = Path(tmp, name)
        path.write_text(text, encoding="utf-8")
        return path

    def test_empty_results_is_not_an_error(self):
        # Zero tests must not divide by zero, crash, or read as a failure.
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "empty.json", '{"run_info": {}, "results": []}')
            rc, out, err = run_main(path)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertEqual(summary_line(out)["total"], 0)
        self.assertIn("# subtests: 0 pass, 0 not-pass", out)

    def test_missing_metadata_dir_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, err = run_main(
                REPORT_FAIL, "--metadata-dir", os.path.join(tmp, "nope")
            )
        self.assertIn(rc, (0, 1))  # triage still ran
        self.assertEqual(err, "")
        self.assertIn("0 expectation(s)", out)

    def test_malformed_entries_are_skipped_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                "mixed.json",
                json.dumps(
                    {
                        "results": [
                            "not an object",
                            {"status": "OK", "subtests": []},
                            {"test": "/ok.html", "status": "OK", "subtests": []},
                        ]
                    }
                ),
            )
            rc, out, err = run_main(path)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("# malformed entries skipped: 1", out)
        # The entry with no "test" still triages; it just has no name.
        self.assertEqual(summary_line(out)["total"], 2)

    def test_null_subtests_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                "null.json",
                '{"results": [{"test": "/a.html", "status": "OK", "subtests": null}]}',
            )
            rc, out, _ = run_main(path)
        self.assertEqual(rc, 0)
        self.assertEqual(summary_line(out)["green"], 1)

    def test_rejects_native_schema_report(self):
        rc, out, err = run_main(NATIVE_REPORT)
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("Bowser-native", err)

    def test_rejects_missing_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, _, err = run_main(os.path.join(tmp, "nope.json"))
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", err)

    def test_rejects_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "bad.json", "not json at all")
            rc, _, err = run_main(path)
        self.assertEqual(rc, 2)
        self.assertIn("not valid JSON", err)

    def test_rejects_report_too_deeply_nested_to_decode(self):
        # 100k nested arrays overflow the JSON decoder's stack. Without the
        # RecursionError arm the interpreter dies with exit code 1 -- the
        # code that means "new failures found", which a gate would read as
        # a clean triage of a crashed run. The exit contract says an
        # input that cannot be triaged is "2".
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp, "deep.json", '{"results": ' + "[" * 100000 + "]" * 100000 + "}"
            )
            rc, out, err = run_main(path)
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("too deeply nested", err)

    def test_rejects_non_object_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "arr.json", "[]")
            rc, _, err = run_main(path)
        self.assertEqual(rc, 2)
        self.assertIn("must be a JSON object", err)

    def test_rejects_missing_results_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "obj.json", '{"run_info": {}}')
            rc, _, err = run_main(path)
        self.assertEqual(rc, 2)
        self.assertIn('no "results" array', err)

    def test_rejects_non_array_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "obj.json", '{"results": {}}')
            rc, _, err = run_main(path)
        self.assertEqual(rc, 2)
        self.assertIn("must be an array", err)

    def test_rejects_unknown_option(self):
        rc, _, err = run_main(REPORT_PASS, "--metadata-dr", METADATA_DIR)
        self.assertEqual(rc, 2)
        self.assertIn("unknown option: --metadata-dr", err)

    def test_rejects_metadata_dir_without_a_value(self):
        rc, _, err = run_main(REPORT_PASS, "--metadata-dir")
        self.assertEqual(rc, 2)
        self.assertIn("--metadata-dir needs a directory", err)

    def test_rejects_extra_positional_argument(self):
        rc, _, err = run_main(REPORT_PASS, REPORT_FAIL)
        self.assertEqual(rc, 2)
        self.assertIn("unexpected extra argument", err)

    def test_no_arguments_is_a_usage_error(self):
        rc, out, err = run_main()
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("need a report path", err)

    def test_help_exits_zero_and_documents_the_flags(self):
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                rc, out, err = run_main(flag)
                self.assertEqual(rc, 0)
                self.assertEqual(err, "")
                self.assertIn("--metadata-dir DIR", out)
                self.assertIn("Exit status", out)

    def test_help_wins_over_other_arguments(self):
        rc, out, _ = run_main("--metadata-dir", METADATA_DIR, "--help")
        self.assertEqual(rc, 0)
        self.assertIn("Usage:", out)


if __name__ == "__main__":
    unittest.main()
