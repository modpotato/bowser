#!/usr/bin/env python3
"""wpt-triage.py: triage a bowser-wpt wptreport JSON against the expected-failure catalog.

Usage:
    python3 tools/wpt-triage.py <report.json> [--metadata-dir DIR]
    python3 tools/wpt-triage.py --help

Arguments:
    <report.json>        wptreport JSON written by `bowser-wpt --output-json FILE`.
    --metadata-dir DIR   directory of expected-failure `*.ini` files, loaded
                         recursively in sorted path order (later files win on
                         duplicate test ids, like bowser-wpt's load_metadata).
                         A missing directory is not an error: it just means no
                         expectations. Only entries that carry no `"expected"`
                         key in the report are looked up here.
    -h, --help           print this text and exit 0.

Reads the wptreport JSON produced by `bowser-wpt --output-json` (run with
`--metadata-dir` so entries covered by the expected-failure catalog carry an
`"expected"` key) and prints plain, greppable lines:

    NEWF:     test file with a bad outcome and NO "expected" key (a new
              failure: the tail of the run).
    NEWF-SUB: one failing subtest of a NEWF file (subtest detail).
    FIXED:    test file WITH an "expected" key whose outcome is now green
              (catalog removal candidate).
    CHANGED:  test file WITH an "expected" key whose actual file status no
              longer matches the catalogued status (catalog maintenance).

Semantics mirror crates/bowser_wpt: a testharness file is green iff its
status is OK/PASS and every subtest passes. Bad file statuses are anything
else except SKIP and PRECONDITION_FAILED -- both neutral: they say the
test did not run (mirror of results.rs HarnessStatus::is_skip, the one
classification point the runner and the wptreport import path share;
bowser's own export folds them into SKIP). Bad subtest statuses are
anything other than PASS -- FAIL, TIMEOUT, NOTRUN, and unknown statuses
alike, since any of them makes the file non-green. An "expected" key always
marks catalog coverage, even when the outcome is green.

A NEWF file whose message starts with "runner watchdog expired" is flagged
env=watchdog (runner-side kill, likely timing/environment); env=harness
otherwise (the page itself failed: likely a real bug).

The summary line's buckets partition the run (they sum to the total): a
catalogued entry whose outcome no longer matches its expectation counts as
changed-vs-catalog, not as expected-fail.

Exit status: 0 when there are no new failures, 1 when there are, 2 when the
input cannot be triaged (bad usage, unreadable or malformed report --
including a document too deeply nested for the JSON decoder -- or a
Bowser-native per-test report passed by mistake -- this tool reads the
wptreport export, not the driver's native `harness_status`/`tests` schema).

`main(argv)` returns that status instead of exiting so it can be unit-tested;
the script itself exits with it.
"""

import json
import os
import re
import sys

GOOD_FILE = {"OK", "PASS"}
WATCHDOG_PREFIX = "runner watchdog expired"

USAGE = "usage: python3 tools/wpt-triage.py <report.json> [--metadata-dir DIR]"


def _status(entry):
    """The entry's file status, or None when it is absent or mistyped.

    Every classifier goes through here: a missing or non-string `status`
    must read as "unknown", never raise, so one malformed entry cannot
    abort triage of the rest of the run.
    """
    status = entry.get("status")
    return status if isinstance(status, str) else None


def _subtests(entry):
    """The entry's subtest list; [] when absent, JSON null, or mistyped."""
    subs = entry.get("subtests")
    return subs if isinstance(subs, list) else []


def _subtest_status(sub):
    """One subtest's status, or None when absent or mistyped."""
    status = sub.get("status") if isinstance(sub, dict) else None
    return status if isinstance(status, str) else None


def is_green(entry):
    status = _status(entry)
    if status not in GOOD_FILE:
        return False
    return all(_subtest_status(s) == "PASS" for s in _subtests(entry))


def is_skip(entry):
    """Both statuses that mean "the test did not run": neutral, never a
    failure and never an expected-fail.

    Mirror of results.rs HarnessStatus::is_skip, which is the single
    classification point the live runner and the wptreport import path
    share. "SKIP" is what bowser's export writes for every
    TestOutcome::Skipped; "PRECONDITION_FAILED" is what an upstream
    `wpt run --log-wptreport` can carry where the page declared its
    preconditions unmet. Both sides agree it is a skip there too: a
    PRECONDITION_FAILED entry must not surface as a phantom new failure.
    """
    return _status(entry) in ("SKIP", "PRECONDITION_FAILED")


def is_covered(entry, expected):
    """Mirror runner::is_expected_failure: does the actual outcome match the
    catalogued expectation? Only FAIL, TIMEOUT, ERROR exist in the catalog."""
    status = _status(entry)
    if expected == "FAIL":
        # testharness: harness OK/FAIL and not green (incl. OK with failing
        # subtests); reftest/crashtest: status FAIL. A genuinely unknown
        # status is indeterminate and never counts as "failed as expected".
        return status in ("OK", "FAIL") and not is_green(entry)
    if expected == "TIMEOUT":
        # Both harness-reported TIMEOUT and the runner watchdog (DriverTimeout)
        # export as file status TIMEOUT; the message distinguishes them.
        return status == "TIMEOUT"
    if expected == "ERROR":
        return status == "ERROR"
    return False


def subtest_counts(entry):
    counts = {"pass": 0, "fail": 0, "timeout": 0, "notrun": 0, "other": 0}
    for s in _subtests(entry):
        st = _subtest_status(s)
        if st == "PASS":
            counts["pass"] += 1
        elif st == "FAIL":
            counts["fail"] += 1
        elif st == "TIMEOUT":
            counts["timeout"] += 1
        elif st == "NOTRUN":
            counts["notrun"] += 1
        else:
            counts["other"] += 1
    return counts


def failing_subtests(entry):
    """Every subtest that keeps the file from being green.

    Unlike is_green this is not a fixed status set: every status other than
    PASS counts, so a half-formed subtest (no status at all) or a status the
    runner grows later still shows up as a NEWF-SUB line instead of vanishing
    behind fail=0.
    """
    return [s for s in _subtests(entry) if _subtest_status(s) != "PASS"]


def _ini_files(d):
    """Every `*.ini` beneath `d` in sorted path order.

    Sorted across the whole tree (not per directory) because that is the
    order bowser-wpt's load_metadata merges in, so duplicate test ids
    resolve to the same file in both tools.
    """
    found = []
    for root, _dirs, files in os.walk(d):
        for fn in files:
            if fn.endswith(".ini"):
                found.append(os.path.join(root, fn))
    found.sort()
    return found


def load_metadata_dir(d):
    """Minimal mirror of ExpectedMetadata::parse: section names with a
    leading '/' stripped, 'expected: STATUS' per section.

    A missing (or non-directory) `d` yields {}, matching bowser-wpt's
    load_metadata where an absent directory simply means no expectations.
    Unreadable or non-UTF-8 files propagate OSError/UnicodeDecodeError so
    main can report them instead of half-triaging against a partial catalog.
    """
    expected = {}
    sec_re = re.compile(r"^\[(.+)\]$")
    for path in _ini_files(d):
        pending = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith(";"):
                    continue
                m = sec_re.match(line)
                if m:
                    name = m.group(1).strip().lstrip("/")
                    pending = name or None
                    continue
                if pending is None:
                    continue
                if ":" in line or "=" in line:
                    i = min((line.find(c) for c in ":=" if c in line))
                    key, val = line[:i].strip(), line[i + 1 :].strip()
                    if key == "expected" and val:
                        expected[pending] = val
    return expected


def _usage_error(msg):
    print(f"wpt-triage: {msg}", file=sys.stderr)
    print(USAGE, file=sys.stderr)
    print("try --help for the full description", file=sys.stderr)
    return 2


def _parse_args(argv):
    """Parse the CLI into (report_path, metadata_dir) or return an error
    message string. Hand-rolled to keep the documented surface: unknown
    options are rejected rather than silently ignored (a typo such as
    `--metadata-dir` misspelled used to triage against no catalog at all).
    """
    path = None
    metadata_dir = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--metadata-dir":
            if i + 1 >= len(argv):
                return None, None, "--metadata-dir needs a directory"
            metadata_dir = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--metadata-dir="):
            metadata_dir = arg.split("=", 1)[1]
            if not metadata_dir:
                return None, None, "--metadata-dir needs a directory"
            i += 1
            continue
        if arg.startswith("-") and arg != "-":
            return None, None, f"unknown option: {arg}"
        if path is not None:
            return None, None, f"unexpected extra argument: {arg}"
        path = arg
        i += 1
    if path is None:
        return None, None, "need a report path"
    return path, metadata_dir, None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    if any(a in ("-h", "--help") for a in argv):
        print(__doc__.strip())
        return 0

    path, metadata_dir, err = _parse_args(argv)
    if err is not None:
        return _usage_error(err)

    metadata = {}
    if metadata_dir is not None:
        try:
            metadata = load_metadata_dir(metadata_dir)
        except (OSError, UnicodeDecodeError) as e:
            print(
                f"wpt-triage: cannot load metadata from {metadata_dir}: {e}",
                file=sys.stderr,
            )
            return 2

    try:
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
    except OSError as e:
        print(f"wpt-triage: cannot read {path}: {e}", file=sys.stderr)
        return 2
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"wpt-triage: {path} is not valid JSON: {e}", file=sys.stderr)
        return 2
    except RecursionError:
        # A pathologically nested document (tens of thousands of open
        # brackets) overflows the JSON decoder's stack. That is an
        # unreadable report, which the exit contract buckets as "2"; an
        # unhandled exception here would instead kill the interpreter
        # with its own exit code 1 -- this tool's "new failures found".
        print(
            f"wpt-triage: {path} is too deeply nested to decode as JSON",
            file=sys.stderr,
        )
        return 2

    if not isinstance(report, dict):
        print(
            f"wpt-triage: {path}: report must be a JSON object, got "
            f"{type(report).__name__}",
            file=sys.stderr,
        )
        return 2
    results = report.get("results")
    if results is None:
        # The driver's native per-test schema is a different document; say
        # so instead of reporting a bogus "0 files, all green".
        if "harness_status" in report or "tests" in report:
            print(
                f"wpt-triage: {path}: this is a Bowser-native per-test report "
                '("harness_status"/"tests"); wpt-triage reads the wptreport '
                "written by `bowser-wpt --output-json FILE`",
                file=sys.stderr,
            )
        else:
            print(
                f'wpt-triage: {path}: report has no "results" array',
                file=sys.stderr,
            )
        return 2
    if not isinstance(results, list):
        print(
            f'wpt-triage: {path}: report "results" must be an array, got '
            f"{type(results).__name__}",
            file=sys.stderr,
        )
        return 2

    entries = [e for e in results if isinstance(e, dict)]
    malformed = len(results) - len(entries)

    newf, fixed, changed, skipped, green, cataloged = [], [], [], [], [], []
    total_bad_subtests = 0
    total_pass_subtests = 0

    for entry in entries:
        test = entry.get("test")
        if not isinstance(test, str) or not test:
            test = "?"
        exp = entry.get("expected")
        if not isinstance(exp, str) or not exp:
            exp = metadata.get(test.lstrip("/")) or None
        c = subtest_counts(entry)
        total_pass_subtests += c["pass"]
        total_bad_subtests += c["fail"] + c["timeout"] + c["notrun"] + c["other"]

        if is_skip(entry):
            skipped.append(entry)
            continue
        if exp is not None and is_green(entry):
            fixed.append((test, entry, exp))
            continue
        if exp is not None:
            cataloged.append(entry)
            if not is_covered(entry, exp):
                changed.append((test, entry, exp))
            continue
        # No catalog coverage: bad file status, or bad subtests in a good file.
        if _status(entry) not in GOOD_FILE or failing_subtests(entry):
            newf.append((test, entry))
            continue
        green.append(entry)

    n_files = len(entries)
    print(f"# wpt triage: {path}")
    if metadata_dir is not None:
        print(f"# metadata: {len(metadata)} expectation(s) from {metadata_dir}")
    if malformed:
        print(f"# malformed entries skipped: {malformed}")
    # `cataloged` is a superset of `changed` (a CHANGED entry is a catalogued
    # entry whose outcome no longer matches), so report the buckets as a
    # partition: a changed-vs-catalog entry needs catalog maintenance and must
    # not also inflate the reassuring "expected-fail" count. The six buckets
    # then sum to the total, which is what makes the line checkable at a
    # glance.
    n_expected_fail = len(cataloged) - len(changed)
    print(
        f"# files: {n_files} total, {len(green)} green, {len(newf)} new-fail, "
        f"{n_expected_fail} expected-fail, {len(fixed)} fixed, "
        f"{len(changed)} changed-vs-catalog, {len(skipped)} skip"
    )
    print(
        f"# subtests: {total_pass_subtests} pass, {total_bad_subtests} not-pass"
    )

    for test, entry in newf:
        c = subtest_counts(entry)
        msg = entry.get("message")
        msg = msg if isinstance(msg, str) else ""
        env = "watchdog" if msg.startswith(WATCHDOG_PREFIX) else "harness"
        print(
            f"NEWF: {test} file={_status(entry)} expected=none "
            f"pass={c['pass']} fail={c['fail']} timeout={c['timeout']} "
            f"notrun={c['notrun']} env={env}"
        )
        for s in failing_subtests(entry):
            name = s.get("name") if isinstance(s, dict) else None
            print(
                f"NEWF-SUB: {test} :: {name} "
                f"status={_subtest_status(s)}"
            )

    for test, entry, exp in fixed:
        c = subtest_counts(entry)
        nsub = sum(c.values())
        print(
            f"FIXED: {test} expected={exp} now={_status(entry)} "
            f"subtests={nsub} all-pass"
        )

    for test, entry, exp in changed:
        c = subtest_counts(entry)
        print(
            f"CHANGED: {test} expected={exp} actual={_status(entry)} "
            f"pass={c['pass']} fail={c['fail']} timeout={c['timeout']} "
            f"notrun={c['notrun']}"
        )

    return 1 if newf else 0


if __name__ == "__main__":
    sys.exit(main())
