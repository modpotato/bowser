# Triaging a WPT run

`tools/wpt-triage.py` reads the wptreport JSON a run produces and answers
one question fast: *what is new, and what needs catalog maintenance?*
This note is the operating manual: how to invoke it, what its categories
mean, how its semantics line up with `crates/bowser_wpt`, how to read a
run-to-run diff with `report_diff.rs`, and the loop a wave should follow.

The canonical status logic lives in Rust and the tool mirrors it
deliberately:

| Concept | Rust source of truth | Python mirror |
| --- | --- | --- |
| green | `results.rs` `HarnessResult::is_green`: top-level `OK`/`PASS` **and** every subtest `PASS`; an empty subtest list is a pass | `is_green` |
| skip | `results.rs` `HarnessStatus::is_skip`: `PRECONDITION_FAILED` only — the one classification point the live runner (`runner.rs` `classify_harness_result`) and the wptreport import path share | `is_skip`: both `SKIP` and `PRECONDITION_FAILED` (see below) |
| expected-fail | `runner.rs` `is_expected_failure` over `TestOutcome` | `is_covered(entry, expected)` over the serialized entry |

## Invoking the tool

Produce a report first (see `docs/fetch-wpt.md` for the checkout):

```sh
cargo build -p bowser_app --features wpt-driver
./target/debug/bowser-wpt --wpt-root ../wpt \
    --metadata-dir metadata \
    --output-json run.json
```

`--metadata-dir` matters: `bowser-wpt` folds the expected-failure catalog
into the report (entries covered by it carry an `"expected"` key, written by
`export_wptreport` in `results.rs`), and the tool reads that key first.
Pass the same directory to the tool anyway — entries without the key are
looked up there:

```sh
python3 tools/wpt-triage.py run.json --metadata-dir metadata
```

The CLI is intentionally small (see `--help`): one positional report path,
`--metadata-dir DIR` (or `--metadata-dir=DIR`), `-h`/`--help`. Unknown
options are rejected rather than ignored, so a typo cannot silently triage
against no catalog. Exit codes are the contract:

- `0` — triaged, no new failures (catalog maintenance lines may still print).
- `1` — triaged, there are new failures (`NEWF:` lines exist).
- `2` — cannot be triaged: bad usage, unreadable/malformed report (including
  one too deeply nested for the JSON decoder), or a Bowser-native per-test
  report (`harness_status`/`tests`) passed by mistake. The tool reads the
  wptreport export, not the driver's native schema.

A missing `--metadata-dir` is not an error: no expectations, like
`bowser-wpt`'s `load_metadata`.

## Output categories

The summary lines come first and the six file buckets **partition** the run
(they sum to the total), so a glance checks the arithmetic:

    # wpt triage: run.json
    # metadata: 8 expectation(s) from metadata
    # files: 12 total, 1 green, 4 new-fail, 3 expected-fail, 2 fixed, 1 changed-vs-catalog, 1 skip
    # subtests: 8 pass, 6 not-pass

- **green** — no catalog coverage and a green outcome.
- **new-fail** — bad outcome with **no** `"expected"` key: the tail of the
  run, what a wave just broke or never covered. One `NEWF:` line per file
  plus a `NEWF-SUB:` line per non-`PASS` subtest.
- **expected-fail** — catalogued and the outcome matches the catalog. Noise
  by design; the point is that it stops being noise the moment it changes.
- **fixed** — catalogued but now green: `FIXED:` lines are catalog removal
  candidates. (This is the "unexpected pass" the runner's summary does not
  flag — `is_expected_failure` only ever confirms failures — so the tool is
  where catalog shrinkage is surfaced.)
- **changed-vs-catalog** — catalogued but the outcome no longer matches the
  catalogued status (`CHANGED:` lines): the entry needs its expectation
  updated. Counted here, not under expected-fail, so the reassuring number
  cannot hide drift.
- **skip** — `SKIP` or `PRECONDITION_FAILED`: the test did not run. Neutral,
  never a failure, never an expected-fail.

`env=` on a `NEWF:` line separates two failure causes that need different
reactions: `env=watchdog` when the message starts with
`runner watchdog expired` (the runner killed the test before any harness
report — likely timing/environment; re-run before debugging), `env=harness`
otherwise (the page itself reported the failure — likely a real bug).

Non-object entries in `results` are skipped and counted on a
`# malformed entries skipped:` line; one bad entry cannot abort triage of
the rest of the run.

## Fixture examples (actual output)

`tools/fixtures/wpt-triage/` holds a report with no new failures, one with
every category, a native-schema report to reject, and a nested metadata
tree. All commands were run from the repository root.

```sh
$ python3 tools/wpt-triage.py tools/fixtures/wpt-triage/report-pass.json
# wpt triage: tools/fixtures/wpt-triage/report-pass.json
# files: 6 total, 3 green, 0 new-fail, 1 expected-fail, 1 fixed, 0 changed-vs-catalog, 1 skip
# subtests: 2 pass, 1 not-pass
FIXED: /css/css-transforms/2d-rotate-001.html expected=FAIL now=PASS subtests=0 all-pass
(exit 0)
```

```sh
$ python3 tools/wpt-triage.py tools/fixtures/wpt-triage/report-fail.json --metadata-dir tools/fixtures/wpt-triage/metadata
# wpt triage: tools/fixtures/wpt-triage/report-fail.json
# metadata: 8 expectation(s) from tools/fixtures/wpt-triage/metadata
# files: 12 total, 1 green, 4 new-fail, 3 expected-fail, 2 fixed, 1 changed-vs-catalog, 1 skip
# subtests: 8 pass, 6 not-pass
NEWF: /dom/nodes/subtest-failure.html file=OK expected=none pass=1 fail=1 timeout=0 notrun=0 env=harness
NEWF-SUB: /dom/nodes/subtest-failure.html :: fails status=FAIL
NEWF: /dom/nodes/unknown-subtest-status.html file=OK expected=none pass=1 fail=0 timeout=0 notrun=1 env=harness
NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: never reported status=NOTRUN
NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: future status status=WEIRD
NEWF-SUB: /dom/nodes/unknown-subtest-status.html :: status field dropped status=None
NEWF: /dom/nodes/watchdog.html file=TIMEOUT expected=none pass=0 fail=0 timeout=0 notrun=0 env=watchdog
NEWF: /css/css-transforms/2d-rotate-002.html file=FAIL expected=none pass=0 fail=0 timeout=0 notrun=0 env=harness
FIXED: /dom/nodes/fixed.html expected=FAIL now=OK subtests=1 all-pass
FIXED: /dom/nodes/meta-changed.html expected=FAIL now=OK subtests=1 all-pass
CHANGED: /dom/nodes/changed.html expected=FAIL actual=ERROR pass=0 fail=0 timeout=0 notrun=0
(exit 1)
```

Without `--metadata-dir` the same report has 5 new-fails instead of 4
(`meta-only.html` is only classifiable through the catalog) and one fewer
`FIXED` (`meta-changed.html` — also catalog-only); `CHANGED` stays at 1
either way, because `/dom/nodes/changed.html` carries its `expected` key
in the report itself. That difference is exactly why the flag should
match the runner's. Edge inputs behave as the exit contract promises:

```sh
$ python3 tools/wpt-triage.py tools/fixtures/wpt-triage/native-report.json
wpt-triage: tools/fixtures/wpt-triage/native-report.json: this is a Bowser-native per-test report ("harness_status"/"tests"); wpt-triage reads the wptreport written by `bowser-wpt --output-json FILE`
(exit 2)

$ python3 tools/wpt-triage.py empty-results.json   # {"results": []}
# wpt triage: empty-results.json
# files: 0 total, 0 green, 0 new-fail, 0 expected-fail, 0 fixed, 0 changed-vs-catalog, 0 skip
# subtests: 0 pass, 0 not-pass
(exit 0)
```

## Semantics concordance with `crates/bowser_wpt`

The tool mirrors the Rust status logic rather than re-deriving it; when the
two disagree the Rust side wins and the tool is the thing to fix. Where a
serialized report can spell a concept two ways, the tool matches the
**serialized** spelling (what `export_wptreport` writes), because that is
what it reads.

- **Green.** Identical on both sides: `OK`/`PASS` at file level and every
  subtest `PASS`; `OK` with zero subtests is green. `SUBTESTS_UNKNOWN`,
  `ERROR`, `CRASH`, `TIMEOUT`, `FAIL`, and unknown statuses are never green.
- **Skip — aligned this wave; was a wrong status mapping.** The tool used to
  match only `"SKIP"`. Rust's `HarnessStatus::is_skip` matches only
  `PRECONDITION_FAILED`, and that predicate is the *single* classification
  point the live runner and the wptreport import path share
  (`classify_harness_result` routes it to `TestOutcome::Skipped`, which
  `tally` counts as skipped, never as a failure). `export_wptreport`
  serializes every `TestOutcome::Skipped` as `"SKIP"`, so bowser-written
  reports never carry `PRECONDITION_FAILED` — but an upstream
  `wpt run --log-wptreport`, which this tool also accepts, can. A
  `PRECONDITION_FAILED` entry read as a failure would surface as a phantom
  `NEWF:` line (worse: `is_expected_failure` never matches skips, so even a
  catalogued one could not be silenced). The tool now treats both spellings
  as the skip they are.
- **Expected-fail.** `is_covered` mirrors `is_expected_failure`:
  `FAIL` ↔ a non-green harness run with status `OK`|`FAIL` (or a failed
  reftest/crashtest — file status `FAIL`, same shape in a report);
  `TIMEOUT` ↔ file status `TIMEOUT` (both harness-reported timeouts and
  the runner watchdog export to `TIMEOUT`; the entry message distinguishes
  them); `ERROR` ↔ file status `ERROR`. Anything else (SKIP, crash,
  indeterminate statuses) never matches.
- **Note the residual asymmetry, accepted on both sides:** a *green*
  catalogued test (a `FIXED:` line here) is an "unexpected pass" the Rust
  runner does not even have a bucket for — `is_expected_failure` only ever
  confirms failures, and `export_round_trips_through_parse_wptreport`
  asserts `is_skip() || !is_green()` rather than either alone, evidence that
  the serialized skip/green boundary is deliberately loose there. Triage is
  where that signal lives.

### Flagged divergences (documented, not "fixed")

Two differences remain, both judged ambiguous — each has a defensible
reading, so the code was left alone and this note is the record:

1. **`expected: "PASS"` reads as FIXED/CHANGED.** An upstream wptreport
   carries `"expected": "PASS"` for every known-good test; to this tool that
   is "catalog coverage", so a green test prints `FIXED:` and a red one
   `CHANGED:`:

   ```sh
   $ python3 tools/wpt-triage.py upstream-style.json
   # files: 2 total, 0 green, 0 new-fail, 0 expected-fail, 1 fixed, 1 changed-vs-catalog, 0 skip
   FIXED: /x/a.html expected=PASS now=PASS subtests=0 all-pass
   CHANGED: /x/b.html expected=PASS actual=FAIL pass=0 fail=0 timeout=0 notrun=0
   ```

   Not "fixed" because bowser's own catalog cannot express it:
   `ExpectedStatus::parse` accepts only `FAIL|TIMEOUT|ERROR`
   (`results.rs` rejects `PASS` as "unknown expected status"), and
   `export_wptreport` only writes `expected` when a catalog entry exists.
   So the case arises **only** with imported upstream reports, where
   "FIXED" is arguably honest — those tests are indeed newly green — and
   suppressing it would hide real information. If reading imported upstream
   baselines ever becomes a workflow, this deserves a decision, not a
   silent side effect.
2. **The runner's `harness_unknown` bucket has no triage row.**
   `SUBTESTS_UNKNOWN` (the v1 driver's "loaded, no subtests observed") is
   *neither* green *nor* a skip in Rust: `tally` keeps it in
   `harness_unknown`. Here it files under new-fail. That is defensible — it
   is not green, so a wave that produces more of it should be visible —
   and making a seventh bucket for one rare status is worse than the
   disagreement. Recorded rather than aligned.

## Reading a diff with `report_diff.rs`

`crates/bowser_wpt/src/report_diff.rs` is a **library, not a CLI**: it has
no binary target. Its API is the regression signal between two runs:

- `ReportSet::from_native_reports(&[doc, ...])` — parse Bowser-native
  per-test documents into one run (keyed by test id; last entry wins, which
  is also how duplicate `.any.js` variant ids are handled).
- `diff_reports(&baseline, &current) -> DiffSummary` — four disjoint lists,
  every entry naming a test present in `current`:
  `fixed` (was red, now green), `regressed` (was green, now red),
  `new_failing` / `new_passing` (absent from the baseline). `total_changed()`
  sums exactly those four.
- `disappeared(&baseline, &current)` — separately, and deliberately not in
  the diff: a test missing from `current` is a weak signal (partial run,
  `--include` filter, crash), so it is reported for a human to judge, never
  counted as a regression.
- `subtest_deltas(&baseline, &current)` — per-subtest greenness flips, with
  both statuses spelled out (`FAIL -> PASS`, `TIMEOUT -> PASS`); status churn
  *between* failing states counts as no delta.

Greenness is not re-defined there: `HarnessResult::is_green` is the single
source of truth, so `report_diff` cannot drift from the runner. Note the
schema gap when combining tools: the native per-test documents
`report_diff` consumes are **not** the wptreport documents `wpt-triage.py`
reads — `parse_wptreport` *skips* native-shaped entries, and
`from_native_reports` *rejects* wptreport-shaped ones outright
(`HarnessResult::from_json` errors on unknown fields like `status`/
`subtests`, so there is no silent reinterpretation in either direction).
The native document exists only in memory today — it travels over the
driver pipe and is parsed in `wpt_driver.rs`; the only on-disk report a run
leaves is the wptreport export. So in practice: triage the export with
`wpt-triage.py`, and reach for `report_diff` when you have captured native
per-test documents (small experiments, driver bring-up) or as the library
to build an exporter on.

The module's own tests are the executable specification:

```sh
$ CARGO_TARGET_DIR=/tmp/bwt-triage cargo test -p bowser_wpt --lib report_diff -- --test-threads=1
test report_diff::tests::disappeared_is_reported_separately_and_never_regressed ... ok
test report_diff::tests::expected_key_is_not_part_of_the_native_outcome ... ok
test report_diff::tests::fixed_test_moves_from_failing_to_passing ... ok
test report_diff::tests::output_lists_are_sorted_by_test_id ... ok
...
test result: ok. 18 passed; 0 failed; 0 ignored; 0 measured; 121 filtered out
```

## The operational loop

WPT is a moving target, so scores only mean something against a fixed
baseline. The loop a wave should follow:

1. **Run and record.** Pin (or record) the WPT revision alongside the report
   (`git rev-parse HEAD` in the checkout); a report without its revision is
   not comparable to anything.
2. **Triage before the wave.** Keep the report from the last green run
   (`baseline-report.json`) and its catalog. Running the triage tool on it
   right after a big WPT pull separates "upstream changed the tests" from
   "we regressed" before any engine work starts.
3. **Do the wave.** Whatever lands — engine work, catalog edits, WPT pulls.
4. **Re-run.** Same revision as step 2 (for engine waves) or same engine
   revision (for WPT pulls): keep the variable you are *not* testing fixed.
5. **Triage the new report.** Read it top to bottom:
   - `CHANGED:` lines first — the catalog has drifted; update the `.ini`
     entries (or the tests they point at) before anything else muddies the
     picture.
   - `FIXED:` lines next — shrink the catalog; an expectation that is
     satisfied is debt, because it hides regressions behind expected-fail.
   - `NEWF:` lines are the wave's actual question. `env=watchdog` first
     (re-run those; they are often timing), then `env=harness` by area.
6. **Update the baseline.** Commit the catalog edits, replace
   `baseline-report.json` with the new report, and re-run the triage tool on
   *that* to confirm the expected result: zero `NEWF:`, zero `CHANGED:`,
   only the expected-fail count the catalog itself predicts.

Exit codes make the loop scriptable — `0/1` both mean "triaged" (gate on
`$? -le 1`, not on `= 0`, if a wave is allowed to leave known new failures),
`2` means the run itself is not trustworthy and no conclusion can be drawn:

```sh
python3 tools/wpt-triage.py run.json --metadata-dir metadata > triage.txt
rc=$?
if [ "$rc" -eq 2 ]; then echo "run unusable"; exit 2; fi
grep '^NEWF:' triage.txt      # the wave's tail
grep '^CHANGED:' triage.txt   # catalog drift
grep '^FIXED:' triage.txt     # catalog shrinkage
```

For run-to-run regressions across two captured native per-test documents,
use `report_diff` (`diff_reports` + `disappeared` + `subtest_deltas`, see
above): `regressed` is the list that blocks a wave; `new_failing` needs a
judgement call about whether the baseline was complete; `disappeared` is
never a regression on its own.

## Guard rails

- The tool's tests live in `tests/wpt_triage_test.py` (stdlib `unittest`,
  no dependencies; loads the script by path since `tools/` is not a
  package). Run them from the repository root:

  ```sh
  python3 -m unittest discover -s tests -p 'wpt_triage_test.py'
  ```

- The fixture tree `tools/fixtures/wpt-triage/` doubles as a shape check:
  `report-pass.json`/`report-fail.json` are byte-shaped like real
  `export_wptreport` output (`subsuite: ""`, `known_intermittent: []`,
  a deliberately status-less subtest), and `native-report.json` is the
  wrong schema on purpose. `metadata/nested/css.ini` being one directory
  down pins the recursive catalog walk.
- Format is stable: the summary line, `NEWF:`/`NEWF-SUB:`/`FIXED:`/
  `CHANGED:` lines and their fields are parsed by that test file. Change
  them only together.
- Standard library only, like every other `tools/*.py`.
