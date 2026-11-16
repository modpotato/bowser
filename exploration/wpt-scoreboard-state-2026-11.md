# WPT scoreboard state — 2026-11

**Docs-only snapshot. No source edits, no commits.** Written against
`develop` at `ab060cc` (2026-11-13, `js: implement crypto.subtle key ops`).
The working tree at writing time has uncommitted `bindings.rs`,
`bindings_abort.rs`, `bindings_blob.rs` edits (the fetch-init island), so
anything in that diff is *not* credited as landed below.

## 1. Headline

**There is no recorded WPT scoreboard number for this repository.** The only
historical score in the tree — `PLAN.md:111`, Wave H, 2026-09-29,
**4,326 / 12,844 (33.7%)** — is explicitly a **test262** figure, not WPT
(`PLAN.md:36` names WPT + test262 as the two scoreboards). No `run.json`,
`baseline-report.json`, WPT `MANIFEST.json`, or WPT checkout exists in the
repo or in `/home/fare/fare/tmp` as of this snapshot; the recent `*wpt*`
artifacts there are a compiled `bowser-wpt-run` binary (2026-11-11) and unit-test
logs (`wave88-verify.log`, `wave-verify.log`) that run harness/Rust tests only.
`PLAN.md`'s "status updated 2026-09-29" header and Wave H entry are the last
scoreboard update recorded anywhere in tracked docs.

The two numbers in `crates/bowser_wpt/docs/TRIAGE.md:99-136` (6 files / 12
files, with per-category counts) are **synthetic fixture output** from
`tools/fixtures/wpt-triage/`, not runs. Re-verified here:
`python3 tools/wpt-triage.py tools/fixtures/wpt-triage/report-pass.json`
prints `# files: 6 total, 3 green, 0 new-fail, 1 expected-fail, 1 fixed, 0
changed-vs-catalog, 1 skip` (exit 0); the fail fixture with
`--metadata-dir tools/fixtures/wpt-triage/metadata` prints `# files: 12 total,
1 green, 4 new-fail, 3 expected-fail, 2 fixed, 1 changed-vs-catalog, 1 skip`
(exit 1). Both fixtures carry a hard-coded `run_info.time_start` of
`1700000000000` (2023-11-14) — further proof they are test data, not scores.

## 2. Stale and filtered numbers

- **Wave H test262 figure is a filtered subset.** `exploration/test262-triage-snapshot.md:29-32`
  already flags it: 12,844 tests against a full suite of ~54k, i.e. a smoke/
  filtered run, pre-dating the current engine by weeks. Do not quote 33.7% as
  current conformance.
- **A full, unfiltered test262 scoreboard does exist on this box** (contrary to
  the earlier snapshot): `/home/fare/fare/tmp/t262-run.log`, 2026-11-11,
  `TEST262_RUN=1`, 16 workers, 376.7 s: **23,089 passed / 54,086 total,
  30,962 failed, 35 skipped, 42.72% pass rate of decided**; module-goal tests
  159/843 (18.86%); 3,649 passes were negative/parse-only tests. Harness
  self-suite 78/78 green. The scoreboard line is for `bowser_js` at a
  mid-November engine revision and predates the latest island commits, so it
  too is a historical point, not a current WPT baseline.
- **The "test262 vendor absent machine-wide" claim is now stale.**
  `exploration/test262-triage-snapshot.md:10-16, 128, 137+` documents a clone
  requirement that no longer applies: `vendor-sources/test262/` exists here
  (265 MB, git rev `48221d7c`, gitignored at `.gitignore:3`).
  `/home/fare/fare/tmp/t262-clone.log` (2026-11-13) is a failed *duplicate*
  clone attempt ("destination path ... already exists"), which confirms the
  fixture is present. Nothing needs downloading for a new test262 run.
- **No WPT number is comparable yet.** A baseline must record the WPT revision
  (`git rev-parse HEAD` in the checkout) and the Bowser revision together;
  `crates/bowser_wpt/docs/TRIAGE.md:266-292` (operational loop) and
  `crates/bowser_wpt/docs/fetch-wpt.md:20-24` (pin the WPT revision) require
  this. Neither has ever been captured here.

## 3. Tooling state (what a run can actually use)

- `crates/bowser_app/src/bin/bowser-wpt.rs:1-28, 38-53` is the **real** runner:
  feature-gated `wpt-driver`, default `StubDriver` is not used there. It takes
  `--wpt-root`, `--manifest`, `--include`, `--exclude`, `--kind`,
  `--metadata-dir`, `--output-json` (wptreport JSON). Build:
  `cargo build -p bowser_app --features wpt-driver --bin bowser-wpt --bin bowser`.
- `crates/bowser_wpt/src/bin/bowser-wpt-run.rs:1-20, 240-330` is the
  manifest/stub harness (every test reports DRIVER-FAIL) plus `--diff` between
  two saved reports. Its `--diff` is useful only with captured native/wptreport
  files; no such reports exist here yet.
- `tools/wpt-triage.py` reads **wptreport** JSON (`results` array), not the
  driver's native per-test schema (exit 2 on the latter); it partitions files
  into green / new-fail / expected-fail / fixed / changed-vs-catalog / skip,
  prints `NEWF:`, `FIXED:`, `CHANGED:` lines, and exits 0 (no new failures),
  1 (new failures), or 2 (unusable input). Gate on `$? -le 1` for a wave that
  may leave known failures. `NEWF: ... env=watchdog` means re-run first;
  `env=harness` is a likely real bug (`TRIAGE.md:81-85`).
- `crates/bowser_wpt/src/report_diff.rs` is a library, not a CLI; its job is
  run-to-run `fixed`/`regressed`/`new_failing`/`new_passing` on native reports
  (`TRIAGE.md:218-252`). Note the schema gap: wptreport ≠ native per-test
  documents; each parser rejects the other's shape.
- Known triage caveats to keep in mind when reading the first real report:
  upstream `expected: "PASS"` reads as FIXED/CHANGED (`TRIAGE.md:189-209`),
  and `SUBTESTS_UNKNOWN` files file under new-fail despite having no Rust
  bucket (`TRIAGE.md:210-216`).

## 4. Suites newly unblocked by landed islands

All entries below landed 2026-11-10 → 2026-11-13 and are wired into
`install_web_apis_inner` / `remove_context` / the task runner in
`crates/bowser_js/src/bindings.rs` (installs at ~L5879-6063; e.g.
`n_document_create_range` on the document wrapper at L5646, `getSelection` on
the global at L5952). They have unit tests but **no WPT scores**, so each is a
candidate for the first filtered run.

| Landed work | Commit(s) | WPT areas now worth running |
| --- | --- | --- |
| Fetch chunked-body decoder, AbortController/AbortSignal, crypto RNG, `Headers` entries/forEach, `Response.arrayBuffer`, session-history convergence | `d8c984e`, `b129f5d`, `98028e3` | `fetch/api/`, `fetch/api/abort/`, `fetch/api/headers/`, `fetch/api/response/`, `html/browsers/history/` |
| XHR, Blob | `3c3dc4a` | `xhr/`, `FileAPI/` (Blob slice/type/read methods) |
| FormData | `4e32d4e`, `c5a6d18` | `html/forms/formdata/`, `html/semantics/forms/form-submission-0/`, `xhr/send/` |
| DOM Range core + JS Range/Selection + MessageChannel | `5230900`, `f250a35` | `dom/ranges/`, `css/css-ui/` selection bits, `webmessaging/` (structured-clone v1: own enumerable keys only; no Blob/Map cycle fidelity) |
| crypto.subtle digest + key ops (9 real methods) | `8ede8b0`, `ab060cc` | `WebCryptoAPI/digest/`, `WebCryptoAPI/import_export/`, `WebCryptoAPI/encrypt_decrypt/`, `WebCryptoAPI/sign_verify/`, `WebCryptoAPI/derive_bits_keys/` |
| `matchMedia` / `MediaQueryList`, media-condition parser, `MediaEnv`, `CSS.supports` | `e0ff24d`, `a7c1c3b`, `22aeb26`, `b129f5d`, `96535b1` | `css/cssom-view/`, `css/css-conditional/`, `css/css-values/` (live media changes and reduced-motion/orientation matching are v1-limited) |
| MutationObserver records/registry + JS binding, DOMParser, keyboard/Event/CustomEvent, idle callbacks | `64650c9`, `ed592ab`, `b129f5d`, `0a86aaf` | `dom/mutations/`, `dom/events/`, `html/semantics/scripting-1/`, `html/webappapis/idle-callbacks/` |
| Canvas 2D context + gradients | `1ccd10f`, `0b01494`, `305fbcd` | `html/canvas/element/2d-context/` (gradient stroking has a documented single-sample divergence) |
| IntersectionObserver, ResizeObserver, WeakRef/FinalizationRegistry, CSS validation core, WebSocket handshake | `3c3dc4a`, `06c44ec`, `0a86aaf`, `ce4f4c9`, `aae0c14` | `intersection-observer/`, `resize-observer/`, `html/semantics/embedded-content/the-img-element/` subset, `html/browsers/web-sockets/` |

**Caveats that will still fail suites:** constraint validation has only a
`bowser_html` core (`ce4f4c9`); there is no `checkValidity`/`validity`/
`setCustomValidity` JS surface (`crates/bowser_app/src/window.rs:307` still
documents the gap), so `html/semantics/forms/constraints/` stays red.
`crypto.subtle.generateKey/wrapKey/unwrapKey` remain NotSupportedError stubs.
Fetch is still URL-string GET plus a small RequestInit implementation that is
**uncommitted** at this snapshot; mid-flight abort cancels the promise but not
the socket, and there is no ReadableStream body. Media-query live updates,
`Selection.extend`/`selectAllChildren`, and test262 `$262.createRealm`/
`evalScript`/`gc` are also open (`exploration/test262-triage-snapshot.md:91-95`).

## 5. Concrete next triage command

There is no WPT checkout on this box (`../wpt`, `vendor-sources/wpt`, and
system-wide search all came up empty), so step 0 is a sparse clone per
`crates/bowser_wpt/docs/fetch-wpt.md:7-40`, then a pinned report and triage:

```sh
# 0. one-time fixture (outside the repo); record its revision
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/web-platform-tests/wpt.git /home/fare/fare/wpt
cd /home/fare/fare/wpt
git sparse-checkout set dom fetch html xhr FileAPI WebCryptoAPI css cssom-view \
  intersection-observer resize-observer webmessaging
./wpt manifest --path MANIFEST.json
git rev-parse HEAD > /home/fare/fare/tmp/wpt-revision.txt

# 1. build the real (non-stub) runner
cd /home/fare/fare/bowser
cargo build -p bowser_app --features wpt-driver --bin bowser --bin bowser-wpt

# 2. baseline run: the islands in §4, wptreport export + expected-failure catalog
./target/debug/bowser-wpt --manifest /home/fare/fare/wpt/MANIFEST.json \
  --kind testharness \
  --include dom/ranges/ --include dom/mutations/ --include dom/events/ \
  --include fetch/api/ --include xhr/ --include FileAPI/ \
  --include html/forms/formdata/ --include WebCryptoAPI/ \
  --include css/cssom-view/ --include intersection-observer/ \
  --include resize-observer/ --include webmessaging/ \
  --timeout-secs 30 \
  --metadata-dir /home/fare/fare/wpt/metadata \
  --output-json /home/fare/fare/tmp/wpt-baseline-2026-11.json

# 3. THE triage command (exit 0/1 = triaged; 2 = report unusable)
python3 tools/wpt-triage.py /home/fare/fare/tmp/wpt-baseline-2026-11.json \
  --metadata-dir /home/fare/fare/wpt/metadata \
  > /home/fare/fare/tmp/wpt-triage-2026-11.txt
rc=$?
grep -E '^(# files|# subtests|NEWF:|FIXED:|CHANGED:)' \
  /home/fare/fare/tmp/wpt-triage-2026-11.txt | head -80
```

Interpretation per `TRIAGE.md:266-311`: fix `CHANGED:` catalog drift first,
then prune `FIXED:` expectations, then read `NEWF:` lines (re-run
`env=watchdog` ones before debugging). Archive the report plus
`wpt-revision.txt` and the Bowser commit as the baseline for the next wave;
`bowser-wpt-run --diff BASE CUR` can then provide the regression signal once a
second report exists. For a cheap toolchain smoke test without a checkout,
`python3 -m unittest discover -s tests -p 'wpt_triage_test.py'` and the two
fixture invocations in §1 are already green on this tree.
