# test262 triage snapshot — 2026-11-10

**Mode: measurement only. No source edits, no commits.**
Workspace: `task-ad989f01` worktree (files identical to shared checkout HEAD
`fcdff06` "tools: harden wpt-triage parsing and metadata scan"; `test262.rs`
verified byte-identical to main). Box: 16 cores, 57 GB RAM.

## TL;DR

- The conformance suite could **not** be run: its fixture — a local clone of
  `tc39/test262` at repo-root `vendor-sources/test262/` — **does not exist on
  this machine**, and per instructions nothing was downloaded from the
  network. A disk-wide search (all worktrees, `/home`, `/data`, `/opt`,
  `/srv`, `/mnt`, `/var/tmp`, archives, and all prior `test262-outcome-cache`
  locations) found no checkout and no leftover outcome cache from any earlier
  run.
- What *was* measured: the 78-test harness self-suite that ships inside
  `tests/test262.rs` (all green, builds its own synthetic fixtures in temp
  dirs), plus the gated behavior of the scoreboard test itself.
- Reproduction of the missing-fixture panic, verbatim (this is the one-line
  requirement report for future runs):

  ```
  thread 'test262_conformance_scoreboard' panicked at crates/bowser_js/tests/test262.rs:3931:5:
  test262 checkout not found at <repo>/vendor-sources/test262; clone it with:
    git clone --depth 1 https://github.com/tc39/test262 <repo>/vendor-sources/test262
  ```

- `PLAN.md:111` records the last known scoreboard, from Wave H
  (2026-09-29): **4,326 / 12,844 (33.7%)** on the then-current subset. The
  full suite is ~54k files per the harness header (`test262.rs:3-4`), so
  that figure was itself a filtered run, and it is stale relative to HEAD.
- Cluster analysis below is therefore **projected from engine source
  evidence, not from a live run**, and is labeled as such throughout. Only
  one cluster is a *documented* unsupported (TCO); everything else is a
  genuine uncovered gap.

## 1. Harness inventory (what `tests/test262.rs` documents)

- **Location / wiring.** `crates/bowser_js/tests/test262.rs`, picked up by
  cargo's default test-target discovery (file stem `test262`; no `[[test]]`
  entry in `Cargo.toml`). One `#[test]` (`test262_conformance_scoreboard`,
  line 3908) drives the whole suite; the other 65 test functions in this
  file plus 12 more under `tests/native_reset/mod.rs` (65 + 12 + 1
  scoreboard = the 78 the binary runs) are harness self-tests: frontmatter
  parser, `$DONE` shim, reset/scrub invariants, watchdog join,
  outcome-cache fingerprinting/checkpointing, engine fingerprint over path
  deps + vendored harness dir, timeout-profile hashing — none needs a
  test262 checkout.
- **Fixture path.** `manifest_dir/../../vendor-sources/test262` (line 3930),
  i.e. repo-root `vendor-sources/test262/`, with `test/` and `harness/`
  subdirs. `.gitignore` line 3 ignores it **by design** — it is a per-machine
  clone, never vendored. Absence is asserted (line 3931-3937), not softly
  skipped.
- **Gate & knobs** (all `=1`): `TEST262_RUN` (else one-line skip; line
  3912-3915), `TEST262_SMOKE` (curated subset), `TEST262_TIMING`
  (per-phase instrumentation + top-20 slowest), `TEST262_QUICK` (halve both
  timeouts; hashed into the outcome-cache fingerprint), `TEST262_FILTER` /
  `TEST262_EXCLUDE` (path substring include/exclude), `TEST262_JOBS`
  (worker count; default `available_parallelism` = 16 here),
  `TEST262_CACHE` (`off` disables; default
  `<target>/<profile>/test262-outcome-cache.bin`), `TEST262_FORCE_DEBUG`,
  `TEST262_DEBUG_RESET`, `TEST262_HEAP_STATS`.
- **Important:** the stride knobs `SMOKE_LANGUAGE_STRIDE = 16` and
  `SMOKE_BUILTINS_STRIDE = 40` (lines 277-278) are **compile-time
  constants** — there is no env knob to raise the stride. If a smoke run
  must be shrunk further, the levers are `TEST262_FILTER` /
  `TEST262_EXCLUDE`, not a stride env var.
- **Timeouts.** `PER_TEST_TIMEOUT = 30s` (async `$DONE` drain, enforced
  inside the evaluator), `WATCHDOG_TIMEOUT = 60s` (per evaluator round-trip,
  sync tests included; worker abandons the evaluator thread and records a
  `timeout` on expiry), both halved under `TEST262_QUICK`. `ABANDONED_JOIN_GRACE = 30s`.
- **Report constants.** `MAX_FAILURES_SHOWN = 25` (first 25 failures, detail
  truncated to 300 chars), `TOP_SLOWEST_SHOWN = 20` (only under
  `TEST262_TIMING=1`), skips reported by reason, failures by category.
- **Smoke subset** (`TEST262_SMOKE=1`): every 16th file of `test/language`
  (~1.5k) and every 40th of `test/built-ins` (~0.6k), deterministic over the
  sorted file list; **`test/annexB`, `test/intl402`, `test/staging`,
  `test/harness` are excluded from smoke** (header lines 64-65) — clusters
  living there only surface in full runs.
- **Failure categories** (from `verdict()`, lines 2677-2754):
  `negative-no-error`, `negative-wrong-phase`, `early-error`,
  `resolution-error`, `runtime-throw`, `resource-exhausted`,
  `async-done-error`, `timeout`, `harness-error`, `io-error`. The only skip
  reason `run_one` produces is `unsupported-feature` (line 2961-2964).
- **Test modes.** Classic tests run sloppy+strict (unless `onlyStrict` /
  `noStrict` flags, or raw+`"use strict"` prologue dedup); module-goal tests
  run once strict via `ModuleLoader`; negative `phase: parse` tests take a
  single parse-only shortcut. Negative-phase verdict logic maps early
  failures to `negative-wrong-phase` regressions.
- **`$262` surface installed by `install_test262_helpers`**
  (`builtin_reflect_proxy.rs:3069`): **only** `$262.detachArrayBuffer`.
  There is no `$262.createRealm`, `$262.evalScript`, `$262.gc`, or
  `$262.agent` — any test frontmatter or body relying on them fails at
  runtime (ReferenceError → `runtime-throw`) rather than being skipped.

## 2. Exact invocations used (all timeboxed, `timeout 1200`)

Environment for every command: `export CARGO_TARGET_DIR=/tmp/bwt-t262`
(per-worktree target dir; the repo-wide shared target is
`/home/fare/fare/targets/bowser` and must not be locked by a measurement
run).

1. Build (cold target — bowser_js drags the full paint/wgpu chain, and the
   release profile is `lto` + `codegen-units 1`):
   `cargo test --release -p bowser_js --test test262 --no-run`
   → `Finished release profile [optimized] target(s) in 29m 02s`.
2. Baseline (gate off — the default `cargo test` path):
   `timeout 1200 cargo test --release -p bowser_js --test test262 -- --nocapture`
   → **78 passed; 0 failed** in 8.98s, including
   `test262_conformance_scoreboard ... ok` with the notice
   `test262: skipped (set TEST262_RUN=1 to run the full conformance suite)`.
3. Attempted smoke run (the run this snapshot wanted):
   ```
   TEST262_RUN=1 TEST262_SMOKE=1 TEST262_TIMING=1 \
     timeout 1200 cargo test --release -p bowser_js --test test262 -- --nocapture
   ```
   → panicked at `test262.rs:3931` with the checkout-not-found message quoted
   in the TL;DR (exit 101, 0.00s — the assert fires before any scanning).
   `TEST262_TIMING=1` was set so that `TOP_SLOWEST_SHOWN` output would have
   been captured had the fixture existed.

## 3. Counts

| run | scope | result |
|---|---|---|
| baseline (gate off) | 78 harness self-tests | **78 passed / 0 failed**, 8.98s |
| `TEST262_RUN=1 TEST262_SMOKE=1` | suite scoreboard | **did not run** — fixture missing (assert at `test262.rs:3931`) |
| historical reference (PLAN.md:111, Wave H 2026-09-29) | suite subset | 4,326 / 12,844 = **33.7%** (stale; pre-dates HEAD) |

Consequence: on this snapshot date the top-level pass/fail counts of the
actual suite, `TOP_SLOWEST` output, and `MAX_FAILURES_SHOWN` failure names
are **not measurable** — there is no data source for them on this machine.
Anything numeric below that is plain-text historical or source-derived, and
labeled so.

## 4. Missing-fixture requirement (verbatim, for the next operator)

Runner requirement (`test262.rs:3930-3937`): a checkout of
<https://github.com/tc39/test262> at `<repo>/vendor-sources/test262`
containing `test/` and `harness/`. The path is gitignored (`.gitignore:3`)
on purpose: it is a per-machine `git clone --depth 1`, ~54k test files,
hundreds of MB — never vendored into the repo, and (per AGENTS.md
"Vendoring *data* is preferred over depending on crates") also never
committed. The outcome cache (`<target>/<profile>/test262-outcome-cache.bin`,
fingerprint = engine + harness + timeout profile) makes repeat runs two
orders of magnitude cheaper once the first full run exists.

Once cloned, the exact smoke pass for this snapshot's purpose is:

```sh
export CARGO_TARGET_DIR=/tmp/bwt-t262
timeout 1200 env TEST262_RUN=1 TEST262_SMOKE=1 TEST262_TIMING=1 \
  cargo test --release -p bowser_js --test test262 -- --nocapture
```

Timebox guidance where the fixture exists: the build is by far the long pole
(29m here, cold). A warm build + smoke pass lands in well under the 20-minute
budget; if a *full* run overruns, the documented bounded-sample levers are
`TEST262_FILTER` (path substring) and `TEST262_EXCLUDE` — **not** a stride
env knob, which does not exist (strides are compile-time constants).

## 5. Cluster analysis — PROJECTED (source evidence, no live run)

Method: `UNSUPPORTED_FEATURES` (line 222) is the only sanctioned skip list —
`["tail-call-optimization"]`. Everything absent-but-not-listed runs and
fails, so any cluster below that is not listed there is a **genuine gap**,
not a known-unsupported. Cross-check evidence is file:line from HEAD
`fcdff06`. Frequency/breadth estimates are inference from upstream test262
directory sizes (annexB/language/built-ins proportions), clearly not
measurements.

### Known-unsupported (per UNSUPPORTED_FEATURES)

- **`tail-call-optimization`** — the *only* documented unsupported feature.
  All 100k-deep TCO tests are skipped pre-run (`reason:
  "unsupported-feature"`), because without TCO they overflow the evaluator
  thread's native stack and would abort the whole test binary (module doc
  lines 158-166; header notes). Any future scoreboard will show a large
  `unsupported-feature` skip bucket — expected, not a regression.

### Genuine gaps (absent from engine AND absent from UNSUPPORTED_FEATURES)

- **`built-ins/Atomics` + `built-ins/SharedArrayBuffer`** — no `Atomics` or
  `SharedArrayBuffer` global is installed anywhere in `crates/bowser_js/src`
  (grep over all builtin/install sites: zero hits; the only mentions are
  structured-clone serialization of SAB-shaped values, `bindings_url.rs`).
  Every test262 Atomics/SAB test (hundreds of files) fails with
  ReferenceError → `runtime-throw`. Largest single certain cluster.
- **`built-ins/WeakRef` + `built-ins/FinalizationRegistry`** — zero
  install/definition hits anywhere in src (only present in the harness-side
  `KNOWN_GLOBALS` list, which tolerates absence). Expected to appear as a
  large `runtime-throw` cluster in `built-ins/WeakRef/**` /
  `built-ins/FinalizationRegistry/**`.
- **`built-ins/AggregateError`** — explicit v1 comment at
  `vm.rs:14449-14451`: `Promise.any` rejection builds "a plain Error …
  (v1: not a real AggregateError, which does not exist yet)". This drags a
  **second-order cluster**: every test asserting `Promise.any` rejects with
  an AggregateError instance / `errors` property shape /
  `new AggregateError([])` throws ReferenceError.
- **`intl402/**` (excluded from smoke)** — documented absence:
  `builtin_date.rs:32` "there is no `Intl`" (toLocale* use fixed en-US).
  Excluded from the smoke subset by design; in full runs `intl402` is a
  wholesale failure directory. `Intl` also participates in
  `builtin_date.rs:1011` v1 gaps around `Date` locale methods.
- **`built-ins/WebAssembly`** — zero definition hits in src (appears only in
  `KNOWN_GLOBALS`). Entire `built-ins/WebAssembly/` tree fails at
  ReferenceError.
- **Async-iterator prototype surface** — the well-known symbol
  `asyncIterator` exists (`gc.rs:1892,1917`), but no
  `%AsyncFromSyncIteratorPrototype%` / `Symbol.asyncIterator` descriptor
  machinery is grep-visible in src. `Symbol.asyncIterator` registration
  tests may pass while `built-ins/AsyncFromSyncIteratorPrototype/**` is a
  suspect cluster — flagged for verification against a live run, ranked
  accordingly.

The following surfaced during evidence-gathering but appear **covered** (do
NOT chase): `DataView` (`builtin_reflect_proxy.rs:6699` installs the ctor
globally), resizable ArrayBuffer (`builtin_reflect_proxy.rs:6581`
`resizable` getter), array
change-by-copy `with`/`toSorted`/`toSpliced`/`toReversed` (all in
`builtin_object_array.rs:4874-4898`), `findLast`, `at`, `groupBy`
(`builtin_object_array.rs:4852`), `SuppressedError` + explicit-resource-
management intrinsics (`builtin_error_function.rs:929`; `vm.rs`
`#add_disposable`/`#call_dispose`/`#suppressed`), structuredClone,
queueMicrotask.

### Failure-shape expectations (from the verdict taxonomy, for future triage)

- A missing-global cluster presents as `runtime-throw` with
  `ReferenceError: <Name> is not defined` — grep-friendly.
- An engine early-error bug presents as `negative-wrong-phase` /
  `negative-no-error` (a negative test passing or failing in the wrong
  stage) — statistically the sneakiest category, distinguishable only via
  the category counts.
- `timeout` failures are sandbox watchdog kills (60s, halved to 30s under
  `TEST262_QUICK`); they are performance/liveness signals, not conformance
  positions, and should not be grouped with semantic failures.
- `resource-exhausted` marks fuel/stack budget exhaustion — expected for
  deliberately hostile tests; a spike vs the Wave H baseline signals either
  per-op cost regressions or budgets needing a re-tune.

## 6. The 8 most valuable clusters (candidates for future work)

Ranked frequency × breadth, with a one-line note each. #1-5 are
certain-gap clusters (source-verified); #6-8 are ranked-probable (flagged
for verification against a live run once the fixture is cloned).

1. **Atomics + SharedArrayBuffer** — biggest wholesale-absent area in the
   modern suite; a single feature branch (SAB storage class + Atomics ops)
   would flip hundreds of files at once.
2. **AggregateError (incl. Promise.any surface)** — highest
   blast-radius-per-LOC: one ctor + `errors` property fixes its own
   directory *and* renormalizes `Promise.any` rejections (evidence
   `vm.rs:14449`).
3. **WeakRef / FinalizationRegistry** — second wholesale-absent builtin
   pair; harness reset already tolerates their absence (`KNOWN_GLOBALS`
   skip-on-missing), so installation is the pure blocker.
4. **`$262.createRealm` / `$262.evalScript` / `$262.gc`** — harness-host
   surface, not engine semantics: many built-ins/Function/eval tests reach
   for these; implementing them in `install_test262_helpers`
   (`builtin_reflect_proxy.rs:3069` today installs only
   `detachArrayBuffer`) unblocks an otherwise-passable slice at near-zero
   semantic risk.
5. **Intl (intl402/**)** — excluded from smoke by design; a live full run
   with a minimal `Intl` shim (locale-independent subset) would convert an
   entire top-level directory from guaranteed-fail to partially-passing;
   also fixes `Date.prototype.toLocale*` v1 gaps (`builtin_date.rs:32`).
6. **Async iterator prototype surface (`%AsyncFromSyncIteratorPrototype%`,
   `Symbol.asyncIterator` descriptor tests)** — the symbol exists; the
   for-await descriptor machinery is unverified; likely a category cluster
   of the `negative-wrong-phase` shape.
7. **`String.prototype.isWellFormed`/`toWellFormed` + `Promise.fromAsync` +
   `Float16Array`** — verified absent as a group; small, independent API
   surface; cheap, high-count pass-rate wins.
8. **AnnexB `Function`/`RegExp` legacy extras behind `$262` or
   sloppy-only paths** — annexB is excluded from smoke; its
   `Function.prototype.toString` legacy-comment and `RegExp` static-
   property tests cluster under `runtime-throw` in sloppy-mode-only paths
   and are unmeasurable until a full (non-smoke) run exists.

## 7. Reproducibility

- Exact commands and outputs: section 2. Environment prep is one line:
  `export CARGO_TARGET_DIR=/tmp/bwt-t262`.
- To regenerate this snapshot with a real suite: `git clone --depth 1
  https://github.com/tc39/test262 vendor-sources/test262`, then the
  section-4 command. Budget: build 29m (cold) + smoke well under 20m; the
  outcome cache makes any re-run cheap.
- To diff a new scoreboard against the Wave H 4,326/12,844 (33.7%) figure:
  the numbers are not comparable without matching filter/stride — PLAN.md's
  figure predates the current smoke-stride constants and the reset-era
  changes; compare only same-invocation runs.

**Note on `--test-threads`:** the harness documents none. libtest-level
`--test-threads` would only schedule the 78 independent self-tests; the suite
itself is one test function with its own thread pool (one evaluator thread
per worker, `TEST262_JOBS` to override). The documented runner invocations
are `-- --nocapture` only (`test262.rs:40-52`).

## 8. Honest scope statement

- Measured this snapshot: harness self-suite (78/78 green), gate behavior,
  missing-fixture reproduction, inventory + projected clusters.
- NOT measured (no local fixture, network download prohibited): live suite
  pass/fail counts, `TOP_SLOWEST` list, failure names, real cluster
  frequencies. Section 5/6 numbers are projections from source evidence and
  upstream directory structure, marked as such.
- No source files were edited; nothing was committed. The only file created
  is this document.
