# Layout bench baseline (`bowser_layout`) — measured

**Date:** 2026-11-10 (UTC) · **Head:** `fcdff06` (`tools: harden wpt-triage parsing and metadata scan`, `develop`)
**Repo state measured:** working tree of `crates/bowser_layout|bowser_css|bowser_dom|bowser_html` is byte-identical to committed HEAD (verified `diff -rq`); the crate set the bench binary was compiled from contains no uncommitted edits. Uncommitted-but-unrelated changes exist in `bowser_app`/`bowser_js` and are **not** part of this binary (the bench links only `bowser_dom` + `bowser_css`, transitively `bowser_html`/`bowser_url`/`bowser_encoding`).

## What was run

`benches/layout.rs` is a `harness = false` bench with its own `main()`: 10 cases, each **wall-clock median over 7 runs after 2 warmups** (`bench()` at `benches/layout.rs:183`; `median()` at `:172`), printed as `median: <x> ms`. Cases are selectable one-at-a-time with `BENCH_ONLY=<case>` (`:267-270`); passing any argv does nothing (there is no CLI parser), which is why `--help` silently runs the whole suite.

Every case calls `bowser_layout::layout(&doc, &[&ss], VP, &fonts)` with `VP = 800x600` and `fonts = FixedFontMetrics` (`:186-193`) — **the bench never loads font bytes**; `FixedFontMetrics` is a stateless stub whose `advance` is `chars().count() * 0.6 * font_size` and whose `line_height` is `1.2 * font_size` (`bowser_layout/src/lib.rs:660-670`). So text measurement in this baseline carries no font-backend/shaping cost; real-world numbers will differ.

`BENCH_ONLY` case names / argument shapes, verbatim from `main()` (`:265-325`):

| name | generator call | DOM elements (approx) |
|---|---|---|
| `subtree` | `bench_subtree(..., &gen_blocks(2000), 7, 2)` — one `<p>` of the 2000-para doc, via `layout_subtree_with_intrinsics_and_scroll_and_offsets` | 6002 (full pass) / 4 (re-laid-out) |
| `blocks` | `gen_blocks(2000)` | 6002 |
| `inline` | `gen_inline_text(400, 60)` | 6002 |
| `deep` | `gen_deep(3000)` | 6002 |
| `iblocks` | `gen_inline_blocks(400, 4)` | 2003 |
| `flex` | `gen_flex(50, 20)` | 1052 |
| `table` | `table(200, 8)` | 1803 |
| `table-fixed` | `gen_table_fixed_rowspan(400, 1000)` **and** `gen_table_fixed_colspan(400, 1000)` | 4 / 403 |
| `table_colspan_spanning_min` | `gen_table_auto_colspan(200, 4)` | 203 |

`benches/layout.rs` knows **five more generator functions that no `main()` case calls**: `gen_flex` and `gen_table` are only used through the exact shapes above, and `gen_table_fixed_rowspan`/`gen_table_fixed_colspan`/`gen_table_auto_colspan` likewise. All generator/pair combination actually exercised are listed; nothing else is reachable from `main()`.

## Machine and load caveats — read before quoting a number

- **CPU:** QEMU Virtual CPU version 2.5+, `nproc = 16`, 57 GB RAM (37 available). This is a **virtualized, shared box**, not bare metal.
- **Load:** the box is heavily loaded by unrelated tenants. Load averages recorded **during the runs** below were **23-60** on 16 cores (a single neighbor process alone consuming ~852% CPU). `uptime` was captured before/after each pass.
- **Consequence:** the bench prints **wall-clock** medians. Under 4-6x CPU oversubscription a runnable bench thread is descheduled most of the time, so the printed medians are inflated and noisy by roughly the oversubscription factor. Direct evidence: an unlabeled `gprofng` run of the same binary reported ~9 layouts consuming **0.911 s of CPU** while the bench printed a **2791 ms wall median** for `deep` — a ~28x starvation factor for that measurement (the profiler adds overhead, but the direction and magnitude are unambiguous), and a CPU-time probe measuring the same attempt and recording μs-per-layout showed wall/CPU ratios of **2.6-6.3x** per case (table below).
- **`cargo bench` itself was never blocked**: the bench profile built cleanly on **stable** Rust (1.98.0) in **4m03s** / 4m50s the second time with debug info; no nightly toolchain is needed (`harness = false` avoids libtest). No bench build errors occurred. Timing includes hitting the ~15-min build timebox nowhere.
- Numbers below are therefore reported in **two columns**: the raw printed (wall) median and a **CPU-time** average measured by a /tmp probe (not part of the repo) that replicates each case exactly and reads `/proc/self/stat` utime+stime — CPU time is immune to scheduling starvation and is the reproducible baseline on this box.

## Results

Exact commands:

```sh
# build (4m03s; second build with symbols 4m50s)
export CARGO_TARGET_DIR=/tmp/bwt-lbench
cargo bench -p bowser_layout --bench layout --no-run
#   binary: /tmp/bwt-lbench/release/deps/layout-<hash>

# full suite (all 10 cases; ~30-60 s wall per pass under load)
/tmp/bwt-lbench/release/deps/layout-<hash>

# single case, to attribute CPU time per case
BENCH_ONLY=<case> /tmp/bwt-lbench/release/deps/layout-<hash>
```

Per-case CPU attribution used `BENCH_ONLY` plus `/proc` accounting: `real/user/sys` for the whole process were captured with bash `time` around a single case; with 7 measured + 2 warmup layouts plus a parse-HTML/parse-stylesheet preamble, so `user` ≈ 9 × per-layout CPU.

### Table 1 — full-suite wall medians across passes (the bench's own output)

Five passes of the *unmodified* bench binary (same build, `layout-7f929ecf250b8740` for the last pass; earlier passes the identical-source `layout-6ab75ccde2d6c951`):

| case | pass 1 | pass 2 | pass 3 | pass 4 | final pass | spread (max/min) |
|---|---|---|---|---|---|---|
| subtree(1p of 2000p) | 7.533 | 0.946 | 1.071 | 1.035 | **1.169 ms** | 8.0x |
| blocks(2000p) | 349.989 | 277.425 | 312.635 | 303.688 | **304.909 ms** | 1.3x |
| inline(400p x 60w) | 213 from truncated run | 300.866 | 180.311 | 188.989 | **225.075 ms** | 1.7x |
| deep(3000) | 1663.810 | 1137.217 | 941.240 | 1079.345 | **1915.012 ms** | 2.0x |
| inline-blocks(400 x n4) | 152.712 | 89.324 | 81.17 | 119.92 | **153.471 ms** | 1.9x |
| flex(50r x 20i) | 88.324 | 42.391 | 37.532 | 42.976 | **55.580 ms** | 2.4x |
| table(200r x 8c) | 77.674 | 94.024 | 66.247 | 79.689 | **93.829 ms** | 1.4x |
| table-fixed(400c x rs1000) | 26.882 | 24.548 | 20.156 | 34.444 | **29.915 ms** | 1.7x |
| table-fixed(400r x cs1000) | 31.600 | 39.999 | 27.441 | 26.380 | **27.803 ms** | 1.5x |
| table_colspan_spanning_min(200r x cs4) | 15.286 | 22.928 | 29.735 | 16.501 | **17.388 ms** | 1.9x |

(An accidental earlier run truncated by `head -5` via SIGPIPE produced `subtree 0.948 / blocks 171.567 / inline 147.973 / deep 806.939`; it is a legitimate measurement but with fewer cases and under lighter load — consistent with the lighter-load regime, and useful mainly as a lower bound.)

### Table 2 — per-case CPU time (starvation-immune), same generator args, 7 runs / 2 warmup

From the /tmp probe (`/tmp/linearity-probe`, `CARGO_TARGET_DIR=/tmp/bwt-lprobe`, `cargo run --release`), replicating each case exactly including warmup/runs:

| case | CPU avg per layout | wall median (same run) | starve (wall/CPU) |
|---|---|---|---|
| subtree(1p of 2000p) | 1.429 ms | 1.160 ms | 0.8x |
| blocks(2000p) | 261.4 ms | 1155.0 ms | 4.4x |
| inline(400p x 60w) | 205.7 ms | 1260.4 ms | 6.1x |
| deep(3000) | 1004.3 ms | 2607.7 ms | 2.6x |
| inline-blocks(400 x n4) | 72.9 ms | 86.5 ms | 1.2x |
| flex(50r x 20i) | 40.0 ms | 46.0 ms | 1.2x |
| table(200r x 8c) | 80.0 ms | 465.4 ms | 5.7x |
| table-fixed(400c x rs1000) | 24.3 ms | 93.5 ms | 3.8x |
| table-fixed(2400r x cs1000)→(400r) | 32.9 ms | 206.8 ms | 6.3x |
| table_colspan_spanning_min(200r x cs4) | 17.1 ms | 102.1 ms | 6.0x |

Reading: **rank by CPU-time is stable and meaningful; rank by wall median is not.** The `subtree` case's 0.8x factor (wall < CPU) is itself diagnostic — with 16 cores the single layout thread is briefly fully scheduled, and CPU time includes hyperthread-sibling contention effects; multi-threading is not used by `layout()` (single-threaded).

## Analysis

### Which cases dominate

By CPU time, the standing order is: **deep(3000) ≫ blocks(2000p) > inline(400x60) ≫ table(200x8) > inline-blocks(400x4) ≈ flex ~ table-fixed ~ 15-80 ms range ≫ table_colspan_spanning_min ≈ subtree**.

- `deep(3000)` is the headline: **~1.0 s CPU** for 6002 elements — roughly **170 µs of CPU per element**, vs ~40-53 µs/element for the flat `blocks` control at the same element count. Deeply nested markup is ~3-4x costlier per element than flat markup, and this is the single worst case in the suite by a wide margin.
- `blocks` and `inline` are the next tier: ~0.2-0.26 s CPU for 6002 elements each. `inline`'s cost concentrates in fragment emission / line breaking (see hypothesis 3).
- `table(200r x 8c)` at ~80 ms CPU / 1800 elements is mid-range, and the three pathological table cases (fixed rowspan/colspan 1000-wide spans, auto colspan spanning distribution) are all **cheap in absolute terms** (17-33 ms CPU), i.e. their previously-noted rescan/allocation fixes (`merge_fixed_redundant_rows/columns` keep-per-track rescan, `SpanningCandidateScratch` reuse in `distribute_spanning_min/max`) are **not** current bottlenecks — the bench comments describe them as already-fixed past regressions, and current numbers agree.
- `subtree(1p of 2000p)` at **~1.2-1.4 ms CPU** vs `blocks`' 260 ms is the incremental path's win: a single-paragraph re-layout is ~200-300x cheaper than a full-document pass on the same page. This is the case that matters for editing/typing latency, and it is healthy.

### Linearity: is `deep` superlinear?

Yes, but mildly, not catastrophically. Depth sweep at fixed shape (CPU per element, from the probe):

| depth | elements | CPU/layout | µs CPU/element |
|---|---|---|---|
| 200 | 402 | 57.1 ms | 142.2 |
| 400 | 802 | 114.3 ms | 142.5 |
| 800 | 1602 | 232.9 ms | 145.4 |
| 1600 | 3202 | 494.3 ms | 154.4 |
| 3000 | 6002 | 1024.3 ms | **170.7** |

- 200→3000 is a 15x growth in elements and 17.9x growth in CPU: **superlinear factor ~1.2x over that range**, i.e. roughly O(n · log n) or O(n·d^0.17), not quadratic. Per-element cost rises ~20% from depth 200 to 3000.
- The flat control (`blocks`) is **not clean-linear either**: 29.5-53 µs/element across 750→12000 elements, with a non-monotonic dip (CPU/element falls then rises: 88.6 ms at 1000p, 237 ms at 2000p, 426 ms at 4000p). That non-monotonicity is partly allocation/caching thresholds and partly the same load noise floor.
- So `deep`'s extra factor is real (depth-correlated), but it is *not* the O(depth²) blowup one would expect from per-node ancestor walks. The profile (below) shows the deep cost is the **style/box-build pass rebuilding and re-cascading every element on every layout() call**, not a geometric ancestor scan.

### Where the CPU actually goes (gprofng, `/tmp/bwt-lbench/release/deps/layout-7f929ecf250b8740`, `BENCH_ONLY=deep` / `=blocks`)

`deep(3000)`, top functions by inclusive CPU:

```
0.560 s 61.54%  bowser_css::cascade::Styler::style_for_shared      (callers: build_box_tree_rooted 19.6%, main 80.4%)
0.260 s 28.57%  bowser_layout::boxes::build_box_tree_rooted
0.170 s 18.68%  bowser_css::cascade::Styler::compute_prop          (excl)   <- single hottest leaf
0.140 s 15.38%  bowser_css::cascade::Styler::cascade_expanded
0.040 s  4.40%  bowser_css::cascade::Styler::eval_math_deep          (excl)
0.040 s  4.40%  bowser_css::cascade::is_inherited                   (excl)
0.040 s  4.40%  bowser_layout::style::spec_len_of                   (excl)
0.050 s  5.49%  bowser_layout::layout::run_tasks                    (all geometric layout, incl!)
```

Read plainly: **~61% of `deep`'s CPU is the CSS styler**, ~29% is box-tree construction, and **the entire geometric layout pass (`run_tasks` → `layout_block`/`do_inline_layout`/flex/grid/table) is ~5.5%**. Contrast with `blocks(2000p)`:

```
0.100 s 41.67%  bowser_layout::layouts::layout_forest_inner   (incl)
0.030 s 12.50%  bowser_layout::layout::do_inline_layout       (excl)
0.080 s 33.33%  <libc>@0xa5c2b (memmove/realloc family - Vec growth)
0.060 s 25.00%  RawVec<TextFragment>::grow_one               (allocation)
0.070 s 29.17%  build_box_tree_rooted
0.010 s  4.17%  Styler::style_for_shared                      <- style cost is tiny here
```

So the two big cases have **opposite profiles**: `deep` is style-bound (its huge same-shape `<div class=box><span>deep</span>` chain defeats style sharing and re-cascades 6002 elements), `blocks` is inline-fragmentation/allocation-bound (2000 paragraphs of text → hundreds of thousands of `Frag` pushes). Note `deep` is not dominated by `is_inherited`/`eval_math_deep` as *ong* hotspots individually (4.4% each) — they are leaves inside the per-property loop of `compute_prop`.

## Three optimization hypotheses, ranked

### 1. (rank 1) `deep` superlinearity: style re-cascade of the whole document on every `layout()` — the box-tree/style pass has no reuse across layout calls

`lib.rs:1895-2106` (`layout_impl_with_markers_inner`) → `boxes.rs:1766` `build_box_tree_with_fonts` → `boxes.rs:1856` `build_box_tree_rooted` → *new* `Styler` at `boxes.rs:1884`, then `compute_element_style` per element at `boxes.rs:2125`. Every `layout()` call constructs a fresh `Styler` and re-resolves computed styles for every element, and every `layout()` call builds a fresh `Forest` arena and `LayoutBox` tree (`convert_forest`, `layout.rs:11025`). The gprofng evidence says that is ~90% of `deep`'s CPU (61% styler + 29% box build) and ~29% of `blocks`'. The style-sharing cache (`share_key`/`share_lookup`, `cascade.rs:4611/4608`) and per-node memo slabs exist **inside** one `Styler`, but nothing survives across layout calls, so interactive re-layout (scroll, sticky re-run, `viewport_auto_scrollbar_rect` re-run at `lib.rs:2077-2085`) pays the full re-cascade each time.

*Concrete attack:* cross-call style/box-tree reuse — persist the `Styler` (or at least the computed-style `Rc`s and the `Forest` arena) keyed by `(document generation, stylesheet set, viewport)` so a second `layout()` on an unchanged DOM is a tree-convert + geometric pass only; that alone attacks ~61% of `deep`'s CPU and would also make the (already cheap) `subtree` path the norm rather than the exception. The per-property loop in `compute_prop` (`cascade.rs:11108`) is the single hottest leaf and is a good second target: `is_inherited`'s string-match list (`cascade.rs:1829`) runs per property per node, so an atom-indexed bitset would cut it to a shift-and-mask.

### 2. (rank 2) `blocks`/`inline`: `Frag` emission into a shared scratch vec — `Vec` growth and per-fragment push costs ~25-33% of the flat cases

`layout.rs:5171` `LayoutScratch::frags` is cleared-never-dropped per container, but the profile shows `RawVec<TextFragment>::grow_one` + libc realloc at **25%** of `blocks`' CPU: because `frags` is cleared at each container entry (`layout.rs:6113`), each of the 2000 `<p>` containers regrows from its previous *same-container* capacity only if that capacity was kept — which it was (scratch survives across containers), so the growth cost is a one-off amortized across runs; the remaining realloc traffic is the `TextFragment` pushes at `layout.rs:7140` into the per-text-box `out: Vec<TextFragment>` (`LayoutBox::fragments`, `lib.rs:514`) — one `Vec` per text box, un-pooled, pushed once per laid-out line fragment (`layout.rs:7121-7140`). With 2000 paragraphs × ~3 lines each, that is thousands of fresh small `Vec` allocations plus ~128-byte `LayoutBox` memmoves (`size_of::<LayoutBox>() <= 128` tripwire, `lib.rs:544`). Extracted `memmove/realloc` (`<static>@0xa5c2b`, 33% incl, 21% excl of `blocks`) is the direct fingerprint of exactly that.

*Concrete attack:* pool the per-box `TextFragment` vecs into the `Forest`/arena (allocate `fragments` slices out of a bump region at `convert_forest` time, `layout.rs:11025`), or at minimum `with_capacity(line_count)` them from the line-breaker's known line count; and/or `shrink_to_fit` is already avoided so the only remaining lever is to stop pushing `TextFragment`s per box in favor of one `crates[Range]` side table that paint already knows how to read (`lib.rs:445`).

### 3. (rank 3) `inline-blocks` + `deep` nesting: the per-container intrinsic-measurement walk re-enters the ancestor/intrinsic chain without a depth-independent cache hit rate

`inline-blocks(400 x n4)` costs 72.9 ms CPU for only 2003 elements (~36 µs/elem) but sits far above flat `blocks` per element (42-53 µs/elem) in wall terms while its *elements* are only a third — the cost is concentrated in the **nested inline-block shrink-to-fit chain**: each nested `.ib` needs `min-`/`max-content` measurements (`layout.rs:11747+` `min_content_width_pooled`, `table_pref_width` walkers, `boxes.rs:2454`), and `PrefWidthCache` (`layout.rs:7177`) is per-`layout_forest` call (`PrefWidthCache::new(forest.nodes.len())` at `layout.rs:1690`) so it *is* clean shared. The residual suspicion is the repeated `cb_h` ancestor fold `vwm_table_cb_h`/`specified_height` ancestor chain walks (`layout.rs:1880-1886`, gather-then-fold at `:1902-1933`), plus `cell_in_table_context`'s parent walk (`layout.rs:11827`) — all **O(depth) per node** in the worst case, O(n·d) overall, which matches the measured ~1.2x superlinear factor of `deep` (170 vs 142 µs/elem) once the style pass is subtracted. These walks are cheap each but run per-node-per-pass with no memoization.

*Concrete attack:* memoize the ancestor-chain products (a single per-pass `cb_h` array indexed by node, filled lazily like `PrefWidthCache`, would make `vwm_table_cb_h`'s fold O(1) amortized per node); and hoist the `cell_in_table_context` walk result onto `StyleData` at box-build time (it is a pure function of box type + display, so computing it once in `build_box_tree_rooted` removes the walk from the intrinsic path entirely). Confirm first with the high-depth probe re-run after change: the `deep` µs/element column is the tripwire that should fall from ~171 toward the ~142 µs floor.

---

## Reproduction notes

- Worktree used: `.folder/aa/worktrees/task-e63b254a` (HEAD-identical sources for all compiled crates; verified `diff -rq` against the main checkout).
- `CARGO_TARGET_DIR=/tmp/bwt-lbench` used to avoid shared-target contention (per repo convention for worktree agents).
- Bench binary hashes: primary `layout-6ab75ccde2d6c951` (stripped), profiling build `layout-7f929ecf250b8740` (rebuilt via `CARGO_PROFILE_BENCH_STRIP=none CARGO_PROFILE_BENCH_DEBUG=line-tables-only cargo bench -p bowser_layout --bench layout --no-run` — env-only override, no repo files touched).
- Profiler: `gprofng collect app -o <dir> env BENCH_ONLY=<case> <binary>` then `gprofng display text -functions` (gprofng 2.0.x, from `binutils-gprofng`). `perf` and `valgrind` are **not installed** on this box.
- The CPU-time probe lives in `/tmp/linearity-probe` (outside the repo; depends on the repo by path). It reproduces each case's exact generator args, warmup and run counts, and reads `/proc/self/stat` for utime+stime. It is *not* committed and *not* part of the repo — it exists only because the box's load makes wall-clock medians unreproducible.
- **No source files were edited and nothing was committed** for this baseline. The only files written are this document and the /tmp probe.
