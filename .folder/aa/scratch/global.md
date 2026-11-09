# Bowser loop state

TURN COUNTER: turn 5. Position: doing feature work DIRECTLY (eco rate-limited in practice).

## !!! CRITICAL DISCOVERY (turn 4, verified) !!!
- **`eco` IS RATE-LIMITED despite the mandate.** 8 concurrent → 7/8 dead at step 1 ("rate limited retry after 3s"). Also spawned subagents DO NOT survive the turn boundary.
- STRATEGY: DO THE WORK DIRECTLY in the main workspace. Spawn at most 2-3 concurrent eco subagents as a probe each turn on small well-specified slices. A dying subagent's partial stdout can still carry analysis.

## Environment (CORRECTED turn 5)
- cargo at /usr/local/bin. ALWAYS `export PATH=/usr/local/bin:$PATH`.
- **VK ICD: `/opt/meta-chromium/vk_swiftshader_icd.json` DOES NOT EXIST (stale).** Working: `VK_ICD_FILENAMES=/usr/lib/chromium/vk_swiftshader_icd.json` (fast) or `/usr/share/vulkan/icd.d/lvp_icd.json` (lavapipe, slower). Without it, all wgpu_be::tests fail with "no Vulkan adapter available".
- Parallel `cargo test -p bowser_paint --lib` SIGSEGVs (pre-existing). Use `-- --test-threads=1` (note: flag goes after `--`).
- Repo: branch develop. AGENTS.md: std-only, tests required, scoped imperative commits, keep .folder/aa/* OUT of commits.

## Canvas slice status (turn 5 verified)
- HEAD 32aa2b8 had canvas.rs registry only. UNCOMMITTED WIP in tree covers: canvas.rs full raster (bake_rgba8_at, fill/stroke/clear/polygon cmds, node_canvas map), display_list.rs DisplayItem::Canvas + builder emission for el.tag_name=="canvas", cpu.rs paint_canvas + bake cache, wgpu_be.rs DrawCanvas op + canvas_cache. fonts.rs/text.rs diffs are fmt-only reflows.
- `cargo check -p bowser_paint` clean. NEED: full serial test run with correct ICD, then COMMIT.
- MISSING after paint side: bindings_canvas.rs in bowser_js (getContext 2D, fillStyle etc, CTM, recording), then JS tests + app wiring.
- CanvasDesign in canvas-design.md scratchpad still accurate on conventions (bindings def_native at bindings.rs ~L5922, wrap_node, after_dom_mutation, dict_get, arg_to_string, err_type).

## Wave-87 remaining slices (priority order)
1. COMMIT paint-side canvas (after test run) → then bindings_canvas.rs (s1 completion).
2. s3-forms-validation (checkValidity/validity/FormData) — grep-verified ABSENT.
3. s4-mutation-observer, s5-idle-callbacks, s6-fetch-body, s7-css-mq-matchmedia, s8-history-popstate.
4. AFTER each slice: cargo fmt -p <crate>, clippy -D warnings, scoped serial tests, commit separately (imperative scoped message, NO .folder/aa/*).

## NEXT TURN
1. `git log --oneline -5` — see what landed.
2. Continue: bindings_canvas.rs if not done; else next slice in order.
3. Probe eco with 2-3 concurrent spawns max on small independent slices.
