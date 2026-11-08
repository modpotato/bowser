# Bowser loop state

## Environment
- cargo at `/usr/local/bin/cargo`. ALWAYS `export PATH=/usr/local/bin:$PATH`.
- **Parallel `cargo test -p bowser_paint --lib` SIGSEGVs on this box — PRE-EXISTING at HEAD** (reproduced
  with all WIP stashed; serial `-- --test-threads=1` passes). Environmental wgpu/teardown flake.
  Gate paint with serial runs, or scoped modules. Do NOT chase it as a code regression.
- FONT ENV: /usr/share/fonts rebuilt (Nov 1); ONLY DejaVu now (Sans covers Arabic, Serif does NOT).
  Env-fragile pins: paint `shape_text_mixed_script_segments` (FIXED in wave-87 WIP via covers_arabic
  guard); js `parse_scroll_extents_relative_block_in_inline` still pins "405|405" — STILL TO FIX
  (equality + tolerance band per plan, in crates/bowser_js/src/bindings.rs ~L41259).
- PLAN.md stale (waves A–H; reality wave 87+). transforms.md stale.
- wave-gate: tools/wave-gate.sh (fmt, clippy -D warnings, debug tests, release tests); needs
  VK_ICD_FILENAMES=/opt/meta-chromium/vk_swiftshader_icd.json for wgpu tests.

## Wave 87 (font fallback chain) status — WIP IN WORKTREE, ~913 lines, UNCOMMITTED
- Files modified: crates/bowser_paint/src/{fonts.rs,text.rs,cpu.rs,wgpu_be.rs}.
- Design landed: FontCache.chains (RefCell<FnvHashMap<FontKey, Arc<FallbackChain>>>), ChainFace
  {key, data: FontData, charmap}, FallbackChain::primary/face_at/len/iter; FontData carries chain
  (fallback_chain()); ShapedGlyph.face: u16; text.rs coverage_runs() segmentation + chain_ptr in
  ShapePrefix; backends per-glyph face_at. Install clears chains (generation bump).
- `cargo check --workspace --all-targets` GREEN at this state. Serial paint tests passed in prior
  session (incl. per_char_fallback_shapes_through_covering_face, coverage_runs_* tests).
- NEXT: serial paint gate → commit as `wave 87: per-character coverage-based font fallback chain`.

## THIS TURN: 4 parallel subagents after the WIP commit (worktrees snapshot committed state!)
1. font-fallback verify+finish: serial paint tests, fix js 405 test (equality+band), fmt/clippy.
2. css transforms2 aux props: transform-box / transform-style / backface-visibility — need COMPUTED
   SLOTS in bowser_css/src/cascade.rs COMPUTED_PROPS (append at END only, never mid-list!),
   value parsing in value.rs, cssom getters in bowser_js/src/bindings.rs. Note translate/rotate/
   scale/transform already done (7bb9427 + aa2769c); perspective/filter/backdrop-filter already
   have CB-trigger handling in cbprops.rs. Add the 3 missing keywords parse+compute+getComputedStyle.
3. shadow dom: substantial parts EXIST: bowser_dom/lib.rs Element.shadow_root (ShadowRootData,
   declarative `<template shadowrootmode>`), bowser_html sink start_shadow_root, tree.rs ShadowRootMode,
   js bindings n_attachShadow (~L13088), cascade style_parent routes shadow host→children.
   Task: verify existing coverage, wire gaps (closed-mode encapsulation in querySelector/computedStyle?
   attachShadow on production element proto?), tests.
4. canvas2d stub: NOTHING exists (no getContext/fillRect in bowser_js). Layout boxes.rs treats
   <canvas> as replaced (~needs 300x150 default intrinsic). Plan: new bowser_js bindings module
   (bindings_canvas.rs) with getContext('2d') returning 2d ctx object; fillRect/strokeRect/clearRect
  accumulate into a per-canvas pixel buffer or display item; paint display_list support; keep deps
   std-only (reuse tiny-skia via bowser_paint cpu as rasterizer if needed).
   NOTE conflict risk: subagents 2/3/4 all touch bowser_js/src/bindings.rs (57k lines). Instruct each
   to put new code in NEW FILES/modules (bindings_canvas.rs etc.) with minimal in-file edits to
   separate regions; apply worktrees sequentially and re-check.

## Merge plan (after subagents return)
- worktree_apply one at a time; after each: cargo check --workspace --all-targets; resolve
  bindings.rs conflicts by hand if any; commit each feature separately (scoped messages);
  final: fmt + clippy + debug tests + release tests via tools/wave-gate.sh.
- Wave numbering: this is wave 87 (font fallback) then 88 follow-ons per feature.
