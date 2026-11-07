# Bowser loop state (iteration N)

## Environment
- cargo at `/usr/local/bin/cargo` (NOT ~/.cargo/bin — that path fails).
- Build+test of all 11 crates takes a while; run in background via shell_start.
- Plan doc: PLAN.md (waves A–H done, repo now at wave 86 per git log — plan doc lags).
- transforms.md is STALE (describes wave-34 state); HEAD has full 2D transform rendering,
  PushTransform/PopTransform in both CPU and WGPU backends, filter.rs with full filter
  chain resolution, cbprops.rs (will-change/perspective/contain/backdrop-filter CB triggers).
- AGENTS.md rules: std-only deps, cargo fmt + clippy -D warnings green, tests required.

## Session findings
- Baseline `cargo check --workspace` was started; a `cargo test --no-run` follows it (session 56be7cae).
- Remaining known gaps to consider for the "big stroke":
  1. Individual transform properties (`translate`/`rotate`/`scale` props) not registered?
     (transforms.md said not registered — verify: grep props::TRANSLATE etc.)
  2. transform-origin parse exists; transform-box, backface-visibility, transform-style?
  3. 3D transforms flattened/perspective interaction.
  4. PLAN.md status section lags reality badly (says waves A–H).
