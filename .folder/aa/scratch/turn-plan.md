# Turn plan: 8 parallel eco slices (spawn @ 32aa2b8)

Prompts written with grep-verified facts. All subagents MUST:
- export PATH=/usr/local/bin:$PATH
- bowser_paint tests: `-- --test-threads=1` (parallel SIGSEGV pre-existing)
- tests required for new code; std-only; no unsafe without SAFETY comment
- scoped commits not by subagents (they leave worktrees; orchestrator commits)

Slices:
1. s1-canvas2d-js-bindings (bowser_js, NEW bindings_canvas.rs)
2. s2-canvas2d-raster (bowser_paint display_list + cpu + golden)
3. s3-forms-validation (bindings.rs FormData + validity)
4. s4-mutation-observer (bindings.rs MutationObserver)
5. s5-idle-callbacks (bindings_timers.rs)
6. s6-fetch-body (bowser_net + bindings.rs Response body kinds)
7. s7-mq-matchmedia (bowser_css parse extension + matchMedia/MediaQueryList)
8. s8-history-api (bindings_storage.rs StubHistory + app tab popstate)

Conflict map (resolve by hand on merge):
- bindings.rs: s1 registers natives (canvas), s3 (FormData/validity), s4 (MutationObserver),
  s6 (Response body). ALL in different regions but same file → hand-resolve, keep both.
- bindings_timers.rs: only s5.
- bowser_css parse.rs: only s7.
- bindings_storage.rs: only s6 (RESPONSE_KEY region) and s8 (history region).
- bowser_paint: only s2.
- app/tab.rs: only s8 (session history + popstate).

After merge: cargo check --workspace --all-targets once per applied worktree; fmt --check;
clippy -D warnings on touched crates (js, paint, css, net, app); serial scoped tests; separate
scoped imperative commits per feature.
