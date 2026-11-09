# Bowser loop state

## Environment
- cargo at `/usr/local/bin/cargo`. ALWAYS `export PATH=/usr/local/bin:$PATH`.
- **Parallel `cargo test -p bowser_paint --lib` SIGSEGVs on this box — PRE-EXISTING at HEAD.** Serial
  `-- --test-threads=1` passes. Always gate paint with serial runs. wgpu tests need
  VK_ICD_FILENAMES=/opt/meta-chromium/vk_swiftshader_icd.json.
- FONT ENV: /usr/share/fonts rebuilt (Nov 1); ONLY DejaVu now (Sans covers Arabic, Serif does NOT).
- Repo state: branch **develop**, ahead of origin by 3. Wave 87 font fallback COMMITTED: `2ff6df1`
  "feat(paint): font fallback chain and mixed-script shaping" (incl. covers_arabic guard for
  shape_text_mixed_script_segments). Transform individuals done: aa2769c + 7bb9427.
- AGENTS.md: std-only deps, no unsafe w/o SAFETY, tests required, scoped imperative commits,
  never push to master/main. .folder/aa/config.toml has an unrelated local modification (leave it).

## THIS TURN: 4 parallel subagents IN FLIGHT (isolated worktrees, spawn-time state = commit 2ff6df1)
1. s1-font-fallback: verify+finish wave 87 (serial paint tests; gap tests: no-cover→primary .notdef
   stability, chain order, install/generation invalidation; fix bowser_js bindings.rs ~L41259
   `parse_scroll_extents_relative_block_in_inline` 405|405 pin → equality+tolerance band).
2. s2-css-transforms2: transform-box/transform-style/backface-visibility — parse in value.rs,
   COMPUTED_PROPS in cascade.rs (APPEND AT END ONLY — index-baked), cssom getters in bindings.rs
   copying the translate/rotate/scale pattern from 7bb9427.
3. s3-shadow-dom: survey first (much exists: tree.rs ShadowRootMode, sink start_shadow_root,
   dom Element.shadow_root, bindings n_attachShadow ~L13088, cascade style_parent routing); gaps:
   attachShadow reachability + mode validation + shadowRoot exposure, declarative closed mode,
   light-DOM querySelector encapsulation tests, shadow-tree script execution.
4. s4-canvas2d: NEW bindings_canvas.rs (getContext('2d') identity reuse, null for webgl/unknown,
   fillStyle/strokeStyle/lineWidth, fillRect/strokeRect/clearRect, paths, save/restore,
   2D affine transforms; command accumulation, no JS rasterization), boxes.rs 300x150 intrinsic,
   display_list.rs canvas item + cpu.rs rasterization reusing quad/border machinery, golden-style test.

## MERGE PROTOCOL (after task tool returns)
- worktree_apply ONE AT A TIME (names from task result); after each: `cargo check --workspace --all-targets`.
- bindings.rs conflict risk is LOW (regions: s1 ~L41259 test, s2 transform getters region,
  s3 ~L13088, s4 mod hook + registration) — resolve by hand if any.
- Commit each feature separately with scoped imperative messages (e.g.
  "css: transform-box, transform-style, backface-visibility", "dom: shadow root encapsulation
  hardening", "js: canvas 2d context vertical slice"). Do NOT include .folder/aa/* in commits.
- Final gate: cargo fmt --check; clippy -D warnings on touched crates; serial scoped tests.
  Full tools/wave-gate.sh (fmt+clippy+debug+release tests) only if time allows. DO NOT push
  unless the gate is green (and pushing is to origin/develop only).

## NEXT TURN: fresh decomposition (pick 4 AFTER grep-verifying what exists; survey-first prompts)
Candidates to verify then decompose: Selection/Range API (getSelection); ResizeObserver/
IntersectionObserver stubs; canvas follow-ons (gradients, fillText/measureText, drawImage);
Pointer Events; CSS aspect-ratio/contain/overscroll-behavior support level; FormData/fetch
request bodies; requestIdleCallback/queueMicrotask/EventTarget completeness. Grep first, then
write prompts that say what ALREADY exists so subagents verify+finish instead of redoing.

## s3 shadow-DOM survey findings (worktree task-554db569)
- Baseline greens: bowser_dom shadow 21 ok; bowser_html dsr 10 ok; bowser_js attach_shadow 3 ok; bowser_css full lib 645 ok; bowser_app script 116 ok. cargo check dom/app/css/js/html clean.
- (a/b/c) n_attach_shadow (bindings.rs L13100) + n_shadow_root_get (L13154): closed roots ALREADY hidden from shadowRoot getter (open-only match). Mode dict via dict_get "mode", arg_to_string coercion — attachShadow('open') string is a TypeError (docs say must be object). Double-attach → err_type. All verified by 3 existing tests via proto_attr/call_method fixtures.
- (d) Declarative: tree.rs insert_template_element L5938 + declarative_shadow_root L3489 (only shadowrootmode attr; legacy `shadowroot` attr NOT handled — grep shows no plain-"shadowroot" match anywhere in tree.rs). NodeSink collects shadow children; 10 dsr tests green incl. fragment opt-out. NO legacy shadowroot → gap (small: spec deprecated it as open alias).
- (e) Encapsulation: shadow fragment UNLINKED (alloc'd DocumentFragment never linked as child; shadow_hosts map). Document::descendants/walk_preorder/query_selector/get_element_by_id walk from doc root → cannot enter shadow tree. id index: parse-time gate shadow_stack.is_empty() (lib.rs L5304); note_attach_if_attached → is_attached false for unlinked frag so light lookups miss; dom test dsr_ids_inside_shadow_are_unindexed green. Inside-out lookup: element.querySelector on shadow-root wrapper — the wrapper shares element_proto, n_element_query_selector uses element_query_all_in(doc, node=frag) + descendants(frag) — walks frag subtree only, no leak out. Needs a JS-level test for the inside direction (querySelector on shadowRoot works only if wrapper for frag is an *element* wrapper... NOT: DocumentFragment wrapper shares element_proto per comment at 5193! need to verify — comment says shadow root wrapper shares element prototype so appendChild works; querySelector should also work).
- (f) Script in shadow trees: script_execution_eligible (tree.rs) gates only on template ancestor, NOT on dsr/shadow — a <script> inside <template shadowrootmode> executes mid-parse (parser path). collect_script_refs (bowser_app script.rs) walks document.descendants → shadow scripts invisible to post-parse collection (matches "only the inline scripts ran" — but mid-parse executor did run them, and filter_handled_scripts fingerprint matching may mis-attribute. Imperatively-attached (JS attachShadow then innerHTML) scripts never execute — same as real browsers? NO: real browsers DO run scripts inserted via innerHTML? No — innerHTML never executes scripts in real browsers either. But appendChild'd script elements should execute on insertion — that's not implemented generally (not shadow-specific). So (f) is: declarative-shadow scripts execute (parser), imperative-attach via appendChild is a general engine gap not shadow-specific.
- (g) Cascade: style_parent routes frag→host for inheritance + custom props; 8 shadow cascade unit tests green (inherit-from-host, var, nested, sharing isolation). But ENCLOSURE the other way: an author rule in the LIGHT document (e.g. `#host span`) still matches inside the shadow tree (collect_sheet has no tree-scope boundary) — real spec-enclosure gap but engine-wide (document stylesheets apply to shadow content here by design: "shadow stylesheets are not part of the embedder's audited stylesheet set" — engine parity decision documented in mark_style_localized). Worth one computed-style test through the shim to document current behavior.
