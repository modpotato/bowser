# s3 shadow DOM task list
Survey done. Remaining:
1. Verify shadow-root wrapper supports querySelector from inside (read wrap_node for DocumentFragment / element_proto share).
2. Write tests in bowser_js bindings.rs test module:
   - shim_result 1: attachShadow({mode:'open'}) reachability: root.appendChild works, document.getElementById must miss shadow content, el.shadowRoot.querySelector finds it.
   - shim_result 2: getElementById/visibility of ids inside imperative shadow root (shim path — NOTE: attachShadow/appendChild NOT in parse shim native set; check def list at 23700ish. If absent, write dom-level test instead for imperative; shim tests only for declarative paths).
   - shim_result 3: declarative shadowrootmode=open: el.shadowRoot must exist and expose content (b) getElementById must miss `sk`, closed must give null shadowRoot.
   - shim_result 4: inner->outer leakage: script inside shadow root querying `document.querySelector('#light')` — SEES the light DOM (document-level query; spec says document.querySelector from a script runs scoped to document, fine) vs shadowRoot.querySelector must NOT see light DOM.
   - app-level (bowser_app parse_layout_hook-style): script inside <template shadowrootmode=open> executes (f parser-side green test).
   - cascade: shim getComputedStyle test: #host span { color: red } — document whether light rule styles shadow content (document behavior; if red, that's the engine-parity decision — assert current, and DON'T change).
   - mode checks: attachShadow('open') string, bad mode, double attach — already dom/html unit tested at bindings fixture; but the SHIM path lacks attachShadow? verify.
3. Legacy `shadowroot` attr: spec says parsed as open; NOT implemented (tree.rs matches shadowrootmode only). Add: find attr "shadowroot" → treat as mode open (WHATWG: the shadowroot attribute is an alias → open). Implement in declarative_shadow_root.
4. VERIFY: fmt/clippy + scoped serial tests dom/html/js/app/css.
