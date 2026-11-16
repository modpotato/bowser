# JS API gap audit — 2026-11 (current checkout)

Scope: `crates/bowser_js/src/**/*.rs` and `crates/bowser_app/src/**/*.rs` at
`HEAD ab060cc` with the three known uncommitted fetch-init files present
(`bindings.rs`, `bindings_abort.rs`, `bindings_blob.rs`; `git status` at audit
time). Docs-only: no source edits, no commits. Verdicts are **PRESENT** (with
file:line) or **ABSENT** (grep evidence). "PRESENT" always means reachable
from the page global in `install_web_apis_inner` (`bindings.rs`), or from the
core engine install path (`vm.rs`), not merely a Rust helper.

Grep recipe (case-insensitive fixed-string, `*.rs`, both source trees):

```
grep -rniF --include='*.rs' '<TERM>' crates/bowser_js/src crates/bowser_app/src
```

Caveat on WPT numbers: this checkout has NO WPT source checkout
(`vendor-sources/wpt` / `wpt/` absent; only `vendor-sources/test262` is
present). Coverage ranks below are **qualitative** (test-directory breadth
known from the WPT layout and this repo's triage docs), not measured pass
rates. `crates/bowser_wpt/docs/TRIAGE.md` and `exploration/test262-triage-snapshot.md`
are the local evidence for what can/cannot be measured here.

## Verdict table (all 20 requested surfaces; DOMParser and XMLSerializer audited separately)

| # | Surface | Verdict | Evidence / note |
|---|---------|---------|-----------------|
| 1 | WebAssembly | **ABSENT** | `WebAssembly`: 0 hits in both trees. Only `wasm` MIME in `bowser_app/src/wpt_driver.rs:2946-2947`. Feasibility: very low — needs a bytecode interpreter/compiler; `AGENTS.md` forbids new deps without approval. |
| 2 | DataView | **PRESENT** (engine) | `builtin_reflect_proxy.rs:6676` ctor, `:6653-6662` all 16 getters/setters, `:6699` `global.DataView`; install via `vm.rs:15943` and `builtin_reflect_proxy::install`. Also typed-array `buffer`/length tracking (`:3711`) and GC write barrier (`gc.rs:749`). Feasibility: n/a — do not re-spawn. |
| 3 | performance.mark / measure | **ABSENT** | `performance.mark` / `performance.measure`: 0 hits. `bindings.rs:5828-5843` installs `performance` with only `now` and `timeOrigin`. Feasibility: medium-high — pure host bookkeeping on the existing `time_origin` clock, no new deps. |
| 4 | customElements | **ABSENT** | `customElements`, `CustomElementRegistry`: 0 hits. Only incidental "custom element" comments in `bindings.rs` (layout display defaults, e.g. `:30315`, `:33671`). Feasibility: medium-low — needs upgrade reactions, lifecycle callbacks, parser/layout hooks across `bowser_dom`/`bowser_html`/`bowser_app`. |
| 5 | subtle.generateKey / wrapKey / unwrapKey | **ABSENT** (stubs) | `bindings_crypto.rs:159-163` lists all 12 methods; `:2774-2776` explicitly leaves these 3 as `NotSupportedError` stubs; `:782-783` usages accept wrap/unwrap but no implementation. Feasibility: medium — `bowser_net` already has `fill_random`, AES-GCM, HMAC, HKDF; a real `generateKey` (random raw bytes) plus AES-KW or simple wrap scheme is self-contained. |
| 6 | AbortSignal.any | **ABSENT** | `AbortSignal.any` / `n_abort_signal_any`: 0 hits. `bindings_abort.rs:300` installs only `AbortSignal.timeout`; `:348-351` installs globals. Feasibility: high — aggregate listener over existing `SIG_*` hidden slots; reuse the abort host. |
| 7 | ReadableStream | **ABSENT** | `ReadableStream` only as explicit gap comments/throws in `bindings_blob.rs:16`, `:1138`, `:1144` (`Blob.stream` throws); `getReader`/`stream_from_chunks`: 0 hits. Feasibility: medium-high in isolation (thenable/queue patterns exist); full fetch streaming requires reworking `n_fetch`'s eager body read. |
| 8 | structuredClone global | **PRESENT** | `bindings_url.rs:175` `def_native(..., "structuredClone", global_structured_clone)`; implementation `:884-1100`; 10+ tests `:1765-2113`; `bindings_messagechannel.rs` has its own conservative clone for ports. Known subset: no cycles/shared identity for hidden slots, no transfer list. |
| 9 | queueMicrotask | **PRESENT** | `vm.rs:15889-16090` engine fn + global install; page path `bindings.rs:5785` `n_queue_microtask` (`:17321`); ordering tests `bindings.rs:46803-46814`. Feasibility: n/a. |
| 10 | File / FileReader | **ABSENT** | `FileReader`, `new File`, `File.prototype`: 0 hits. Adjacent: `bindings_blob.rs:372` installs `Blob` with `size`/`type`/`slice`/`text`/`arrayBuffer`, and `fetch_body_bytes_of` seam at `:935`; `bindings_form_data.rs` can hold file entries. Feasibility: medium-high — `File` is a thin Blob subclass; `FileReader` rides the blob read/thenable machinery. |
| 11 | DOMParser | **PRESENT** | `bindings_dom_parse.rs:1010` installs global; `:231` ctor, `:314` `parseFromString`; wired `bindings.rs:6087`. Full JS DOM wrapper tree, namespace-aware. |
| 12 | XMLSerializer | **ABSENT** | `XMLSerializer` / `serializeToString`: 0 hits in both trees (also 0 across `crates/` and `exploration/`). Nearest engine primitive: `bowser_html/src/tree.rs:2364` `inner_html`. Feasibility: medium — needs XML escaping and namespace/attribute serialization over the DOM wrapper. |
| 13 | MutationObserver binding | **PRESENT** (surface) | `bindings_mutation_obs.rs:181` `install_mutation_observers`, wired `bindings.rs:5899`; ctor `:495`, `observe` `:748`, `disconnect` `:780`, `takeRecords` and `run_pending_mutation_callbacks` `:813`; flush checkpoints `bindings.rs:6845/6884/6914`. **Divergence:** `bowser_dom` notify hooks are still unwired (`mutation_observer.rs:6-11,222` says so; grep for `notify_*` outside that file = 0), so page mutations do not queue records today. Feasibility of completion: medium — wire `Document::append_child`/`insert_before`/`remove`/attribute/text setters to `ObserverRegistry`. |
| 14 | CSS Typed OM | **ABSENT** | `CSSUnitValue`, `CSSStyleValue`, `computedStyleMap`, `CSSNumericValue`, `registerProperty`: 0 hits. Existing CSS bridge is string-based `Element.style` (`bindings.rs:5349`) + `CSS.supports` (`bowser_css/src/supports.rs`, shim test). Feasibility: medium-low — large spec family; a `CSSUnitValue` + `computedStyleMap` slice is plausible but needs layout-resolved values. |
| 15 | MediaQueryList live change | **PRESENT** (API) / **UNWIRED** (trigger) | `bindings_media.rs:171` `install_media` (wired `bindings.rs:5879`), `:200` `matchMedia`, `:229` `set_media_viewport`, `:267` `dispatch_media_change` (fires `"change"` on transitions). But grep across `crates/` excluding the module finds **no caller** for `set_media_viewport` or `dispatch_media_change` — the embedder's resize path never calls them. Feasibility of completion: high — app-side resize hook. |
| 16 | Selection.extend | **ABSENT** | `Selection.extend`: 0 hits. Present: `bindings_range.rs:17,1064` installs `getRangeAt/addRange/removeRange/removeAllRanges/collapse` + anchor/focus getters and `getSelection` global (`bindings.rs:5952`). Feasibility: high — the single-range store makes `extend(node, offset)` a local setter. |
| 17 | IDB real storage | **ABSENT** (stub) | `bindings_idb.rs:1-9` documents a throw-not-implemented stub; `:316` `open`, `:338` `deleteDatabase` always fire `NotSupportedError`; `:824` `cmp` is genuinely implemented. No `IDBDatabase`/`IDBObjectStore`/`transaction(` anywhere. Feasibility: low — needs a persistent storage layer, transactions, structured clone integration and quota policy. |
| 18 | WebSocket JS binding | **ABSENT** | `WebSocket`: 0 page-global hits. `bowser_net/src/websocket.rs` implements the wire protocol (handshake/mask/`sha1` at `:198`); no JS ctor/def_native. Feasibility: medium — net client exists; needs an event-loop-driven frame pump and message/close events. |
| 19 | EventSource | **ABSENT** | `EventSource`: 0 hits in both trees. Feasibility: medium — can be built atop the existing fetch/XHR streaming request machinery, but needs persistent reconnect parsing. |
| 20 | geolocation | **ABSENT** | `geolocation`, `getCurrentPosition`: 0 hits. Feasibility: low — no platform geolocation provider; a deterministic stub would be misleading without a permission model. |

## Already-landed work — MUST NOT be re-spawned

Do **not** spawn new islands, briefs or audits for these; they are committed at
this HEAD (git log evidence in parentheses):

* `DataView` / typed arrays / `ArrayBuffer` / `SharedArrayBuffer` (engine core,
  `builtin_reflect_proxy.rs`, `builtin_typedarray.rs`).
* `structuredClone` global (`bindings_url.rs:175`; commit wave `b129f5d` lineage).
* `queueMicrotask` (`vm.rs:16090`, `bindings.rs:5785`).
* `DOMParser` (`bindings_dom_parse.rs:1010`, wired `bindings.rs:6087`; commit `b129f5d`).
* `MutationObserver` JS surface + flush checkpoints (`b129f5d`); only the
  DOM-side `notify_*` hooks remain.
* `matchMedia` / `MediaQueryList` with live `matches` and change-dispatch logic
  (`bindings_media.rs`, `b129f5d`); only the app-side resize trigger remains.
* `Range` + single-range `Selection` + `document.createRange` +
  `getSelection` (`f250a35`), and the core DOM range engine (`5230900`).
* `MessageChannel`/`MessagePort` with local structured clone (`f250a35`).
* `FormData` (`4e32d4e`), `Blob` + XHR + IntersectionObserver +
  TreeWalker/NodeIterator (`3c3dc4a`).
* `crypto.getRandomValues`, `randomUUID`, `crypto.subtle.digest`, and 9 of
  the 12 subtle key ops (`8ede8b0`, `ab060cc`).
* `CSS.supports()` (`96535b1`), HTML constraint validation (`ce4f4c9`),
  WPT diff mode (`fc69bf6`), history/op queue (`98028e3`).
* Canvas 2D incl. gradients (`305fbcd`), chunked fetch bodies (`d8c984e`),
  AggregateError (`987c9ed`), ResizeObserver (`06c44ec`), WeakRef/FR (`0a86aaf`).
* `fetch(input, init)` method/headers/body/AbortSignal is **in the working
  tree** (uncommitted at audit time; 30+ `fetch_init_*` tests in
  `bindings.rs:38080+`). Do not author another RequestInit island.
## Top 10 — WPT coverage × implementability

Ranking inputs: (a) WPT breadth for the surface (large directories such as
`dom/`, `streams/`, `html/semantics`, `fetch/`, `WebIDL/` score high; niche or
permission-gated surfaces score low), (b) reuse of existing engine
machinery, (c) how self-contained the change is (no cross-crate parser/layout
rework). None of these require new dependencies. Every entry assumes the
file-island + orchestrator-wiring workflow used by the recent waves, and a
task-id above `0xC000_0000` (messagechannel is the current highest base;
subtle key ids are a separate table, not timer ids).

1. **performance.mark / measure (and `PerformanceObserver` as stretch).**
   WPT coverage: high (`user-timing/` is a broad, mostly pure-JS suite).
   Implementability: high — `bindings.rs:5828-5843` already builds the
   `performance` object, `time_origin`/`n_performance_now` give the clock, and
   entries can be a dense hidden array on that object with
   `getEntriesByType`/`clearMarks`/`clearMeasures`. No DOM, layout or net
   dependency. Best scoreboard gain per line of code.

2. **ReadableStream (core + `Blob.stream`) ... then fetch streaming.**
   WPT coverage: very high (`streams/` is one of the largest WPT trees).
   Implementability: medium-high for a sync/queued core with
   `getReader().read()` thenables (copy the thenable + holder patterns from
   `bindings_blob.rs` / `bindings_idb.rs`); `Blob.arrayBuffer`/`text` already
   produce the bytes and `bindings_blob.rs:1144` is the explicit throw to
   replace. Full `Response.body` streaming is a second phase (today `n_fetch`
   eagerly assembles the body), so land the standalone core first.

3. **AbortSignal.any.**
   WPT coverage: medium-high (WPT `dom/abort/` has a dedicated
   `AbortSignal.any` file plus composite-abort tests). Implementability:
   high — `bindings_abort.rs` already owns signal hidden slots, listener
   arrays, `AbortHost`, `onabort`, and `abort(reason)`; a static `any(iterable)`
   is a handful of natives with one shared fan-out listener and no new host
   table. Also composes with the just-landed fetch-signal path.

4. **File / FileReader.**
   WPT coverage: high (`FileAPI/` + `FileReader` tests are numerous and mostly
   type/encoding checks). Implementability: medium-high — `Blob` is already a
   full surface in `bindings_blob.rs` (ctor validation, `slice`, `text`,
   `arrayBuffer` thenables, `fetch_body_bytes_of` seam at `:935`); `File` is a
   Blob with `name`/`lastModified`, and `FileReader` can reuse `schedule_read`
   rather than reimplementing byte reads. Needs its own callback id base
   (`0xD000_0000`) and a `FileReader` result/error slot pattern.

5. **subtle.generateKey / wrapKey / unwrapKey (finish the 12-method set).**
   WPT coverage: medium-high (WebCrypto has broad algorithm matrices, though
   many already-passing paths use importKey/exportKey). Implementability:
   medium — `bindings_crypto.rs` has the whole `PendingOp`/`OpOutcome`/
   `KeyMaterial` host and 9 working natives; `generateKey` for AES-GCM/HMAC is
   mostly `fill_random` + `importKey` semantics; `wrapKey`/`unwrapKey` need a
   chosen key-wrap format (AES-KW or raw-under-AES-GCM with a documented
   divergence) and should ship with honest algorithm support notes. Avoid
   re-testing the nine implemented methods.

6. **Selection.extend (and `Selection` multi-range follow-up).**
   WPT coverage: medium (`selection/` has extend-focused cases).
   Implementability: high — `bindings_range.rs:1064-1070` already installs
   the `Selection` prototype and the single-range host; `extend(node,offset)`
   is a boundary update on the stored `DomRange` with the existing
   `resolve_node`/`range_err` helpers. One new native + tests; no DOM-core
   change.

7. **XMLSerializer.**
   WPT coverage: medium (`DOMParser` + serializer round-trip tests; XML
   namespaces are a smaller subset). Implementability: medium — the DOM
   wrapper tree and namespace data are already page-visible via
   `bindings_dom_parse.rs`; a `serializeToString(node)` native needs escaping,
   attribute emission, void-element rules, and an XHTML/XML mode switch.
   Pair with the existing `DOMParser` island as a sibling module, not an edit
   to it.

8. **MutationObserver DOM-side notify hooks (complete the landed surface).**
   WPT coverage: very high (`mutation-observer/` tests exercise real page
   mutations). Implementability: medium — this is *wiring*, not a new API:
   `ObserverRegistry::notify_*` exists at
   `bowser_dom/src/mutation_observer.rs:415/452/488`, and the JS flush is
   already at `bindings.rs:6845/6884/6914`; splice the three hooks into
   `Document` mutation paths and verify record ordering/oldValue. Highest
   scoreboard delta of any item here — but do NOT re-spawn the JS binding.

9. **MediaQueryList live change (app-side trigger).**
   WPT coverage: medium-high (`cssom-view`/matchMedia tests; many are
   resize-driven). Implementability: high — `bindings_media.rs:267`
   `dispatch_media_change` and `:229` `set_media_viewport` are fully written
   and **`#[allow(dead_code)]`** because nobody calls them. Wire one into the
   app's existing viewport/resize path (`bowser_app/src/window.rs`) and add a
   conformance test. Zero new JS surface, minimal risk.

10. **WebSocket JS binding.**
    WPT coverage: high (`websockets/` is large, though many tests need a
    live server). Implementability: medium — `bowser_net/src/websocket.rs`
    already does the handshake/mask/SHA-1; a JS `WebSocket` ctor needs a
    per-context connection host, frames pumped on the event loop, and
    `message`/`open`/`close`/`error` events in the existing plain-object event
    shape. New callback id base above `0xC000_0000` and care with GC rooting
    (no `Gc` handles in Rust-side tables).

### Deliberately NOT in the top 10

* **WebAssembly** — no execution engine exists; matches test262/WPT only via
  enormous effort, not a wave-sized island.
* **customElements** — spans parser, DOM upgrades, styles and layout; needs a
  design doc before code, not an island.
* **IDB real storage** — requires a new persistence layer, quota and
  transaction semantics; the current `NotSupportedError` stub is the honest
  v1 and should stay until storage is designed.
* **CSS Typed OM** — large spec family; string-based CSSOM covers most current
  tests and a partial `CSSUnitValue` alone would move few scores.
* **geolocation** — permission-gated, no platform provider; a fake would be
  worse than an honest absence.
* **EventSource** — real but smaller WPT footprint than WebSocket and needs
  similar streaming plumbing; do it after #10 reuses that pump.

## Verification notes

* Every verdict above was produced by fixed-string grep over
  `crates/bowser_js/src` and `crates/bowser_app/src` at the checkout state
  described at the top; `PRESENT` lines were additionally checked for an
  install call reachable from `install_web_apis_inner` / `vm::install`.
* `git status --porcelain` at audit time listed only the three uncommitted
  fetch-init files plus untracked `.playwright-mcp/`; this doc is the only
  new file authored by this audit.
* No source files were edited, no tests were run, no commits were made.
