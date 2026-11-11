# Web conformance gap audit — JS/DOM/web-API surface vs what WPT exercises

*Code-level audit of the page-script surface `bowser_js` exposes today, versus
the surfaces web-platform-tests actually reach for. Docs-only; no source
changes. Written against **committed** tree state `fcdff06` (`tools: harden
wpt-triage parsing and metadata scan`, verified `git rev-parse HEAD` == main
== develop; this worktree is byte-identical to `crates/` in the main
checkout).*

> **In-flight caveat (observed at authoring time):** while this audit was
> being written, uncommitted island work appeared in the main checkout's
> working tree — new files `crates/bowser_js/src/bindings_{media,abort,
> crypto,event,idb,idle,mutation_obs}.rs` and
> `crates/bowser_app/src/tab_history.rs`, plus wiring edits in `bindings.rs`,
> `bindings_storage.rs`, `vm.rs`, `window.rs`, `tab.rs` (~740 insertions;
> `git status`/`git diff --stat`, nothing committed). "Absent"/"partial" rows
> below describe `fcdff06`, not that in-flight state; re-run the grep list
> in Appendix B after the wave lands to refresh them.

Method: inventory the installed bindings by reading the install region of
`crates/bowser_js/src/bindings.rs` (57,329 lines) and every `bindings_*.rs`
satellite, then grep for each expected global name (`def_native`/`def_getter`/
`def(heap, global, …)` plus doc-comment declarations), then cross-check the
WPT harness (`crates/bowser_wpt/src/{runner,manifest,results,report_diff}.rs`,
`crates/bowser_app/src/{wpt_driver,bin/bowser-wpt}.rs`, `tools/wpt-triage.py`)
to see which families run at all. Every claim cites `file:line` in this tree.
"Status" columns mean: **absent** = zero occurrences of the global/method in
`bowser_js`'s installed surface; **partial** = exists with documented or
observed divergences that WPT tests will hit; **complete** = matches the
relevant spec surface for the purposes of the suite (a strong claim, used
sparingly).

## 1. What a page gets today (installed-surface digest)

The production install is `install_web_apis_inner`
(`crates/bowser_js/src/bindings.rs:4951`), reached via
`Vm::install_page_web_apis` (`bindings.rs:3244`), which
`bowser_app` calls per page (`crates/bowser_app/src/script.rs:650`). It
installs, in order:

* **Timers + event loop guts** (`with_timers: true` for production pages,
  `bindings.rs:5036-5047`, `3305`): `setTimeout`, `clearTimeout`,
  `queueMicrotask` (`bindings.rs:5731-5733`); `setInterval`/`clearInterval`
  (`bindings_timers.rs:198-199`); `requestAnimationFrame`/
  `cancelAnimationFrame` (`bindings_timers.rs:203-209`, pumped externally via
  `pump_animation_frame_in_vm`, `lib.rs:112`, `bindings_timers.rs:311`).
* **Window identity + location/navigator**: `window`/`self`/`parent`/`top`
  (`bindings.rs:5620-5627`), `location.href` + `location.search` as
  *data properties* (`bindings.rs:5700-5711` — there is no `location.href`
  setter native; navigation goes through `location.assign`, which
  `bindings_storage.rs:189` installs). `HTMLAnchorElement`'s real
  href/search accessors live in `bowser_dom/src/anchor.rs:43-117` and are
  exercised end-to-end in `bindings.rs:48724-48760`. Navigator carries
  **exactly `userAgent`** (`bindings.rs:5718-5724`); `dataset`, and
  `navigator.language` etc. are absent (zero grep hits).
* **Fetch + task plumbing**: `fetch` (URL-string-only, promise-returning;
  `bindings.rs:5740`, impl `17402`), the hidden `FIRE_TASK_KEY` native
  (`bindings.rs:5739`) that the embedder's pump (`pump_page_event_loop`,
  `lib.rs:103`) uses to settle fetch promises, and `getComputedStyle`
  (`bindings.rs:5741`).
* **testdriver.js automation bridge** `__bowser_testdriver.{click,
  send_keys,bless,action_sequence}` (`bindings.rs:5742-5785`) — the surface
  the WPT fixture shim (`crates/bowser_app/src/testdriver.rs`) targets.
* **`performance.{now,timeOrigin}`** only (`bindings.rs:5787-5794`) — no
  High-Resolution-Time mark/measure/entries surface.
* **CSSOM View scroll + viewport**: `scrollTo`/`scroll`/`scrollBy`,
  `scrollX`/`scrollY`/`pageXOffset`/`pageYOffset` read-only accessors
  (`bindings.rs:5802-5808`), `innerWidth`/`innerHeight` (`bindings.rs:5811-5827`).
* **window EventTarget**: `addEventListener`/`removeEventListener`/
  `dispatchEvent` (`bindings.rs:5831-5833`), the host-event dispatch
  trampolines wheel/touch/pointer/snap/inline/core (`bindings.rs:5842-5876`),
  `onscrollsnapchange`/`onscrollsnapchanging`, `onload` (`bindings.rs:5877-5892`), plus
  `DOMContentLoaded` fired through a hidden key (`bindings.rs:3568`).
* **Event constructor classes** (`install_event_classes`,
  `bindings.rs:10899-11388`): `Event`, `WheelEvent`, `TouchEvent`, `Touch`,
  `TouchList`, `MouseEvent` (full modifier/coordinate accessor set
  `bindings.rs:11083-11204`), `PointerEvent` (`11229-11301`), `SnapEvent`,
  `ToggleEvent`. Missing from spec's ctor list: `CustomEvent`, `KeyboardEvent`,
  `FocusEvent`, `InputEvent`, `UIEvent`, `HashChangeEvent`, `MessageEvent`,
  `ErrorEvent` (all zero grep hits).
* **`DOMRect`** ctor (`bindings.rs:9118`, install `5898`), **`NodeList`**
  (illegal ctor + `forEach`/`item`/`keys`/`entries`/`values`/`@@iterator`,
  `bindings.rs:11416-11510`), **`Element`** ctor that throws "Illegal
  constructor" but carries `animate` on the prototype (w81,
  `bindings.rs:11513-11556`).
* **Font loading**: `FontFace` ctor + real `document.fonts` FontFaceSet
  (`install_fonts`, `bindings.rs:18782`, call at `5902`).
* **Storage module** (`install_storage` call at `bindings.rs:5909`, module
  `bindings_storage.rs`): `localStorage`/`sessionStorage` full basic surface;
  **stub `history`** (`back`/`forward`/`go`/`pushState`/`replaceState`/
  `length`/`state`, `bindings_storage.rs:203-209`, 50-entry cap
  `bindings_storage.rs:96-97`, JSON-serialized state `bindings_storage.rs:49-52`);
  `location.assign` + `location.reload` (reload is a documented no-op,
  `bindings_storage.rs:53`); and a **fetch wrapper** that enriches every
  `Response` with synchronous `json()`/`arrayBuffer()` and a `Headers` object
  with `get`/`has` (`bindings_storage.rs:226`, `1112`, `1188-1208`, `1233-1234`).
* **URL family** (`bindings_url.rs`, call at `bindings.rs:5912`): `URL`,
  `URLSearchParams`, `atob`, `btoa`, `structuredClone` (`bindings_url.rs:175`,
  plain-data clone `bindings_url.rs:47`).
* **Encoding** (`bindings_encoding.rs`, call at `bindings.rs:5915`):
  `TextEncoder`, `TextDecoder` with real streaming decoder state
  (`bindings_encoding.rs:63-71` pending/BOM/do-not-flush keys).
* **DOMParser** (`bindings_dom_parse.rs`, call at `bindings.rs:5919`):
  HTML-only; returns read-only **descriptor objects**, not `Document`/
  `Element` instances (`bindings_dom_parse.rs:12-26`); all XML types throw
  (`bindings_dom_parse.rs:27`).
* **Canvas 2D** (`bindings_canvas.rs`): 19 members —
  `fillRect`, `strokeRect`, `clearRect`, `beginPath`, `moveTo`, `lineTo`,
  `closePath`, `fill`, `save`, `restore`, `translate`, `rotate`, `scale`,
  `setTransform`, `fillStyle`, `strokeStyle`, `lineWidth` (`bindings_canvas.rs:430-452`).
* **DOM tree access**: `document.{createElement,createElementNS,
  createTextNode,createComment,getElementById,querySelector,querySelectorAll,
  elementFromPoint,elementsFromPoint,documentElement,head,body,title}`
  (`bindings.rs:5577-5588`, `9357-9396`); element surface `appendChild`/
  `insertBefore`/`removeChild`/`setAttribute`/`getAttribute`/
  `removeAttribute`/`hasAttribute`/`matches`/`closest`/`contains`/`focus`/
  `attachShadow`/`shadowRoot`/`classList`/`style`/`innerHTML`/`className`/
  `id` etc. (`bindings.rs:5142-5583`, wrapper prop list `4480-4527`;
  `dataset` is absent — zero grep hits). Geometry
  `getBoundingClientRect`, `getClientRects`, `offset*`, `client*`, `scroll*`
  (list `bindings.rs:4508-4527`); shadow DOM attach
  (`bindings.rs:5232-5236`) plus declarative shadow roots in the parser
  (`bowser_html` tests `tests/tree_shadow_extra.rs`).
* **`document.write`** works through the parse shim (`bindings.rs:24085`).
* **WAAPI/Transitions skeletons**: `Element.animate` (w81, module docs
  `lib.rs:62-66` — value application is flagged as not fully implemented),
  and the clock-at-read **discrete-properties-only** CSS transitions engine
  (`transition.rs` w80, module docs `lib.rs:82-85`).
* **console**: `console.log/warn/error/…` (`vm.rs:15741-15752`) — load-bearing
  for the harness, whose injected reporter prints through `console.log`
  (`crates/bowser_app/src/wpt_driver.rs:38-40`).

Two installs exist: the **parse shim** (documents created during HTML parse,
`install_parse_document_shim` `bindings.rs:23490`) and the **production**
install above, which upgrades the shim's wrappers in place. A few surfaces
exist only on the shim side — most notably **`CSS.supports`**
(`bindings.rs:24018-24022`) and the element `animate`/`cloneNode` parse
natives (`bindings.rs:25543`, `25676`) — and the parse shim runs *before*
`install_web_apis_inner`, so WPT test scripts executing mid-parse see
`CSS.supports` while a post-load `Object.keys(window)` on the production
global would not show a `CSS` namespace at all (the only `CSS` install in
`bindings.rs` is the shim's, `bindings.rs:24022`; grep finds no production
counterpart).

## 2. The gap table

Status legend: **absent** (no occurrences of the name in the installed
surface), **partial** (exists, but with gaps WPT will hit), **complete**
(spec-shaped for suite purposes). All line numbers in this tree.

| Surface | Status | Evidence (file:line) | WPT impact guess | Notes |
|---|---|---|---|---|
| JS core (ES2023-ish) | complete (per runner config) | `crates/bowser_js/tests/test262.rs:222` — `UNSUPPORTED_FEATURES = ["tail-call-optimization"]` | whole suite | The runner *skips* only TCO; this citation is the skip-list, not a pass-rate claim (a score requires a `TEST262_RUN=1` run, which this audit did not perform). WPT excludes ECMAScript (test262's job), so JS-core gaps are not directly scored by WPT. |
| `Uint8Array`/typed arrays, `ArrayBuffer`, `DataView` | complete | `builtin_reflect_proxy.rs:3609` (ctor table), `:6583` (`ArrayBuffer` ctor), `:6201` (`DataView`) | fetch/WebCrypto/encoding tests | `$262.detachArrayBuffer` helper at `lib.rs:35` proves buffer detachment works (test262 path). |
| `Promise`/microtasks | complete | `bindings.rs:5733` (`queueMicrotask`), `settle_promise` (`bindings.rs:6227`), `pump_page_event_loop` exported `lib.rs:103` | whole suite | fetch settles via a real promise handle (`bindings.rs:17420-17466`). |
| `setTimeout`/`setInterval`/rAF/microtask ordering | partial | `bindings_timers.rs:198-215` | timers, everything async | Solid; but `--check` exits at deadline and rAF pump is embedder-driven (`lib.rs:112`), so ordering vs promise jobs depends on `pump_page_event_loop` tuning (see `RunnerConfig.timeout` interplay, `runner.rs:104`). |
| `Event`/`WheelEvent`/`MouseEvent`/`PointerEvent`/`TouchEvent`/`Touch`/`TouchList`/`SnapEvent`/`ToggleEvent` ctors | complete | `bindings.rs:10906-11386` (install), ctor semantics `9688-9709` | events, input, testdriver, CSS scroll-snap | Constructor init-dict read supports `bubbles`/`cancelable` (+`key`, snap, toggle payloads). |
| `CustomEvent` (+`detail`) | absent | zero grep hits in `bindings.rs` | dom/events, html — `new CustomEvent('x').detail` | Plain-object `{type,...}` dispatch *is* accepted by `dispatchEvent` (`bindings.rs:12149`; `event_of` accepts init dicts), so a quick island can integrate with the existing wrapper machinery. |
| `KeyboardEvent` ctor | absent | zero hits; `keydown` handled via plain-object `key` member (`bindings.rs:12166-12180`) | uievents, editing tests | `dispatchEvent({type:"keydown", key:"a"})` works today via `event.with_key`; only the constructor is missing. |
| `FocusEvent`/`InputEvent`/`UIEvent`/`HashChangeEvent`/`MessageEvent`/`ErrorEvent`/`ProgressEvent`/`SubmitEvent`/`DragEvent` | absent | zero grep hits (`bindings.rs`) | focus, editing, postMessage, form-submission, drag | None exist. `focus` is an element method but no focus events dispatch. |
| History (pushState/replaceState/back/forward/go/length/state) | partial | `bindings_storage.rs:203-209`, `:49-52` (JSON state), cap `:96-97` | html/browsers-history, navigation | **Stub**: in-memory Vec capped at 50, state JSON-round-trips (no structured clone), `back/forward/go` mutate `location.href` synchronously but **no document reload/popstate**, `location.reload()` no-op (`bindings_storage.rs:53`). Cross-origin throws `TypeError` not `SecurityError` (`:54-55`). |
| `popstate` event dispatch | absent | zero grep hits for `popstate` in `bindings_storage.rs`/`bindings.rs`; dom-side carrier exists `bowser_dom/src/event.rs:79-86`, `136-139` (`with_state_json`) with docs pointing at unimplemented `bowser_app::tab_history::drain_pending_popstate` | html/browsers-history/the-session-history-of-each-context | Dom `Event` struct is already a PopStateEvent payload carrier (landed `f0a2a6a`); JS dispatch path + app-level session-history wiring are the missing pieces. `bowser_app::tab::SessionHistory` is a real 2-field stack (`crates/bowser_app/src/tab.rs:33-36`). |
| `hashchange` | absent | zero grep hits | html/browsers-history | `location.hash` writes aren't reflected either (no `hash` accessor on the JS `location`). |
| matchMedia / `MediaQueryList` | absent | zero grep hits for `matchMedia`/`MediaQueryList` in all `bowser_js` sources | css/media queries JS tests | Engine side already landed: `parse_media_query_string` (`bowser_css/src/parse.rs:329`), `MediaQuery::matches`/`matches_with`, `MediaEnv {reduced_motion, portrait}` (`parse.rs:202-246`) with reduced-motion + orientation parsing (commit `a7c1c3b`). Only the JS binding is missing. |
| CSS.supports | partial | parse shim only: `bindings.rs:24018-24022` | cssom | Production global lacks any `CSS` namespace; shim's flat `prop: value` matcher honors only `PARSE_COMPUTED_PROPS` and has no `and`/`or`/`not` condition parsing (`n_parse_css_supports`, `bindings.rs:36424-36464`). |
| Storage (`localStorage`/`sessionStorage`) | partial | `bindings_storage.rs:232-258` + `:448-460` | webstorage | Basic surface complete; in-memory only, no `StorageEvent`, no named-item iteration order guarantees beyond `key()` (`bindings_storage.rs:106`). |
| AbortController / AbortSignal | absent | zero grep hits in `bowser_js` | fetch abort, streams | No abort plumbing in fetch natives either (`n_fetch` `bindings.rs:17402` → GET-only `net_fetch::Request`, no init dict). |
| `crypto.getRandomValues` / `randomUUID` | absent | zero grep hits for `"crypto"`/`getRandomValues` in `bowser_js`/`bowser_app` | WebCrypto `getRandomValues` is one of the few WPT-crypto tests runnable without a TLS stack | Entropy exists but is **not yet reachable**: `bowser_net::crypto::rand::fill_random` is `pub` (`rand.rs:21`) but `mod rand` is private in `crypto/mod.rs:170` and re-exported only `pub(crate)… use rand::fill_random` (`crypto/mod.rs:173`) — the island needs a `pub use` bump in `bowser_net` (or its own `pub mod`) first. `bowser_js` already depends on `bowser_net` (`crates/bowser_js/Cargo.toml`). |
| indexedDB | absent | zero grep hits | indexeddb (~2k tests) | Big surface; even a NotSupportedError stub unblocks detection-conditional tests. |
| MutationObserver | absent (module landed, unbound) | `bowser_dom/src/mutation_observer.rs:1-22` module docs: "no JS native exists yet… adds `notify_*` into `Document::append_child`/`set_attribute`/…" ; `lib.rs:50` declares the module | dom/mutation-observer (mutating-tree tests), custom-elements reactions | Registry + record model + `take_records` all exist and tested (`mutation_observer.rs:218-222`); missing = DOM-path `notify_*` splices + a JS ctor island. |
| Custom elements / `customElements` registry | absent | zero grep hits for `customElements` | custom-elements (~3k), shadow-dom | `attachShadow` + `shadowRoot` exist (`bindings.rs:5232-5236`), declarative shadow DOM parses (`bowser_html/src/lib.rs:43` region); the upgrade-path machinery is the gap. |
| Form constraint validation (`checkValidity`/`reportValidity`/`ValidityState`/`requestSubmit`) | absent | `bowser_app/src/window.rs:305-310` doc comment: "no form validation subsystem (no required, no checkValidity), so validation passes vacuously" (comment starts `window.rs:299`); `crates/bowser_html/src/forms.rs` is a **1-line placeholder stub**: "Pack html forms constraint validation island heads here when salvaging wave-89 agents. Placeholder kept only while the island is unauthored; `pub mod forms;` must not be committed while this stub exists." | html/semantics/forms/constraint-validation | Stub file must be replaced before any binding can exist; module is NOT in `bowser_html/src/lib.rs` (no `mod forms` line — verified grep). |
| `HTMLFormElement` submit/`requestSubmit`/`FormData`/`form.checkValidity` | absent | `dispatch_submit` exists host-side (`window.rs:315-319`) but JS sees no `form` element interface beyond the generic element surface; `submit` grep hits only parse-shim paths | forms, xhr formdata, beacons | `onsubmit` handlers can run via `dispatchEvent`, but there is no validity gate and `requestSubmit`/`FormData` grep to zero. |
| fetch streaming (`Response.body`, `ReadableStream`) | absent | `n_fetch` returns one-shot promise (`bindings.rs:17402`); `Response` surface = `status`/`ok`/`url`/`text` (`build_response_object` `bindings.rs:12275-12301`); body snapshot + sync `json()`/`arrayBuffer()` added by `bindings_storage.rs:1112`, `1188` | streams, fetch streaming, XHR progress | `bowser_net::chunked` decoder now exists and is wired (`bowser_net/src/lib.rs:5`, module `chunked.rs:73-426`) but **fetch.rs still uses http1's own `decode_chunked`** for response bodies (grep `chunked::` in `fetch.rs` = 0 hits; only doc mentions at `fetch.rs:49`, `176`, `1989`, `2105`). |
| `Response.blob()`/`Headers` iteration/`Response.formData()` | absent | `Headers` has `get`/`has` only (`bindings_storage.rs:1233-1234`); no `entries`/`forEach`/`Symbol.iterator`; no `blob`/`formData` | fetch api shape tests | Also `arrayBuffer()` returns a **plain Array of numbers**, not a Uint8Array (`bindings_storage.rs:1188-1208`) — though typed arrays exist elsewhere, this path predates them. |
| `Request`/`fetch` init (method/headers/body) | absent | `n_fetch` URL-string only (`bindings.rs:17404` — "v1: URL string only. A `Request` object init is future work") | fetch method/headers/body tests | Net layer supports arbitrary methods (`net_fetch::Request` struct `fetch.rs:186`), binding is the gap. |
| XMLHttpRequest | absent | zero grep hits | xhr (~1.5k tests) | No sync/async XHR at all; WPT's legacy-fetch path. |
| WebSockets | partial (net) / absent (JS) | `bowser_net/src/websocket.rs:1-120` header docs: full client handshake + frame codec w/ fragmentation + close codes; **zero references from `bowser_js` or `bowser_app`** (grep `WebSocket` in both = 0) | websockets | Protocol library done; JS binding + event loop integration missing. |
| Canvas 2D | partial | 17 members in `bindings_canvas.rs:430-452`: 14 methods (`fillRect`,`strokeRect`,`clearRect`,`beginPath`,`moveTo`,`lineTo`,`closePath`,`fill`,`save`,`restore`,`translate`,`rotate`,`scale`,`setTransform`) + 3 accessors (`fillStyle`,`strokeStyle`,`lineWidth`); missing: `arc`, `ellipse`, `bezierCurveTo`, `quadraticCurveTo`, `stroke` (only `strokeRect` exists; a stroked open path is impossible), `fillText`/`strokeText`/`measureText`, `drawImage`, `getImageData`/`putImageData`, `createLinearGradient`/`createRadialGradient`, `rect`, `clip` | html/canvas (~5k tests) | `CanvasCommand` enum supports only `FillRect`/`StrokeRect`/`ClearRect`/`FillPolygon` (`bowser_paint/src/canvas.rs:62-98`) — new canvas ops need paint-side variants too. |
| Canvas gradients | partial (paint spec landed, unbound) | `bowser_paint/src/canvas_gradient.rs:19-21` — module lands `CanvasGradient::{linear,radial,add_color_stop,sample}` with a `# WIRING (next wave -- nothing here is called yet)` note; no `CanvasCommand` variant references it; `bindings_canvas.rs` has zero gradient natives | html/canvas gradient tests | Island head is ready; wiring = new `FillStyle::Gradient` variant or per-pixel sample-at-record-time (the module's `# WIRING` sketch describes the latter). |
| requestIdleCallback | absent | zero grep hits; `crates/bowser_js/src/bindings_idle.rs` does not exist (ls verified) | requestidlecallback (small family) | Reportedly authored in a previous wave but **not present in this tree** — any plan citing it as near-done must re-verify. |
| `performance.mark`/`measure`/`getEntries*`/`PerformanceObserver` | absent | only `now`/`timeOrigin` (`bindings.rs:5787-5794`) | performance-timeline, user-timing | Most WPT performance-timeline tests feature-detect and skip, so this gates little; notable mainly because `performance` itself exists and could grow the methods cheaply. |
| `NavigatorID` extras (`language`, `languages`, `platform`, `hardwareConcurrency`, `deviceMemory`), `navigator.cookieEnabled`, `onLine` | absent | navigator = `{userAgent}` only (`bindings.rs:5718-5724`) | html webappapis system state, ua-client-hints | Several WPT harness preambles read `navigator.language` before feature-detecting. |
| BroadcastChannel / `postMessage` / `MessageChannel` | absent | zero grep hits | webmessaging | No `window.postMessage` at all. |
| IntersectionObserver / ResizeObserver | absent | zero grep hits | intersection-observer, resize-observer | Layout tree is shared via `share_layout_tree` (`lib.rs:95`, docs) so geometry is available to a future binding. |
| Web Animations `animate()` (real values) | partial | `animation.rs:62-66` (lib.rs docs): "Value application is NOT implemented here yet"; `getComputedStyle` hooks wired | web-animations-api small subset, CSS transitions/ic anims | Discrete-property transitions work (w80 `transition.rs`); continuous value application is the gap. |
| SVG (inline) | partial | `bowser_paint/src/svg.rs` exists (303 lines); `Namespace` (+ SVG uri) support in parser (`bowser_html/src/tree.rs:165-175`) | svg (huge family) | Small raster/helper module — clearly not full SVG; DOM/CSS for SVG attributes not audited here. |
| `document.cookie` | absent | zero grep hits for `"cookie"` native; `share_cookie_jar` exists for fetch (`lib.rs:104`) | cookies/httponly cookie tests require a jar — jar exists | JS surface absent; fetch sends cookies via shared jar, so http-side tests could run once the JS accessor lands. |

## 3. WPT harness reach today

* The engine runs real WPT: `bowser-wpt` (`crates/bowser_app/src/bin/bowser-wpt.rs:1-30`)
  drives the headless binary through `BowserDriver`
  (`crates/bowser_app/src/wpt_driver.rs:239+`), backed by the pluggable
  `bowser_wpt` crate (manifest v9, runner, reftest pixel comparison, report
  diff). Test kinds: testharness/reftest/print-reftest/crashtest/manual
  (`crates/bowser_wpt/src/manifest.rs:48-91`).
* Expected-failure catalog is CSS-heavy today: `crates/bowser_wpt/metadata/`
  contains only `CSS2.ini`, `css-position.ini`, `css-tables.ini` (reftests
  for positioning/floats/tables/linebox/normal-flow); the real `dom/nodes`
  expectations live only in **fixture** metadata under
  `tools/fixtures/wpt-triage/metadata/dom.ini` (entries like
  `dom/nodes/catalogued.html`) used to test the triage tool itself
  (`tools/wpt-triage.py:1-46`).
* `tools/wpt-triage.py` classifies runs as NEWF / FIXED / CHANGED vs. catalog
  (`wpt-triage.py:25-31`); a NEWF file whose message begins
  `"runner watchdog expired"` (`WATCHDOG_PREFIX`, `wpt-triage.py:60`) is
  flagged `env=watchdog` (`wpt-triage.py:360`) — the runner retires wedged
  drivers and aborts runs (`runner.rs:22-31` docs).
* So the *saturation* today is: CSS reftest families (well-catalogued and
  green/expected-fail) + whatever testharness families the engine can even
  load. The binding gaps above gate entire testharness directories before a
  single subtest can run.

## 4. Next 8 islands (ranked by WPT families unlocked ÷ implementation cost)

Ranked by (number of WPT families/directories that flip from "cannot run at
all" to "partially runnable" ÷ rough size of the island). Each sketch names
crate, new file, and the `pub fn` seam.

1. **`js: matchMedia + MediaQueryList`** — bowser_js,
   `crates/bowser_js/src/bindings_media.rs` (new file, `mod` line in `lib.rs`,
   install call in `install_web_apis_inner` next to `install_storage`).
   `pub fn install_media(heap, global, viewport: Rc<RefCell<(f32,f32)>>) ->
   Result<(), ApiError>` installs `window.matchMedia(q) -> MediaQueryList` with
   live `matches` (re-evaluated via
   `bowser_css::parse_media_query_string` + `matches_with`, feeding a
   `MediaEnv::for_viewport`), plus `addListener`/`removeListener`/
   `addEventListener` and `onchange` over a hidden listener-holder (the exact
   holder pattern `bindings_storage.rs` uses for `Headers` handles, and the
   GC-safe pattern documented in `bindings.rs:5005-5031`). Everything the query
   parser needs is already pub (`bowser_css/src/parse.rs:329`, `202-246`), so
   cost is one new file + three wiring lines. Unlocks css/media-queries JS
   tests and matchMedia-driven layout tests that currently die on line one.

2. **`js: CustomEvent + KeyboardEvent + FocusEvent + InputEvent constructors`** —
   bowser_js, `crates/bowser_js/src/bindings_event_ctors.rs` (new file).
   Export `pub fn install_event_ctors(heap, global, gc_roots, ctx_id)` that
   clones the `install_event_classes` pattern (`bindings.rs:10899-11386`):
   each ctor links its prototype to the existing `event_proto`
   (`gc_roots.event_proto`, stashed `bindings.rs:11378`), reads its init dict
   (`read_event_init` already exists for bubbles/cancelable; add `detail` and
   `key`/`code` reads), and mints wrappers via `wrap_event_with_proto`
   (`bindings.rs:9487`). `CustomEvent.prototype.detail` is the single
   highest-hit-in-WPT-preambles missing event API, and `event_of`
   (`bindings.rs:12149-12180`) already accepts plain-object `{type,key}`
   dispatch, so keyboard/focus dispatch needs no engine change. Cheap: one
   file, four ctors sharing one dict-reader helper. Unlocks preambles across
   dom/events, uievents, editing, focus.

3. **`js: crypto.getRandomValues + randomUUID`** — bowser_js,
   `crates/bowser_js/src/bindings_crypto.rs` (new file).
   `pub fn install_crypto(heap, global, ctx) -> Result<(), ApiError>` defines
   `crypto.getRandomValues(ta)` (validate `Uint8Array` via the typed-array
   brand the test262 helpers use; fill through
   `bowser_net::crypto::rand::fill_random` (`bowser_net/src/crypto/rand.rs:21`,
   entropy; set version/variant bits per RFC 4122 §4.4). Prerequisite
   one-liner in `bowser_net`: the fn is `pub` (`rand.rs:21`) but `mod rand`
   is private (`crypto/mod.rs:170`) and re-exported only `pub(crate)`
   (`crypto/mod.rs:173`), so making that `pub use` (or the module
   `pub mod rand`) is part of the island. `bowser_js` already depends on
   `bowser_net` (`crates/bowser_js/Cargo.toml`), so no new deps. Small
   file, but it unblocks WebCrypto's *random-values* tests and every
   test that seeds IDs via `crypto.randomUUID()` before feature-detecting
   something else.

4. **`js+app: MutationObserver bindings + DOM notify splices`** — two small
   islands: (a) `crates/bowser_js/src/bindings_mutation_obs.rs` (new file):
   `pub fn install_mutation_observer(heap, global, ctx)` wrapping the existing
   `bowser_dom::mutation_observer::{ObserverRegistry, ObserveOptions,
   MutationRecord}` (`mutation_observer.rs:36-152` types; registry `:229-301`)
   — `new MutationObserver(cb)` stores the callback in a hidden holder keyed
   by `ObserverId`, `observe(target, opts)` validates via
   `ObserveOptions::validate` (`:131`), `takeRecords`/`disconnect` map to
   registry calls, and a `pub fn run_pending_mutation_callbacks(heap, ctx)`
   drains queued `MutationRecord`s into JS record objects at the event-loop
   pump checkpoint; (b) `crates/bowser_dom` one-liner splices:
   `ObserverRegistry::notify_child_list` into `Document::append_child`/
   `insert_before`/`remove`, and `notify_attributes` into
   `set_attribute`/`remove_attribute` — exactly the wiring the module's own
   docs prescribe (`mutation_observer.rs:5-13`). Unlocks dom/mutation-observer
   + makes custom-elements reaction tests possible later.

5. **`app+js: session-history popstate plumbing`** — bowser_app (new file
   `crates/bowser_app/src/tab_history.rs`) plus a small `bowser_js`
   counterpart: `pub fn take_pending_history_ops(ctx: ContextId) ->
   Vec<PendingHistoryOp>` in `bindings_storage.rs`, draining the stub's
   thread-local ops for the embedder (the stub's state is private,
   `bindings_storage.rs:120-140`). Mirror `bowser_js`'s stub-history writes
   into the app's real
   `SessionHistory` (`crates/bowser_app/src/tab.rs:33-41`), and dispatch
   `PopStateEvent`s through the existing
   host-event dispatch path (`Vm::dispatch_host_event` trampolines
   `bindings.rs:5866-5876`), populating `Event.state_json` via
   `dom::Event::with_state_json` (`bowser_dom/src/event.rs:136-139`, landed
   `f0a2a6a` for exactly this). The pub-extraction follows the
   `PendingSmoothScroll`/`take_*` deployment pattern (`lib.rs:106-107`).
   Unlocks html/browsers-history + navigation families,
   and upgrades the JS `history` stub from cosmetic to real.

6. **`js: AbortController/AbortSignal`** — bowser_js,
   `crates/bowser_js/src/bindings_abort.rs` (new file).
   `pub fn install_abort(heap, global, ctx) -> Result<(), ApiError>` defines
   both ctors with `onabort` accessor + `addEventListener` (reassembling the
   `onscrollsnapchange` accessor pattern, `bindings.rs:5877-5892`), plus a
   `pub fn take_abort_signal(&WebApis) -> Option<AbortHandle>` a later fetch
   wiring can consume. Standalone it's a small island (error-posting machinery
   + listener holders), and it unlocks `abort/aborting` tests plus the
   fetch-abort subtests of streams/fetch once wired. Without fetch wiring it
   still de-blocks feature-detect blocks in several fetch tests.

7. **`html+js: form constraint validation`** — big but highest-individual-test-count.
   First replace the placeholder `crates/bowser_html/src/forms.rs` (today a
   1-line stub: "must not be committed while this stub exists") with
   `pub fn validate(el: &bowser_dom::Element{...}, form_state) -> ValidityState`
   pure logic (required/min/max/step/pattern/type=email/url/number over the
   DOM attrs), then bind `HTMLInputElement.checkValidity`/`reportValidity`/
   `validity.valid` through `bowser_js`. Unlocks html/semantics/forms/
   constraint-validation (hundreds of subtests) — and it is prerequisite
   machinery for form submission tests, custom-element formAssociated tests,
   and dialogs.

8. **`js: WebSocket ctor + event loop integration`** — bowser_js,
   `crates/bowser_js/src/bindings_websocket.rs` (new file).
   `pub fn install_websocket(heap, global, ctx, net_handle)` defines
   `new WebSocket(url)` → open a `bowser_net::websocket` client session
   (`websocket.rs:1-120`: handshake/frame codec, `MAX_MESSAGE_PAYLOAD`
   `:99`, close codes `:103-107` all exist), and drive open/message/close
   events through the existing pump promotion: socket events become event-
   loop tasks exactly like fetch completions (`FIRE_TASK_KEY`,
   `bindings.rs:5739` + `lib.rs:103` pump exports). Unlocks websockets
   (several hundred tests) and is the last "net library done, JS absent"
   surface besides fetch-body streaming.

## 5. Not islands (too big / separately tracked)

Workers/dedicated worker realms, WebAudio, WebGL/WebGPU, service workers,
XMLHttpRequest (needs its own event-loop contract first), IndexedDB beyond a
throwing `open()` stub, Navigation API, view transitions. `exploration/
web-standards-scope.md` §3 P2 already tracks these as post-MVP; they are
quoted here only so the "next 8" list is not misread as the full backlog.

### Appendix A: stub/placeholder file inventory (evidence)

* `crates/bowser_html/src/forms.rs` — **1 line**, placeholder doc comment
  ("Pack html forms constraint validation island heads here when salvaging
  wave-89 agents… must not be committed while this stub exists.");
  `mod forms;` absent from `bowser_html/src/lib.rs` (grep verified). A
  previously-reported ~1.9k-line authored `forms.rs` does **not** exist in
  this tree — any plan citing it must re-verify.

### Appendix B: verification commands used

* `git rev-parse HEAD` → `fcdff06` (worktree == main == develop, `crates/`
  byte-identical via `diff -rq`).
* Names grepped across `crates/bowser_js/src/*.rs` + `bowser_app/src/`:
  `matchMedia`, `MediaQueryList`, `AbortController`, `AbortSignal`,
  `crypto`, `getRandomValues`, `randomUUID`, `indexedDB`,
  `MutationObserver`, `structuredClone`, `atob`, `btoa`, `WebSocket`,
  `XMLHttpRequest`, `Worker`, `Response`, `Headers`, `Request`, `Cache`,
  `ResizeObserver`, `IntersectionObserver`, `CustomEvent`, `KeyboardEvent`,
  `submit`, `reportValidity`, `checkValidity`, `requestSubmit`,
  `scrollIntoView`, `createImageBitmap`, `Path2D`, `OffscreenCanvas`,
  `ImageData`, `MessageEvent`, `InputEvent`, `UIEvent`, `ErrorEvent`,
  `ProgressEvent`, `SubmitEvent`, `DragEvent`, `HashChangeEvent`,
  `popstate`, `hashchange`, `document.cookie`, `FormData`, `Blob`,
  `FileReader`, `postMessage`, `getSelection`, `createEvent`,
  `requestIdleCallback`, `performance.mark`, `customElements`.
* Install-region reads: `bindings.rs` 4951-5930, 10899-11560, 12140-12205,
  12275-12340, 36424-36464; `bindings_storage.rs` 1-260, 560-760, 1112-1271;
  `bindings_canvas.rs` 389-460; `bindings_url.rs` 1-190;
  `bindings_dom_parse.rs` 1-40; `bindings_timers.rs` 190-215.

— end of audit —
