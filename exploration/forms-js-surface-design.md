# Forms JS surface: `checkValidity` / `reportValidity` / `validity` / `setCustomValidity` / `willValidate`

Design doc for surfacing HTML5 constraint validation (WHATWG HTML §4.10.21)
to page scripts. Docs-only deliverable: no source changes and no commits
here — this file is the build plan for one JS-side island plus its wiring list.

Status of the pieces today (all line numbers from this worktree snapshot at
committed HEAD `fcdff06`, unless prefixed "island"):

* **The pure half exists and is green.** `crates/bowser_html/src/forms.rs`
  is authored but UNCOMMITTED — it lives in worktree
  `task-13efef7f` (1916 lines, 31 `#[test]` + 1 doctest, all gates green:
  fmt, clippy `-D warnings`, `--lib forms::` 31/31, full `--lib` 177/177).
  In the *main checkout* (`/home/fare/fare/bowser/crates/bowser_html/src/forms.rs`,
  read via absolute path) the file today is a **1-line placeholder stub**
  ("Pack html forms constraint validation island heads here when salvaging
  wave-89 agents"); the real island must be copied from `task-13efef7f` at
  apply time and landed before anything here can compile.
* **The JS side does not exist.** No `checkValidity`, `validity`,
  `validationMessage`, `setCustomValidity` or `willValidate` anywhere in
  `bowser_js`; `crates/bowser_app/src/window.rs:304-309` documents the gap
  from the app side: "There is no constraint-validation gate in front of it
  yet: Bowser has no form validation subsystem (no `required`, no
  `checkValidity`), so validation passes vacuously and the `submit` event is
  the only gate."
* **No `HTMLInputElement` exists.** There is no per-tag prototype chain and
  no `value` IDL reflection anywhere in `bowser_js`: attribute access is the
  only way a script reaches an input's state today, and the app layer itself
  reads submit-button values as *content attributes*
  (`live_submit_method_and_value`, `crates/bowser_app/src/window.rs:3166-3177`).

## 1. The callable surface the island must drive

From the island (citations are `crates/bowser_html/src/forms.rs` in
`task-13efef7f`):

* `pub fn validate(el: &Element, value: &str) -> ValidityState` (island L282)
  — single entry point. Takes a `bowser_html::tree::Element` **snapshot view**
  plus the caller-owned value.
* `pub struct ValidityState` (island L104-126) — 9 spec flags:
  `value_missing`, `type_mismatch`, `pattern_mismatch`, `too_short`,
  `too_long`, `range_underflow`, `range_overflow`, `step_mismatch`,
  `bad_input`. `pub fn valid(&self) -> bool` (island L128-140) is the
  complement of all nine.
* `pub fn pattern_matches(el: &Element, value: &str) -> bool`
  (island L1442-1446) — the spec-adjacent name over the private
  `pattern_ok` (island L1409; hand-rolled NFA mini-regex, caps at
  island L640-649, L1230).
* **Deliberately out of scope in the island (island L87-89, L29):**
  `customError` ("needs `setCustomValidity` state, a JS-side concern"),
  ancestor context (a `datalist` ancestor, radio groups,
  `form` `novalidate`) and submit blocking. These land with *this* JS design
  (`customError` here) or stay caller territory (M3+, §7).

Eligibility is `eligible()` (island L352-377): HTML namespace, `input`/`textarea`
tags only, not `disabled`, `readonly` where the spec applies it, and not one of
the five barred input states (`hidden`, `button`, `submit`, `reset`, `image`;
island L199). Everything else returns `ValidityState::default()` — all flags
false, `valid() == true`. That is exactly the inactivity contract WebIDL gives
non-form elements on `HTMLElement.prototype` (`willValidate == false`,
`checkValidity()` returns `true`, fires nothing), which this design relies on
below (§4).

Documented behavior the JS layer must not break (island module docs, L13-95):

* **The value is caller-owned.** `validate` never reads the `value` content
  attribute (island L13-21, "a `value` content attribute present on the
  element is *never* consulted"). The JS island owns deciding what "the
  current value" means (§5) and passes it in.
* Checkbox/radio `required` reads the **static `checked` content attribute**
  only; live checkedness and whole-radio-group semantics are the caller's
  (island L385-397). For `<textarea>`, the value must come from text content,
  not attributes.
* `Number`/`range` semantics, step tolerance 1e-9 (island L516), email/url
  subsets, and the never-signal malformed-pattern policy are pinned by the
  island's tests; the JS layer inherits them verbatim and adds nothing.

## 2. How scripts reach elements today (evidence)

Every element handle a script holds is a wrapper object carrying two hidden
own properties, minted by `wrap_node` (`crates/bowser_js/src/bindings.rs:7035`):

* `"\u{0}bowser:ctx"` (`CTX_KEY`, bindings.rs:163) → context id. `apis_rc` ·
  bindings.rs:6792 resolves the `Rc<RefCell<WebApis>>` from the thread-local
  registry.
* `"\u{0}bowser:node"` (`NODE_KEY`, bindings.rs:165) → a `u32` handle into
  `WebApis::node_handles: HashMap<u32, NodeId>` (bindings.rs:2291).
  `target_node` (bindings.rs:6810-6819) maps the wrapper back to the
  `NodeId`; a wrapper **without** `NODE_KEY` (the document wrapper) resolves
  to the document root node.

Wrappers are canonical per node via `GcRoots::wrapper_cache`
(bindings.rs:1886-1896) — and those cache values are **WEAK** (unmarked in
`Trace`, swept entries evicted), so wrapper identity survives only while JS or
the wrapper graph keeps the wrapper reachable. This drives the storage
decision in §5.

Methods are **not** per-node natives. There is exactly one shared
`element_proto` object (built in `install_web_apis_inner`, bindings.rs:5075,
proto chain to `Object.prototype` at 5081), and every tag-specific API is
installed on it as a single tag-gated native: `getContext` (5171-5177, "one
shared prototype, tag-gated natives — because there is no per-tag prototype
chain"), popover (5184-5186), dialog (5195-5198), `focus` (5425). The document
wrapper's prototype is that same `element_proto` (bindings.rs:5686), and the
file already pins the known deviation that text/comment wrappers share it too
(bindings.rs:5134-5146: "text and comment wrappers share this prototype, so
they see `hasAttribute`/`querySelector` too, where browsers give
`undefined`... Left as-is: fixing it would need a separate prototype per node
kind"). Attribute reads/writes go straight to the live DOM:
`n_get_attribute`/`n_set_attribute` (bindings.rs:12932/12981) call
`Document::get_attribute` / `set_attribute` on the real arena
(`bowser_dom/src/lib.rs:2038/2072`).

So: **a script's element state is not a JS-side parallel store.** Attributes
live in the real `bowser_dom::Document` arena (`NodeKind::Element(ElementData
{ tag_name, namespace, attributes })`, `bowser_dom/src/lib.rs:193-210`),
mutated in place by `setAttribute`/`removeAttribute` natives. The only value
state that exists anywhere today is the content `value` attribute itself.

## 3. The adapter decision: read live attributes, build a transient snapshot

`forms::validate` takes `&bowser_html::tree::Element` (island L104, signature
L282), but the live DOM at page-land time is a `bowser_dom::Document`. The two
are different types in different crates — `bowser_dom` owns the JS-era arena
(`ElementData`, `bowser_dom/src/lib.rs:193-210`), while `bowser_html` owns the
parser-era owned tree (`Element { tag, ns, attrs, children, ... }`,
`bowser_html/src/tree.rs:95-118`).

But they are **the same atoms and the same namespace enum**: `bowser_dom`
re-exports `Namespace`, `TagName` and `AttrName` straight from `bowser_html`
(`bowser_dom/src/lib.rs:54-60`: `pub use bowser_html::{...  Namespace, ...}`,
`pub use bowser_html::atom::{AttrName, Name, NameAtom, TagName}`), and it
already builds a transient `bowser_html::Element` from live arena data in
production code — for HTML fragment parsing:

```rust
// crates/bowser_dom/src/lib.rs:1713-1732 (production precedent: the
// fragment parser builds a transient bowser_html::Element from live data)
let (tag, ns, attrs) = match self.kind(el) {
    NodeKind::Element(data) => (
        data.tag_name.clone(),
        data.namespace.clone(),
        data.attributes
            .iter()
            .map(|a| (a.name.clone(), a.value.clone()))
            .collect::<Vec<(AttrName, String)>>(),
    ),
    ...
};
let context = HtmlElement { tag, ns, attrs, children: Vec::new(),
                            template_contents: None, shadow_root: None, loc: None };
```

**Decision: transient-adapter, not a bowser_dom fork of validate.** The JS
island reads the live attributes on demand from the element's
`ElementData.attributes`, clones them into a short-lived
`bowser_html::tree::Element` (tag + ns + attrs only; `children` empty,
`template_contents`/`shadow_root`/`loc` all `None`, exactly the fragment-parser
precedent above), and calls `bowser_html::forms::validate(&el, &value)` on it.
The island is the single implementation of the rules (AGENTS.md: no parallel
mechanisms); nothing is duplicated into `bowser_dom`.

Costs, and why they are acceptable:

* **One small allocation burst per call** (an attr `Vec` + per-attr `String`
  clones; well-formed inputs carry < 10 attrs, each a short string).
  `checkValidity` is a cold, user-paced API — Chrome itself re-runs the full
  validity computation on every read. No new hot path is created; nothing
  here touches paint, layout or the style worker. If a shared-profiler run
  ever shows a real page hot on `checkValidity`, the fix is caching inside
  the island keyed on an attrs-version counter — noted as a risk (§9), not
  built now.
* **Two capsule-discipline points borrowed from the precedent** (both in
  `bowser_dom/src/lib.rs` around L1717-1742): the clone happens while the
  document is borrowed read-only, and `validate` is pure — the transient is
  dropped at the end of the native. No write-back, no tree aliasing.
* **Why not make `validate` generic over an attr-reader trait instead?** The
  island was authored and tested green against the concrete `bowser_html`
  `Element`; re-plumbing its 1916 lines to a trait object would churn all 31
  tests for zero behavioral gain and reintroduce review load on an already
  verified file. The adapter is ~30 lines in one new file instead.
* **What the adapter does NOT do:** no live-DOM `checked`-ness, no radio
  groups, no `datalist` ancestry, no `novalidate` (all documented as caller
  territory, island L29-31). Those need real walking of the parent chain
  which the borrowed document can give (e.g. `Document::parent`, used the
  same way by `disabled_by_fieldset_ancestor` in
  `crates/bowser_app/src/window.rs:3185-3203`) — deliberately deferred to
  milestone 3 with the styling interplay (§7).

### The value source (the other half of the adapter)

`validate` takes the value separately (island L13-21). The JS surface must
pick what "the current value" is. Today there is **no `input.value` IDL
reflection anywhere** (no `n_value_*` natives; the only `value` reflection in
`bindings.rs` is the dialog `returnValue` at 5208-5211 and event-init
`"value"` fields at 11849/11924/20037/20121). The app layer reads submit
buttons' value as a **content attribute** (`live_submit_method_and_value`,
`window.rs:3166-3177`). Numbering:

1. `<input>`: `value` from attr — because no live-value store exists
   (`window.rs:3166` proves attr-read is this engine's established value
   convention for inputs, via the submit-button path). V1 also treats
   `setAttribute('value', x)` and a later `checkValidity` as reading the new
   value — trivially true since attrs are live.
   *Divergence from Chrome:* Chrome's `value` IDL getter returns the *dirty*
   value (user/script-typed state, seeded from the attribute). Bowser's
   attr-read equals Chrome's only when the control was never dirtied. This
   is the same class of divergence the island already pins for checkbox
   `checked` (island L385-397 reads the static attribute; "live checkedness …
   is the caller's"). Real user typing happens via `dispatch_key`/testdriver
   key events (`window.rs:3300`), and no code path today writes any live
   value state — so until a `value` IDL setter lands (a separate, larger
   HTMLInputElement island), attr-read ≡ engine truth.
2. `<textarea>`: `Document::text_content(el)` — the DOM `textContent` is
   already production (`bowser_dom/src/lib.rs:4222`, and exposed to JS by
   the `textContent` accessors, bindings.rs:9388/9413). This matches the
   island's contract (value comes "from its text content", island L16-17).
3. None of the above applies to text/comment wrappers: `target_node` maps
   them to themselves — the tag gate in the adapter (§4) rejects them with
   inactivity before any attr read.

## 4. Where the methods attach: one shared element prototype, tag-gated natives

Follow the engine's one established pattern: **all six surfaces go on the
single shared `element_proto`** as natives, each gated by a tag/namespace
check on the receiver, exactly like `getContext`/popover/dialog/`focus`
(bindings.rs:5146-5198, 5425). There is no per-tag prototype to hang a
real `HTMLInputElement.prototype` off (bindings.rs:5134-5146 documents the
deviation class as accepted engine-wide), so a real as-`HTMLInputElement`
prototype is out of scope for this wave; the WebIDL *behavior* (inactive on
non-form elements) is achieved by the gate instead.

Three consequences, all pinned by existing engine precedent:

* Text/comment wrappers share the prototype, so they see `checkValidity`
  too (the exact deviation already documented for `hasAttribute`/
  `querySelector`, bindings.rs:5134-5146). Pinned, not fixed: matching
  "no separate prototype per node kind" precedent.
* The parse shim: mid-parse scripts get wrappers whose own props are
  `(host_id float, element key)` (`wrap_parse_element`, bindings.rs:25367),
  and the w51 in-place upgrade strips every *shim own name* at upgrade
  (`SHIM_ELEMENT_OWN_NAMES`, bindings.rs:4467; the strip list runs at
  4799-4820). Because the shim never installs a `checkValidity`, nothing to
  strip; post-upgrade wrappers resolve through `element_proto` and get the
  production behavior for free. **No shim surface is added** (V1)
  — mid-parse scripts see `undefined` (documented gap, §9), same as
  `reportValidity`-adjacent APIs like `getContext` today.
* The upgrade path for shim wrappers sets
  `set_prototype(obj, element_proto)` (bindings.rs:4798), so canonical
  production wrappers and upgraded shim wrappers behave identically with
  zero extra wiring.

## 5. `setCustomValidity` state: Rust-side per-context table

The string survives reads and must be reachable without holding any wrapper
alive (the wrapper cache is weak, bindings.rs:1886-1896 — a wrapper dropped by
the GC must not take its custom message with it). Following the
GC-discipline rule pinned for the idb/mutation-obs islands ("NEVER store
`Gc<Object>` handles in Rust-side tables (unrooted)" — host tables hold
plain data keyed by id), the island keeps its own thread-local host:

```rust
// crates/bowser_js/src/bindings_forms.rs (new)
struct FormsHost {
    /// setCustomValidity message per node. Keyed by NodeId (arena-stable
    /// for the document's lifetime: bowser_dom/src/lib.rs:147-156 — the
    /// arena is append-only; ids are never reused), so a collected
    /// wrapper losing its entry is impossible and a wrapper re-wrap keeps it.
    custom_errors: HashMap<dom::NodeId, String>,
}
thread_local! { static HOSTS: RefCell<HashMap<u32, FormsHost>> = ... }
```

* **Keying by `NodeId` is safe**: append-only arena, stable unique ids
  (`bowser_dom/src/lib.rs:146-156`: "unique per node, stable for the
  document's lifetime"). It also matches the mutation-observer host's
  Shape (`bindings_mutation_obs.rs:136-159`: per-context `ObsHost` in a
  thread-local `HashMap<u32, ObsHost>`, plus a `host(ctx, f)` accessor).
* **An empty-`String` entry equals "no custom error"** — `setCustomValidity("")`
  clears (WebIDL: the message is stored as-is; the customError flag is
  `message != ""`). To keep the table unbounded-growth-free, the clear path
  **removes** the entry rather than storing `""`.
* **`validationMessage`** = custom message if non-empty, else the first
  failing flag rendered into Chrome's message templates ("Please fill out
  this field." for valueMissing etc.). Message strings are built from the
  `ValidityState` flags in Rust — no locale negotiation in v1, hardcoded
  English, Chrome-parity wording.
* **`remove_forms_context(id)`** drops the host entry at tab teardown,
  registered in `bindings.rs::remove_context` next to its siblings
  (bindings.rs:531-550: timers/idle/media/idb/mutation_obs/storage/canvas/
  dom_parse all have their `remove_*_context` line).

This gives the spec's exact survival semantics with zero GC coupling: the
message lives while the *node* lives (its id is stable), not while any
wrapper does.

## 6. The `invalid` event

The engine has a full dispatchable path from natives to page listeners,
already used by in-engine host-initiated dispatches: build a `dom::Event`,
wrap it, and drive `run_event_dispatch` — the popover `toggle` precedent
(`dispatch_popover_toggle`, bindings.rs:13469-13493: `dom::Event::new(...)`
→ `wrap_popover_event`-style wrap under the apis borrow → `heap.protect` →
`run_event_dispatch` → `release_temp`). Listeners live in
`GcRoots::listeners: FnvHashMap<(NodeId, u32), Vec<Listener>>`
(bindings.rs:1862), registered by `n_add_event_listener` (bindings.rs:14860),
keyed by interned event-type id; `oninvalid`-style IDL attributes would
follow the `onscrollsnapchange` accessor precedent on `element_proto`
(bindings.rs:5108-5123) but are **out of scope for these milestones**
(add them with the broader `on*` attribute wave; the dispatch below
already reaches `addEventListener` listeners through the normal plan
walk, which is the WPT-relevant surface).

`invalid` spec shape (WHATWG HTML §4.10.21.3 "Firing the invalid event" via
`checkValidity`):

* fired at the control itself, **does not bubble**, **not cancelable** —
  `dom::Event::new("invalid", false, false)` (constructor signature at
  bindings.rs:3862/4002/4047 shows the `(type, bubbles, cancelable)` shape).
* fired synchronously as part of `checkValidity()`/`reportValidity()` when
  the control is invalid — the native is already holding no document borrow
  at that point (the adapter ran earlier, §3), so calling
  `run_event_dispatch` from inside the native is safe re-entrancy, the same
  class as `dispatchEvent` re-entering the invoker (bindings.rs:356-372
  documents the invoker discipline; `n_dispatch_event` at 15610 is a plain
  native).
* ordering: `checkValidity` fires `invalid` once, then returns `false`.
  Listeners mutating the DOM mid-dispatch re-enter normal wrapper
  discipline (weak cache + `wrap_node` re-wrap, bindings.rs:7035).

### `reportValidity` in a headless engine

Chrome's headless/no-rendering behavior: `reportValidity` performs UI only
when there is a rendering surface; otherwise it is *checkValidity plus the
event channel* — and Chrome logs a console error line for the first invalid
control. This engine's `reportValidity` is therefore:

* identical computation and `invalid` firing to `checkValidity` (both
  call one shared internal `validate_and_maybe_fire`),
* same return value (`false` when invalid),
* **plus one error-line note routed to the embedder's console** through
  the engine's existing report-and-continue channel: the native pushes a
  formatted string into `WebApis::task_errors` (bindings.rs:2202-2207:
  "Stringified throws from bindings-owned event-loop tasks ...
  `pump_page_event_loop` drains the vec into the embedder's error
  console"; the push-site idiom is
  `self.apis.borrow_mut().task_errors.push(msg)` at bindings.rs:6261,
  and both pumps drain it — `errors.append(&mut apis.borrow_mut()
  .task_errors)` at bindings.rs:6706 and 6745). This is deliberately
  NOT `EventLoop::console_log` (event_loop.rs:504-530 writes straight to
  stdout/stderr and is the sink behind the page-visible `console`
  builtin, not a bindings-originated note channel), and NOT a
  page-visible `console.error` call. Browsers log a note for the first
  invalid control to their own console; the embedder's error console is
  this engine's equivalent, so the behavior class matches Chrome's
  no-rendering mode and the divergence is format/wording only.
* **no UI, no focus stealing, no scroll-into-view** — engine has no bubbles/
  tooltips (`Focus` exists at bindings.rs:5425, but v1 deliberately does
  not focus: a headless `reportValidity` that moved focus would surprise
  the testdriver's focus tracking). Documented divergence from
  full-Chrome: acceptable this phase; the alternative (dropping the
  method) breaks page feature-detection.

### `willValidate`

Read-only accessor: true iff `validate` would run any check — i.e. the
element is an HTML-namespace `input`/`textarea`, not `disabled`, not
`readonly`-barred, not a barred input state. Since the island's `eligible()`
(which is exactly this predicate) is private, the island adds **one tiny pub
shim** so the JS layer doesn't duplicate the rule:

```rust
// bowser_html/src/forms.rs (island addition, ~4 lines)
pub fn will_validate(el: &Element) -> bool { eligible(el) }
```

This mirrors the existing `pattern_matches` pub-wrapper-over-private pattern
(island L1442 precedent), avoids duplicating BARRED_TYPES/readonly logic in
bowser_js, and keeps the rule testable in the island's test module (one new
case per §8).

## 7. Staged milestones

**Milestone 1 — read-only surface (the core island)**
* Land `bowser_html::forms` (`pub mod forms;` in `bowser_html/src/lib.rs`
  after `pub mod atom;`, i.e. island L19's placement in its lib) + the
  island's tests, from `task-13efef7f`, committed as
  `html: add constraint validation logic (forms.rs)`.
* New `crates/bowser_js/src/bindings_forms.rs` with `install_forms` +
  `will_validate` pub shim + `checkValidity` + `validity` getter + the
  adapter (§3) + `FormsHost` scaffold (§5, unused-but-present so M2 only
  adds behavior).
* Wiring (see §8's file list): `mod bindings_forms;` in
  `bowser_js/src/lib.rs` (the mod block is alphabetical,
  lib.rs:72-111 — after `bindings_event`);
  `install_forms(heap, global, ctx)` inside `install_web_apis_inner`
  beside `install_event_classes` (bindings.rs:5952 region, inside the
  same install that builds `element_proto`);
  `remove_forms_context(id)` in `remove_context` (bindings.rs:531).

`validity` getter details: returns a fresh ordinary object with the ten
readonly data properties (nine flags by their IDL names, camelCase +
`valid`), built with `with_temp_root` (bindings.rs:6111) and
`heap.define_property_str` — the shape every wrapper-builder uses
(e.g. node-list `value` objects at 11844-11860 use exactly this
define-with-enumerable-writable pattern; for a read-only feel use
`writable: false` like `def_readonly`, bindings.rs:5986-5996). NOT a
`ValidityState` prototype: WebIDL makes `ValidityState.prototype` an
interface with only readonly getters and `toStringTag`, but this engine
exposes objects like `classList` without separate prototypes too
(bindings.rs:5125-5133); the object is duck-typed and **fresh each
  read** — a deliberate divergence from Chrome, where `validity` is
  `[SameObject]` (one stable identity, the same discipline the engine
  gives `classList` via its hidden-key cache, `EL_CLASS_LIST_KEY`,
  bindings.rs:13045/13054). If identity tests demand it later, that
  hidden-key cache is the upgrade path. Not built now: no page script
  observes `el.validity === el.validity`, while a fresh object can
  never go stale across a DOM-attribute change between reads.

**Milestone 2 — `setCustomValidity` + `invalid` event**
* `n_set_custom_validity`: `arg_to_string` the single argument
  (bindings.rs:6842), store/remove in `FormsHost.custom_errors` (§5).
  `customError` flag = a host entry exists for the node (the clear path
  removes the entry, so existence is exactly non-empty). `valid` /
  `checkValidity` fold it in: `overall_valid = state.valid() &&
  custom_error.is_none()`, and `validationMessage` prefers the custom
  message over any flag-derived one.
* `n_check_validity` / `n_report_validity` refactored into a shared
  `validate_and_maybe_fire(heap, rc, node) -> bool` that, when invalid,
  builds `dom::Event::new("invalid", false, false)`, wraps via
  `wrap_event` (bindings.rs:9556; `event_proto` from `GcRoots`,
  bindings.rs:9550), `heap.protect`s both wrappers, runs
  `run_event_dispatch` (bindings.rs:15402), and releases (the
  `dispatch_popover_toggle` shape, 13469-13493).
* `validationMessage` getter (message assembly per §5).
* `remove_forms_context` goes from scaffold to real
  (drops the host; must exist before this milestone ships).

**Milestone 3 — interplay with `:invalid` styling & submit gate** (design
only; separate wave)
* The CSS engine does not know `:invalid`/`:valid` today: the pseudo-class
  matcher's name table (bowser_css/src/selector.rs:780-806) has
  `checked`/`disabled`/`enabled` but no `valid`/`invalid`/`required`/
  `placeholder-shown`, and unknown pseudo-classes fail the whole selector
  (`selector.rs:805-806` returns `sel_err("unknown pseudo-class ...")`).
  `:invalid` therefore needs a `PseudoClass::Invalid` arm in
  `bowser_css` (matching.rs pseudo-class dispatch ~1665-1670) plus a
  validity source for the matcher. Because matching is pure DOM-attrs +
  `CssElementState` (matching.rs:180-189 has only
  hover/active/focus/visited) and validity needs *value* + custom errors,
  the clean shape is extending the state map the renderer fills
  (`window.rs:328-334` `InputState.element_states`) with validity bits —
  but validity must then be recomputed on attr writes, which crosses into
  the styler's invalidation path. Out of scope here; the JS surface is
  built so its `ValidityState` computation is the single source both the
  event and the styling hook can call (the `FormsHost` + adapter are
  reusable as-is for a styler-side query fn).
* Submit gate: `dispatch_submit` (window.rs:298-312) returns
  unprevented/unvalidated today, and `dispatch_host_event`
  (bindings.rs:4169) is the production dispatcher wrapper. Gating
  submission on `checkValidity` + firing `invalid` on the first offending
  submittable is a milestone-3 change in `bowser_app`'s
  `submit_activation_close` (window.rs:3326-3345 `fn submit_activation_close`)
  — the doc comment there already anticipates it ("only when it was not
  prevented — re-read the submitter's live value", window.rs:3316).

## 8. File list, signatures, test plan

### Island file layout (all new except wiring)

```
crates/bowser_html/src/forms.rs            # COPIED from task-13efef7f (1916 lines, 31 tests) + will_validate shim (+~4 lines, +1 test)
crates/bowser_html/src/lib.rs              # +1 line: `pub mod forms;` (after `pub mod atom;`; the island's lib already places it at its L19)
crates/bowser_js/src/bindings_forms.rs     # NEW (~450-550 lines incl. tests): adapter, six natives, FormsHost, invalid dispatch
crates/bowser_js/src/lib.rs                # +1 line: `mod bindings_forms;` (alphabetical in the bindings_* block, lib.rs:72-111)
crates/bowser_js/src/bindings.rs           # wiring only: install call in install_web_apis_inner, remove_forms_context
                                          #   in remove_context, and TWO pub(crate) promotions (wrap_event, run_event_dispatch — see below)
```

No `bowser_dom` changes. No `Cargo.toml` changes (`bowser_js` already depends
on `bowser_html` AND the adapter needs no new types: it uses
`bowser_html::tree::Element` which `bowser_dom` already constructs
transiently — the fragment-parser precedent, bowser_dom/src/lib.rs:1726-1742).

### Rust signatures

```rust
// bowser_html/src/forms.rs (island additions)
pub fn will_validate(el: &Element) -> bool;            // wraps private eligible()

// bowser_js/src/bindings_forms.rs (new)
// NOT taking &GcRoots: that struct is private to bindings.rs
// (bindings.rs:1856) and install_event_classes' signature is the
// exception, not the pattern. Everything the natives need at runtime
// (live_document, gc_roots.event_proto, listener buckets) is reachable
// from the Rc<RefCell<WebApis>> that `web_apis(ctx)` returns
// (bindings.rs:524) — the same `apis_rc` resolution every native does.
pub fn install_forms(heap: &mut Heap, global: Gc<Object>, ctx: ContextId)
    -> Result<(), ApiError>;

pub fn remove_forms_context(id: ContextId);

// internals — not pub beyond the module's own native list
struct FormsHost { custom_errors: HashMap<dom::NodeId, String> }
fn host(ctx: u32, f: impl FnOnce(&mut FormsHost) -> R) -> Result<R, NativeError>;

/// Native surface, all installed on the shared element_proto (§4).
fn n_check_validity(heap: &mut Heap, this: Value, args: &[Value])
    -> Result<Value, NativeError>;
fn n_report_validity(heap: &mut Heap, this: Value, args: &[Value])
    -> Result<Value, NativeError>;   // + task_errors note, same boolean
fn n_set_custom_validity(heap: &mut Heap, this: Value, args: &[Value])
    -> Result<Value, NativeError>;
fn n_validity_get(heap: &mut Heap, this: Value) -> Result<Value, NativeError>;
fn n_validation_message_get(heap: &mut Heap, this: Value) -> Result<Value, NativeError>;
fn n_will_validate_get(heap: &mut Heap, this: Value) -> Result<Value, NativeError>;

/// The adapter (§3): a transient bowser_html::tree::Element built from
/// the live ElementData (tag, ns, attr clones), so the *same* Element is
/// used for will_validate/validate/validationMessage in one call.
fn transient_element(doc: &dom::Document, node: dom::NodeId)
    -> Option<bowser_html::Element>;   // None on non-elements / foreign ns

/// Value per §5: input -> "value" content attribute; textarea ->
/// Document::text_content(node).
fn resolve_value(doc: &dom::Document, node: dom::NodeId, tag: &str) -> String;

/// The read side shared by all surfaces: (pure ValidityState, custom msg).
fn validity_of(doc: &dom::Document, node: dom::NodeId, ctx: u32)
    -> (bowser_html::forms::ValidityState, Option<String>);

/// Fires "invalid" when invalid; returns overall validity (M2).
fn validate_and_maybe_fire(heap: &mut Heap, rc: &Rc<RefCell<WebApis>>, node: dom::NodeId)
    -> Result<bool, NativeError>;
```

Two `bindings.rs` visibility promotions the M2 half needs (both are
file-private today, and both are exactly the helpers the popover path
uses): `pub(crate) fn wrap_event` (bindings.rs:9556) and
`pub(crate) fn run_event_dispatch` (bindings.rs:15402). No behavior
change — just the `pub(crate)` the sibling islands needed for their
imports. `dom::Event::new(type, bubbles, cancelable)` needs no promotion
(it is the public re-export at bowser_dom/src/lib.rs:61).

### Test plan

**In-file (bindings_forms.rs, `#[cfg(test)]`)** — the bindings_event.rs
fixture pattern: production install (`Vm::install_page_web_apis(doc.clone(),
base, "Test/1.0")`, sibling island at task-837a1e5c:830), a doc kept alive
by an `Rc` in the fixture (WebApis holds a `Weak` — dropping it strands the
DOM: fixture bug pinned in the event-island wave), eval asserts via
`assert_eq!` on `Value` results:

* M1: `willValidate` true/false matrix (disabled input, `type=hidden`,
  non-input `<div>`, `<textarea readonly>`); `checkValidity()` spot checks
  replaying the island's cases through the JS path (required-empty →
  false; email `a@b.c` → true; number bad input → false; step mismatch →
  false; range reports `badInput` per the pinned divergence);
  `validity.valueMissing === true` and the
  logical NOR of the flags; non-form element (`<div>`) returns `true` and
  a fresh all-false validity object; **adapter liveness**:
  `setAttribute('required','')` then `checkValidity()` flips to false
  (proves attrs read from the live arena, not a cached snapshot);
  textarea value picked up from text content once a `textContent`-write
  path exists — until then assert the parse-time text content works.
* M2: `setCustomValidity("boom")` → `customError === true`, `valid ===
  false`, `validationMessage === "boom"`; `setCustomValidity("")` clears
  and removes the entry (length of the host map asserted via a test-only
  accessor); the `invalid` event fires once during `checkValidity()` on an
  invalid control (listener via `addEventListener`, log-list evidence per
  the `w89_task_order.rs` drain pattern), `event.bubbles === false`,
  `event.cancelable === false`, and **not** fired when valid;
  reportValidity pushes the `task_errors` note (asserted by draining the
  pump's returned error vec after the eval)
  and returns the same boolean.
* GC/leak discipline: allocate many wrappers (force collections) then read
  `customError` — message survives wrapper churn (weak-cache discipline),
  no host entries survive `remove_forms_context` after uninstall
  (context table cleared).
* Inherited-from-island pin: at least one test per documented divergence
  that the JS layer must keep (range dirty-value + email `a@b` rejected).

**Integration (bowser_app-level)**
* `crates/bowser_app/tests/` page-driven: render a page with an invalid
  control, `checkValidity` from script, and (M3) `:invalid` styled diff.
* WPT-direction: `html/semantics/forms/constraint-validation` covers most
* WPT-direction: `html/semantics/forms/constraint-validation` covers most
  of this surface, but much of it presumes live `value`/`checked` state
  (dirty-value flag, user-typing model, `form.requestSubmit`) that this
  engine does not model yet, so those tests stay red for reasons outside
  this island. Land the unit coverage above first; use the suite as the
  long-term scoreboard, not the wave gate.

## 9. Risk list

1. **The island must be landed first, and from the right copy.** The main
   checkout's `forms.rs` is a 1-line placeholder stub; the real 1916-line
   island exists only in worktree `task-13efef7f` (verified: 34 worktrees
   scanned; only that one holds 1916 lines). Applying from the wrong
   worktree (e.g. `task-7d48c8e3`, which holds a 0-byte file) ships an
   empty module behind a `pub mod` line. Gate: `wc -l` the file before
   `git add`.

2. **Private-API promotion churn in bindings.rs.** M2 needs
   `wrap_event` (bindings.rs:9556) and `run_event_dispatch`
   (bindings.rs:15402) as `pub(crate)`. Both are one-token diffs, but
   they touch the 60k-line file the sibling islands are also editing at
   apply time (the orchestrator's own wiring list: event/idb/media/
   mutation_obs all touch `install_web_apis_inner` and
   `remove_context`). Sequence the forms island's bindings.rs edits
   after theirs, or expect trivial conflicts.

3. **Borrow discipline in the fire path.** `validate_and_maybe_fire`
   must drop every `WebApis`/`Document` borrow before calling into
   `run_event_dispatch`, which re-borrows and invokes JS (the same
   discipline popover and host dispatch follow — plan entries built
   under the borrow, then the borrow dropped before invocation,
   bindings.rs:15402's "Build the full invocation plan under the apis
   borrow, then drop it before invoking JS" comment and the
   `dispatch_host_event` shape at 4169). Getting this wrong panics on
   re-entrancy (`RefCell`), not silently corrupts — cheap to catch via
   the M2 listener test with a listener that re-reads `validity` and
   calls `checkValidity` again.

4. **`checkValidity` re-entrancy on itself.** A listener that calls
   `checkValidity` inside `invalid` re-enters the whole pipeline,
   causing potential event recursion (spec: the inner call fires
   another `invalid`; browsers allow it and pages rarely do it).
   Mitigation: none needed for correctness (each call is independent
   and side-effect-free), but a pinned test should assert the nested
   call returns cleanly and fires exactly one nested event.

5. **`reportValidity` console channel is a divergence, not parity.**
   Chrome surfaces a real validation bubble; this design surfaces an
   error line in the embedder's console. Any WPT test asserting focus
   change, scroll, or UI appearance will stay red; flag those expected
   failures in the driver's `expect_fail` metadata rather than chasing
   them (`bowser-app/src/bin/bowser-wpt.rs` `expected_fail` mechanism,
   repository map line 273).

6. **No live-value state = API answers can diverge from Chrome on
   dirtied controls.** Until an `input.value` IDL setter exists, a page
   script that does `el.value = "x"` (plain property write on the
   wrapper — a JS data property, NOT reflected into the attribute)
   expects Chrome-parity `checkValidity == true`, but this engine still
   reads the attribute and reports invalid. This is *the* known
   fidelity gap, already pinned by the island for `checked`
   (island L385-397), and it is the strongest reason milestone 2
   must not claim WPT conformance — document it in the module docs and
   the risk register of the eventual HTMLInputElement wave (the natural
   home of the dirty-value flag; a live `value` store would slot into
   the same `FormsHost`-shaped per-context table or a
   `WebApis`-owned map, and `resolve_value` (§5) is the single seam to
   swap).

7. **`validity !== validity` divergence** (fresh object per read,
   §7 M1). Low risk: no mainstream site depends on `ValidityState`
   identity; the hidden-key cache is the cheap upgrade if a test does.

8. **Attr-clone cost per call** (the adapter, §3) — O(attrs ×
   string-length) per read of any of the four getter/methods, plus one
   per `checkValidity` call. Real pages call these a handful of times;
   not a hot path. Profile before optimizing (AGENTS.md rule 2); the
   memo-by-attrs-version idea stays a note, not code.

9. **Radio-group / datalist / novalidate blindness.** The island
   computes single-element validity (island L29-31: "Ancestor context
   — a `datalist` ancestor, radio-group semantics, `form` `novalidate`
   — is caller territory"). The JS layer inherits this blindness:
   `checkValidity` on a radio in a group where a sibling is checked
   reports `valueMissing` where browsers do not. Pinned divergence,
   milestone-3 fix candidate via `Document::parent` walks
   (bowser_dom/src/lib.rs parent traversal precedent:
   `disabled_by_fieldset_ancestor`, window.rs:3185-3203).

10. **`select`, `fieldset > legend`, `form` element surfaces stay
    out.** `select` needs option-walk semantics the island explicitly
    does not implement (island L30: "`select` (needs option-walk
    semantics)"), and `form.checkValidity()`/`form.reportValidity()`
    (iterate submittables) need a form-association model the engine
    does not have. Any page relying on them sees `undefined` methods.
    Keep them off the surface list this wave; add with M3's submit gate.

11. **Test-fixture discipline.** The in-file tests must keep the
    `Rc<RefCell<Document>>` alive in the fixture (WebApis holds a
    `Weak`); dropping it strands every DOM native with "document is
    gone" — pinned by the bindings_event island. Also remember
    `js join()` renders null/undefined as `""`, so asserts on joined
    strings must compare with `===`/`typeof` instead.

12. **fmt/clippy gates on the island copy.** The island was authored
    and gated green in its own worktree (with
    `CARGO_TARGET_DIR=/tmp/bwt-forms`); running the gates in the main
    checkout reuses none of that target dir, and `bowser_js --lib`
    test builds are the long pole (the event island measured ~7min cold
    just for the test binary). Gate command list (run per milestone):
    `cargo fmt --check`; `cargo clippy -p bowser_js --lib -- -D
    warnings`; `cargo clippy -p bowser_html --lib -- -D warnings`;
    `cargo test -p bowser_html --lib -- forms::`; `cargo test -p
    bowser_js --lib bindings_forms -- --test-threads=1`.
