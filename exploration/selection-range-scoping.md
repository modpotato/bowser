# Selection & Range: design + scoping pass

Status: scoping only. No source changes, no commits. All evidence is from the
committed HEAD of this worktree snapshot (`git branch: develop`).

Scope: DOM Range (the full API family), `window.getSelection()` /
Selection, `document.caretRangeFromPoint`, and the text-control selection
surfaces (`input`/`textarea` `selectionStart/End/Direction`,
`setSelectionRange`, `select()`), plus the rect-mapping tail
(`Range.getClientRects`/`getBoundingClientRect`) that WPT exercises
end-to-end.

Method: read `bowser_dom`'s document model, grepped the JS bindings for
every surface named above, read the layout text-fragment model, and read
the WPT runner + expected-failure tooling. Every claim carries file:line
evidence. Where a number is about the *upstream* WPT tree rather than this
repo, it is marked as such (there is no WPT checkout on this box; see
§4.2).

## 1. What the document model gives us (`bowser_dom`)

### 1.1 Node addressing

The tree is a single append-only arena inside `Document`
(crates/bowser_dom/src/lib.rs:3-17). `NodeId` is `{index: u32, doc: u32}`
(crates/bowser_dom/src/lib.rs:143-147): slots are never reused, so a
`NodeId` stays valid for the lifetime of the `Document` across any number
of mutations (crates/bowser_dom/src/lib.rs:150-160). Every `NodeId`
carries its owning document's tag and accessors fail closed on foreign ids
(crates/bowser_dom/src/lib.rs:140-142). This is *exactly* the property a
Range boundary needs: `(container: NodeId, offset: u32)` remains
meaningful across the mutations the spec's range-mutation rules describe,
and a Range that outlives its container degrades to "detached" rather than
dangling.

`NodeKind` (crates/bowser_dom/src/lib.rs:162-181):
`Document`, `DocumentType(..)`, `Element(ElementData)`, `Text(Arc<str>)`,
`Comment(String)`, `ProcessingInstruction { target, data }`,
`DocumentFragment`. Note there is **no separate CharacterData type**: text
payload is an `Arc<str>` carried inline in the enum (lib.rs:174), interned
per document for short strings (`intern_text`, cap
`MAX_INTERN_TEXT_LEN = 64` at lib.rs:942, called from
`create_text_node` lib.rs:1164-1165 and `set_text_node_data`
lib.rs:1646-1654).

### 1.2 Offset-based addressing: present in substance, absent in API

The tree supports the two offset domains a Range boundary needs, but
exposes neither as an API:

- **Child-index offsets** (element/document/fragment containers): the
  first-child/next-sibling linked list (lib.rs:4-5, `Node` struct
  lib.rs:430-442) plus `children()` (lib.rs:1952-1964),
  `first_child`/`last_child` (lib.rs:1976, 4341),
  `next_sibling`/`previous_sibling` (lib.rs:1997, 2011),
  `parent` (lib.rs:1946) give order-stable child positions. Insertion and
  removal go through four choke points — `append_child` (lib.rs:1277),
  `remove_child` (lib.rs:1304), `insert_before` (lib.rs:1336),
  `replace_child` (lib.rs:1390), plus `remove` (lib.rs:1443) — which is
  where mutation-resiliency hooks would splice (§6.1).
- **Text offsets**: text is stored as UTF-8 (`Arc<str>`), with no
  code-unit indexing API in `bowser_dom`. The *WebIDL* offset domain for
  Range is UTF-16 code units, and `bowser_js` already owns UTF-16 unit
  machinery: `Wtf8::code_units` / `units_len` / `nth_unit` / `slice_units`
  (crates/bowser_js/src/wtf8.rs:160-200). So the offset-domain decision is
  forced: a `bowser_dom` Range should store offsets as UTF-16 code units
  (matching what JS passes and what WPT asserts), converting to byte
  offsets inside its own algorithms.

### 1.3 What is missing for the Range algorithm set

- **`splitText` primitive**: nothing in `bowser_dom` splits a text node
  (the only text mutator is the private `set_text_node_data`,
  lib.rs:1646). `extractContents`/`deleteContents`/`cloneContents` all
  need partial text nodes; `cloneContents` can synthesize them with
  `create_text_node` (lib.rs:1164), but `extractContents` needs a real
  split (and `CharacterData.splitText` is a later JS surface anyway).
- **Document-position comparator**: `is_ancestor_or_self`
  (lib.rs:5073) and `walk_preorder` (lib.rs:4078) are private.
  `compareBoundaryPoints` needs a public "is A before B in tree order"
  helper (~50-80 LOC addition to lib.rs, no design change).
- **Deep clone**: exists — `clone_node(node, deep)` (lib.rs:1472-1490),
  including shadow-root cloning — so `cloneContents` has its substrate.
- **Mutation hooks**: the `MutationObserver` registry landed with
  *passive, unwired* hooks — module docs list the exact splice points and
  state "The DOM mutation paths do *not* call the `notify_*` hooks yet"
  (crates/bowser_dom/src/mutation_observer.rs:6-15); the JS island's own
  test feeds the registry directly for the same reason
(crates/bowser_js/src/bindings_mutation_obs.rs:1223-1226). Range
mutation-resiliency needs the *same* choke points, which is a synergy,
not a conflict (§6.1).

## 2. What scripts can see today (`bowser_js`)

A repo-wide grep for `getSelection`, `selectionStart`, `selectionEnd`,
`selectionDirection`, `setSelectionRange`, `caretRangeFromPoint`,
`caretPositionFromPoint`, `createRange`, `select()`(text control),
`contenteditable`, `execCommand` returned **zero hits** (search over all
`*.rs`; `contenteditable` exists only as a parsed name atom
crates/bowser_html/src/atom.rs:95,492 with no behavior attached). The
Selection/Range surface is entirely absent end-to-end.

What IS installed, and what a Range/Selection island would sit next to:

- **Element tree surfaces** (one shared element prototype; per-tag
  prototypes do not exist — documented knowingly at
  crates/bowser_js/src/bindings.rs:5148-5156): `getAttribute`/
  `hasAttribute`/`setAttribute`/`removeAttribute`/`appendChild`/
  `insertBefore`/`removeChild`/`matches`/`closest` (bindings.rs:5140-5164),
  `querySelector(All)`, `getContext` (canvas), popover trio, dialog
  accessors (`returnValue`/`closedBy`, bindings.rs:5210-5228), and the
  reflection accessors (`className`, ...). None of these are
  Range-boundary-aware, and nothing stores per-node selection state.
- **Text nodes**: a minimal `Text` wrapper with
  `textContent`/`nodeValue`/`data` accessors and the empty
  `childNodes` snapshot list (bindings.rs:35716-35776); the parse shim's
  own variant declares "Detached: sets do not write back into the tree"
  (bindings.rs:35718-35721), pinning that text-data mutation from JS is
  shim-only there. The production path routes through
  `n_text_content_set` (bindings.rs:9411-9423) → wrapper discipline
  described at bindings.rs:9320-9378 — snapshot or lazy-accessor sync,
  `TextSync::Eager|Lazy` (bindings.rs:7170-7186).
- **Geometry**: `getBoundingClientRect`/`getClientRects` exist but are
  border-box-only. `n_get_client_rects`'s docs state the gap exactly:
  "Fragment-level rects (multi-line inlines) are a phase-2 gap: one
  border-box rect covers testdriver.js's center-point computation"
  (bindings.rs:8792-8796); both natives go through
  `scroll_shift` viewport/scroll translation (bindings.rs:8774-8790,
  8805-8843). A `DOMRect` constructor and prototype exist
  (bindings.rs:5953-5954) — Range rect methods reuse them.
- **Hit testing**: `document.elementFromPoint` exists in both production
  (bindings.rs:5575, native at 8661) and parse shim (bindings.rs:23956,
  24359), over the app-layer `hit_test_at_point`
  (crates/bowser_app/src/script.rs:1834-1847) /
  `window::hit_test` (crates/bowser_app/src/window.rs:462-472: deepest,
  topmost, scroll-offset/translate-aware). `caretRangeFromPoint` has a
  ready substrate here — same walk, different leaf predicate (text
  fragments instead of element border boxes).
- **Node identity plumbing**: wrappers are cached per `NodeId` through
  `WebApis::wrapper_cache` and `register_node_handle`/`node_of_handle`
  (bindings.rs:2291, 2418-2428); `wrap_node` (bindings.rs:7035+) mints
  fresh wrappers on demand and keeps the invariant that the same node
  gets the same JS object. Range objects will need the inverse map
  (JS wrapper → NodeId, already available via
  `NODE_KEY`/`target_node`), and Selection objects will need GC-safe
  storage of node references (the dense-holder-array pattern —
  mutation-observer island, bindings_mutation_obs.rs:126-158 — is the
  template).
- **Event surface**: generic `addEventListener`/dispatch exists; the
  `selectionchange` and `selectstart` event types are not dispatched
  anywhere (grep over `crates/` finds no `selectionchange` hit). The
  engine-side `Event` constructor exists in bindings.rs proper
  (`n_event_ctor`, installed by `install_event_classes`
  bindings.rs:5952, 9787, 10998-11023); the CustomEvent-ctor island is
  still a stub file in this snapshot
  (crates/bowser_js/src/bindings_event.rs:3) and lands separately.

**Table 1 — sub-surface status (all file:line in this snapshot)**

| Sub-surface | Status | Evidence |
|---|---|---|
| Range data structure | absent | no `Range`/`createRange` anywhere in `crates/` (grep, §2) |
| `new Range()` + boundary setters/getters | absent | bindings.rs has no Range ctor (grep; install list bindings.rs:5140-5231) |
| `setStart/setEnd/collapse/setStartBefore/After/setEndBefore/After` | absent | same grep |
| `selectNode/selectNodeContents` | absent | same grep |
| `compareBoundaryPoints` | absent | needs tree-order comparator; `is_ancestor_or_self` private (bowser_dom/src/lib.rs:5073) |
| `cloneContents/extractContents/deleteContents/insertNode/surroundContents` | absent | needs `splitText`-able text nodes; only `set_text_node_data` exists (bowser_dom/src/lib.rs:1646) |
| `Range.getClientRects/getBoundingClientRect/collapsed` semantics | absent; DOMRect + border-box infra ready | bindings.rs:5953, 8792-8843; fragment rects named a gap at bindings.rs:8795 |
| `window.getSelection()` | absent | grep zero hits |
| Selection (`anchorNode/focusNode/.._Offset/isCollapsed/rangeCount`, `getRangeAt/addRange/removeRange/removeAllRanges/collapse/selectAllChildren/modify?`) | absent | grep zero hits; no per-realm selection state container |
| `document.caretRangeFromPoint` | absent; hit-test substrate ready | elementFromPoint at bindings.rs:8661 over script.rs:1834 |
| `input`/`textarea` `selectionStart/End/Direction` getters | absent | grep zero hits; no `HTMLInputElement` surface at all |
| `input`/`textarea` `setSelectionRange`/`setRangeText`/`select()` | absent | same grep |
| `selectionchange` event | absent | grep zero hits in `crates/` |
| text-control `value` (prerequisite for selection props) | partial: shim-level only, no production reflector | parse-shim text wrapper bindings.rs:35716-35776; production `n_text_content_set` is node-level, not value-level (bindings.rs:9411) |
| `focus()`/`activeElement` | partial/no-op | `n_element_focus` returns `undefined` for everything; focus state is Rust-side in `bowser_app` and "a bridge needs design first" (bindings.rs:9285-9299) |
| form constraint validation (adjacent, for scope smell) | absent | crates/bowser_app/src/window.rs:303-312: "Bowser has no form validation subsystem (no `required`, no `checkValidity`)" |

The `value` row is the important one: in a browser, input/textarea
selection state lives on the *value domain* of the control, which Bowser
does not yet model (the visible text of an input comes from its DOM
children; there is no value/selection/dirty-state model; window.rs:303
confirms there is no validation gate on submit either). WPT's
`selection-start.html`-family tests are the ones that would hit this
first (§4).

## 3. Layout: mapping an offset to a rect (`bowser_layout`, `bowser_paint`)

The renderer already has the exact data a caret/selection rect needs:

- `TextFragment` (crates/bowser_layout/src/lib.rs:445-449): `{ rect:
  Rect, baseline: f32, text_range: Range<usize> }` where `text_range` is
  a **byte range into the box's (whitespace-collapsed,
  text-transformed) `LayoutBox::text`** (field docs lib.rs:511-515,
  fragment docs lib.rs:440-443). Paint consumes
  fragments verbatim ("Paint renders the fragments in order without
  re-running line breaking", lib.rs:443); `bowser_paint`'s display list
  carries one text run per fragment (crates/bowser_paint/src/display_list.rs:517-527,
  slicing helper `verbatim_slice` at display_list.rs:3821).
- `LayoutBox` (crates/bowser_layout/src/lib.rs:500-533) carries `text:
  Option<Arc<str>>` (the same interned `Arc` as the DOM's, lib.rs:511-515)
  and `node: Option<NodeId>` (lib.rs:516) — so box → DOM node is direct,
  and the box's byte offsets index the DOM node's *rendered* text.

Two structural consequences for Range rect mapping:

1. **Offset-domain mismatch is the core risk.** A Range boundary is a
   UTF-16 code-unit offset into the DOM's raw text; a fragment's
   `text_range` is a byte offset into collapsed/transformed text
   (`collapse_ws` crates/bowser_layout/src/boxes.rs:753). Mapping
   boundary → rect needs (a) DOM-raw → DOM-rendered byte mapping
   (undoing collapse/transform, lossy in general), then (b) intra-fragment
   glyph-advance interpolation for the caret x. Collapsing is *mostly*
   invertible for offsets by walking both strings in lockstep, but
   `text-transform` (uppercasing) can change the string's UTF-16 length,
   which is exactly the class of edge WPT loves. Any phase-4 must pin
   scope: same-node text boxes whose rendered text derives
   un-morphed-length from the DOM text (i.e., no `text-transform`, no
   `white-space` morphing beyond collapse, which is monotone in byte
   length).
2. **Fragment-rect plumbing already exists for elements**
   (`getClientRects`, border box) but is explicitly single-rect
   (bindings.rs:8792-8796). Range rects generalize *that* to per-fragment
   rects, and caretRect is the degenerate one-pixel-wide case. There is
   no per-fragment glyph-position query today (no
   `FontMetrics::advance_of(text, byte)`); the shaping path lives in
   paint (display_list.rs:25-56, 517), so a caret x is currently
   computable only by re-measuring the prefix — acceptable (fonts are
   cached; the measure is O(prefix)), but it is a real dependency:
   `bowser_js` would need a new `bowser_layout`/`bowser_paint`-side
   helper (`fragment_rect(node, byte_offset) -> Option<Rect>`).

`hit_test` (crates/bowser_app/src/window.rs:462-472) is the reverse map
(point → node). `caretRangeFromPoint` wants point → (text node, offset):
reusing the box walk but descending into `fragments` and picking the
fragment whose rect contains the point, then inverting intra-fragment x
to an offset via the same prefix-measure helper. Shared dependency with
the previous bullet — one new layout-side function serves both
directions.

## 4. WPT: which families care, and what this unlocks

### 4.1 Runner mechanics (this repo)

`RunConfig` filters by substring include/exclude and test kind
(crates/bowser_wpt/src/runner.rs:55-115); kinds come from the manifest
(`TestKind` = Testharness/Reftest/PrintReftest/Manual/Crashtest/Other,
crates/bowser_wpt/src/manifest.rs:45-57). Expected failures are catalogued
in `.ini` metadata (`crates/bowser_wpt/metadata/{CSS2,css-position,css-tables}.ini`,
83 catalogued sections total) parsed by `ExpectedMetadata`; the triage
tool mirrors the semantics (`tools/wpt-triage.py:1-180`, fixture catalog
at `tools/fixtures/wpt-triage/metadata/dom.ini`). Selection/Range tests
appear in *no* current catalog — none have been triaged yet, which means
they are all currently in the "NEWF" bucket if run.

### 4.2 Upstream families (names from the WPT tree layout; no checkout here)

There is **no WPT checkout on this box**: `vendor-sources/` exists but
holds only `fingerprint-gen/` and `wreq-util/` — no `wpt/` (and no
`test262/`; the test262 snapshot turn recorded the same absence). The
fixture-side wpt tree under
`crates/bowser_app/tests/fixtures/wpt/` contains only a handful of
reftests plus `resources/testdriver.js` and `testharness.js`. The
family list below is therefore upstream-layout knowledge, labeled as
such — verify against the real checkout when it lands:
- `dom/ranges/` (Range API conformance; upstream is ~200 files), and
  `dom/selection/` — pure Range/Selection semantics, no rendering.
  *Unlocked by phase 1+2.*
- `selection/` top-level family (upstream): `caret-position.html`,
  `selection-extend.html`, `selection-collapse.html`,
  `selection-directionality.html`, `selection-get-client-rects.html`,
  `selection-caret-from-point.html` — these need Selection + rect/point
  mapping. *Phase 3+4.*
- `editing/` (run/`contenteditable/`, `input/`): selectionStart/End/
  Direction and setSelectionRange. *Phase 3*, but blocked on the
  text-control value model (§2, `value` row) — selection state is a
  property of the value domain.
- `css/css-highlight-api/` + `::selection` rendering reftests and
  `custom-highlight` (Interop 2026 lists custom highlights as a focus
  area, see exploration/web-standards-scope.md:10) — need Range + paint
  of selection. *Phase 4+, explicitly out of scope here.*
- Incidental: `css/css-cascade`/`cssom` families call
  `getSelection().rangeCount`/`collapse` in setup helpers less often
  than editing does; the biggest single consumer of a correct
  `window.getSelection()` is actually **testharness helper pages in
  `editing/`** and the `selection/` family itself.

Per the project's own scope list, "ranges/selection (needed by editors
and copy/paste)" is DOM-Core wave-3 material (exploration/web-standards-
scope.md:31) and "visible text selection" is paint-wave material (§35 of
the same file).

## 5. Phased plan

### Phase 1 — Range as a pure `bowser_dom` data structure

New module `crates/bowser_dom/src/range.rs` (crate has no deps beyond
bowser_html/encoding/url, crates/bowser_dom/Cargo.toml
`[dependencies]` — no new deps).

Data model, spec-shaped:

```rust
pub struct RangeBoundary { pub container: NodeId, pub offset: u32 }
pub struct DomRange { start: RangeBoundary, end: RangeBoundary }
```

DOM Standard semantics to implement (each a test-driven unit):

- validation: container must be Text/Element/Document/DocumentFragment
  (`NodeKind` lib.rs:162-181); offset ≤ child count / UTF-16 unit length
  (units via an ASCII-fast byte↔unit helper local to the module);
- `compare_boundary_points` (+ the four `START_TO_START`.. constants):
  needs a public tree-order comparator; add
  `pub fn precedes_in_tree(&self, a..) -> Ordering` beside the private
  `is_ancestor_or_self` (lib.rs:5073) — ~60 LOC into lib.rs;
- `collapsed`/ equality/ `clone`;
- `selectNode`/`selectNodeContents`/`setStart..` family, `intersectsNode`;
- `cloneContents` (→ new DocumentFragment + `create_text_node`,
  lib.rs:1164; deep `clone_node` exists, lib.rs:1472);
- `extractContents`/`deleteContents`/`insertNode`/`surroundContents`
  — these need a `split_text(container, offset) -> NodeId` primitive
  added next to `set_text_node_data` (lib.rs:1646): allocate a new Text
  node carrying the tail, shorten the head, `insert_after` via
  `insert_before(parent, tail, next)` (lib.rs:1336). ~80 LOC.
- **mutation resiliency** (DOM Standard "live ranges" logic): the rules
  keep a live range's boundaries coherent under insertion/removal at or
  before the boundary. They belong in `bowser_dom` as pure functions
  over `(boundary, mutation) -> boundary` applied at the mutation
  choke points (`append_child` 1277/`remove_child` 1304/
  `insert_before` 1336/`replace_child` 1390, `remove` 1443, and the text
  setters) — the *same* choke points the mutation-observer module
  already documents as its splice sites (mutation_observer.rs:10-15).
  A `RangeRegistry` (per-`Document`, like `dirty_subtrees`
  lib.rs:737/1215-1217) holds live ranges so resiliency can fix them in
  place without JS knowledge.

Tests: 100% pure-tree unit tests in the crate's `tests` module, no
rendering, mirroring the DOM Standard's range contract (insertion
before/in/after boundary, removal containing boundary, text split,
partial-clone edge cases). The `bowser_html` forms
constraint-validation island (authored in a sibling worktree, 31 tests;
in this snapshot it is a placeholder stub — crates/bowser_html/src/forms.rs:1) is the
structural precedent for a pure module with a JS surface later.

**LOC estimate: ~1,400–1,900** (range.rs ~1,100 with docs; ~130 split_text
+ comparator + registry in lib.rs; tests inline per house style, cf.
mutation_observer.rs = 1,142 lines / 21 tests).
**Unlocks (upstream WPT):** `dom/ranges/*` core-contract subset that
doesn't need Selection or rects (boundary math, compare, clone/extract
semantics against a hand-built tree) — realistically 30–50% of that
family once JS-wired (phase 2), since the remainder wants Selection.

### Phase 2 — JS constructor surface: `new bindings_range.rs` island

Same shape as the landed bindings islands (bindings_idle.rs
is 1,096 lines; bindings_idb.rs 1,587; bindings_media.rs 1,336;
bindings_mutation_obs.rs 1,851 — the wave-88 island family):

- `new Range()` (0-arg ctor; boundaries default to document, offset 0),
  `setStart/setEnd/setStartBefore/After/setEndBefore/After` (unwrap node
  wrappers via `target_node`/`NODE_KEY` bindings.rs:165),
  `collapse`, `selectNode`, `selectNodeContents`,
  `compareBoundaryPoints(how, other)` (TypeError on non-Range), constant
  props (START_TO_START..), `cloneContents`/`extractContents`/
  `deleteContents`/`insertNode`/`surroundContents`,
  `detach` (no-op, legacy), `intersectsNode`, `commonAncestorContainer`
  (needs one `bowser_dom` walk), `collapsed`, `startContainer`/
  `startOffset/endContainer/endOffset` getters.
- Storage: wrappers carry hidden `RANGE_CTX_KEY`/`RANGE_KEY` ints,
  Rust-side thread-local table per ContextId → (doc lifetime via
  `live_document`, `DomRange` handle) — the bindings_dom_parse /
  bindings_mutation_obs holder pattern
  (bindings_mutation_obs.rs:126-158), GC-safe by keeping only ids in
  Rust tables and the `Gc<Object>` rooted on a global holder array.
- `document.createRange()` next to `createTextNode`
  (bindings.rs:5605).
- Install as its own `install_range`/`remove_range_context` pair;
  `bowser_js` already depends on `bowser_dom`, so no Cargo changes.

**LOC estimate: ~1,200–1,500** (island file) **+ ~40** wiring in
bindings.rs + lib.rs `mod` line (install at install_web_apis_inner next to
the mutation-observer install, bindings.rs:5864 pattern; remove_context
next to the siblings).
**Unlocks:** the whole `dom/ranges/` family's scriptable parts that run
against a static document; any harness helper calling `createRange`
inline (custom-highlight setup, `css/css-highlight-api` harness pages
are the notable consumer besides dom/ranges).

### Phase 3 — Selection singleton + input/textarea selection props

Parts:

1. **Per-realm Selection state in the Rust app layer**: an
   `anchor: RangeBoundary`/`focus: RangeBoundary` pair (or a DomRange)
   per realm, not per JS context-heap-object. `window.getSelection()`
   returns a singleton wrapper per realm. Methods per the spec subset
   WPT hits: `getRangeAt(0)`, `rangeCount`, `isCollapsed`,
   `collapse(node, offset)`,
   `collapseToStart/End`, `extend`, `selectAllChildren`,
   `add/removeRange`, `removeAllRanges`, `setBaseAndExtent`,
   `empty` (alias), `type` ("Caret"/"Range"/"None"), `toString`.
   Needs: the focus foundation — `activeElement` and real focus
   movement are currently a documented no-op bridge
   (bindings.rs:9285-9299), and Selection conceptually lives "on the
   focused document". Bowser's focus state is Rust-side in
   `bowser_app::window` (focused: Option<NodeId>, window.rs:327-328),
   so the Selection state belongs beside it, with a small bridge like
   the ones testdriver uses.
2. **`selectionchange` event dispatch** on collapse/extend (simple:
   the event dispatch path exists; only the trigger points are new).
3. **input/textarea props**: `selectionStart`, `selectionEnd`,
   `selectionDirection` getters, `setSelectionRange(start, end, dir)`,
   `setRangeText`, `select()`.
   **This is the phase's real cost and its biggest dependency risk**:
   Bowser has *no* text-control value domain. An `<input>`'s value is
   not a string anywhere Rust-side; there's no HTMLInputElement
   interface at all (window.rs:303-312 documents the adjacent gate
   absence: no validation subsystem). Doing selection without value
   means defining the value model first (a `FormControlValue`
   (`value: String`, selection: (start,end,dir), dirty flag) used by
   `value` getter/setter + submission + normalization).
   A minimal honest subset: model only `text`/`search`/`url`/`password`-
   style single-line value semantics, store selection in UTF-16 units,
   treat the control's rendered text as its value, skip
   directionality edge cases beyond `"forward"|"backward"|"none"`, and
   print the divergences in module docs (the house pattern the
forms island applies to email/pattern subsets).

**LOC estimate: ~2,000–2,800**: bindings_selection.rs ~900–1,200; form
control value model (bowser_app or bowser_js, own island)
~500–800 + `selectionchange` dispatch ~60 + wiring ~100.
**Unlocks (upstream WPT):** `dom/selection/*` (script-only parts),
`editing/input/selection-start.html`-family and
`editing/run/*` that don't need caret rendering; instant testharness
helper compatibility for anything calling `getSelection()` defensively.

### Phase 4 — Rect mapping via layout fragments

- `Range.getClientRects()`/`getBoundingClientRect()` over
  `TextFragment.text_range` (bowser_layout/src/lib.rs:440-449): collect
  the fragments of boxes whose `node` matches an endpoint container,
  map each boundary to a byte offset in the box's rendered text, slice
  fragments at the boundary, emit one DOMRect each; union for the
  bounding case. Delegates to the existing `scroll_shift`
  viewport-transform discipline (bindings.rs:8774-8843).
- `caretRangeFromPoint(x,y)`: descend the hit-test walk
  (window.rs:462-472) into `fragments`, pick the containing fragment,
  invert x → byte offset by prefix measurement.
- New `bowser_layout` helper: `pub fn fragment_for(node, byte_offset)
  -> Option<(Rect, f32 baseline)>` plus a prefix-advance measure —
  text shaping/advance is a `FontMetrics` call
  (`FontMetrics::advance`, crates/bowser_layout/src/lib.rs:604-614;
  the family-id interning that keys it at lib.rs:565-603), so the
  measure is O(prefix) against cached faces. Also upgrade
  `getClientRects` itself from one border-box rect to
  per-fragment rects while there — the infrastructure is shared and
  the gap is already on the books (bindings.rs:8795).

**LOC estimate: ~900–1,300** (layout helper ~250 incl. tests;
bindings_range rect natives ~350; caretFromPoint ~200; wiring/test
fixtures ~200) — *after* the offset-mapping risk is resolved by
scoping (§3 item 1). The mapping edge cases (text-transform length
morphs, white-space collapse across fragments, bidi) are where this
estimator is most likely to be low; budget 1.5x if bidi/`text-transform`
must be honest rather than divergence-documented.
**Unlocks (upstream WPT):** `selection/selection-get-client-rects.html`,
`selection/caret-position*.html`, `selection/selection-extend.html`
(rects-asserting parts), and reftest-level `::selection` painting prep
(incremental; the paint-side highlight ellipsis is out of scope here).

## 6. Cross-cutting concerns

### 6.1 Mutation resiliency and the observer unwind

Phase 1's live-range fixups must land at the same choke points the
mutation-observer module already claims (mutation_observer.rs:10-15:
`append_child`/`insert_before`/`remove_child`, attribute setters, text
setters). Wiring *either* subsystem first creates a second pass over the
same five functions; wiring both in one change is one review of the same
diff. The observer `notify_*` hooks are currently dead code fed only by
tests (bindings_mutation_obs.rs:1223-1226 test comment says exactly
this). Recommendation: phase 1's registry lands *with* the notify wiring
for observers as an optional stretch, or explicitly sequenced as
"phase 1 = Range math + resiliency; observer wiring remains its own
island" — the important thing is that the churn in lib.rs happens once.

### 6.2 Ownership: who owns the selection?

`bowser_dom` knows the tree; `bowser_app` knows focus and hit-testing;
`bowser_js` knows the realm. The spec's Selection is *per document*,
and its API is shaped by the focus system. Mirroring the repo's own
lesson from `n_element_focus` ("real focus movement is NOT a bindings-only
job — ... a bridge needs design first", bindings.rs:9290-9293), Selection
state should live in the app/window layer next to
`focused: Option<NodeId>` (window.rs:327-328), with the bindings reading
and mutating it through a small bridge — *not* as JS-heap-side state
that would desync from focus and hit-testing.

### 6.3 Offset-domain policy (write it down once)

One module (phase 1) should own the UTF-16 ↔ byte-offset conversion and
the *rendered*-offset mapping policy used by later phases, mirroring
`wtf8.rs`'s unit/byte discipline (wtf8.rs:160-200). Every later surface
(rects, caretFromPoint, input selection) then states its offset domain by
reference, instead of each re-deciding.

### 6.4 Test debt

No Selection/Range WPT expectations exist in any catalog
(crates/bowser_wpt/metadata/ has only CSS ini files; dom.ini exists only
as a wpt-triage *fixture*). First runs will be all-NEWF under
tools/wpt-triage.py:22; plan a triage pass per phase, not one at the
end. Also: the WPT checkout itself is absent machine-wide (§4.2) — phase
1 needs no checkout, phases 2-4 do.

## 7. Recommendation

Do phase 1 now (pure `bowser_dom`, zero rendering deps, high-value unit
tests, uses only existing primitives plus `split_text`,
tree-order comparator, and a per-document range registry). It carries
the mutation-resiliency contract that makes every later phase's objects
not lie after mutation. Phase 2 (bindings island) is the wave-88 pattern
on repeat. Phase 3's form-control *value* model is a hidden extra surface
worth its own island before its selection props (the value model also
serves checkValidity-adjacent follow-ups the forms island targets).
Phase 4 last, with the offset-domain divergences pinned in module docs.

## 8. Biggest design risk

**Offset domains.** The DOM exposes ranges in UTF-16 code units; the
rendering pipeline addresses text in *collapsed, text-transformed* bytes
(`LayoutBox::text`, bowser_layout/src/lib.rs:511-515; fragments index
bytes into it, lib.rs:448); the DOM stores raw UTF-8 (`Arc<str>`,
bowser_dom lib.rs:174). The exact tests that would first exercise a
Range (`dom/ranges/`, `selection/`) will pass with consistent UTF-16
handling in phases 1-3 without ever exposing the collapse/transform
mapping — then phase 4 has to square the three domains at the same time
as bidi and text-transform length changes, which is where
plausible-looking implementations fail. The plan's answer is scoping,
not solving: restrict phase 4's honest-mapping guarantee to text whose
rendered form has the same UTF-16 length as its raw form (no
`text-transform`, monotone white-space collapse), and divergence-
document the rest — the divergence-documenting policy the
house style already uses elsewhere (the forms island's email/pattern
subsets are the in-family precedent).
