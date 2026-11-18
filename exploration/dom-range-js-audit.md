# Range / Selection JS surface audit — divergences and gaps

Scope: `crates/bowser_js/src/bindings_range.rs` (2230 lines, 29 `#[test]`) and
`crates/bowser_dom/src/range.rs` (2762 lines, 66 `#[test]`), at `develop`
with the wave-90 `Range`/`Selection` landing in place.

**Docs-only.** No source edits, no commits. Every claim carries `file:line`
evidence. Where browser behaviour matters, the reference is a live Chromium
probe (recorded inline as "Chrome:"), not recollection — the probes are the
source of every `WebIDL` arity / error-name / identity claim below.

Grep recipe used for the "ABSENT" rows (fixed-string, case-sensitive method
names, island file only):

```
grep -n '"<method>"' crates/bowser_js/src/bindings_range.rs   # 0 = not installed
```

## 0. Executive summary

The landed surface is a genuine `Range` implementation: 20 `Range.prototype`
members plus 7 accessors (the spec's IDL has 24 methods), `document.createRange`, `new Range()`, the four
`START_TO_*` constants, and a single-range `Selection`. The DOM core
(`bowser_dom::range`) underneath it is the stronger half — 66 tests, real
spec algorithms, UTF-16 offset handling, `capture_span`/`apply_span` shape
mirroring, hierarchy validation. Nothing here needs replacing.

Three things are wrong at a level a page can observe and that no test
currently catches:

1. **`surroundContents` leaves the range on the wrong boundaries.** The DOM
   core ends with `select_node_contents(new_parent)`
   (`range.rs:1569`); the spec (and Chrome) ends with
   `selectNode(newParent)`. Chrome on `"hello world"` selecting `1..4` then
   wrapping yields `startContainer=BODY, startOffset=1, endOffset=2`; the
   core yields `startContainer=EM, 0..<stale>`. The island's own test pins
   the wrong shape and calls it a divergence (comment at
   `bindings_range.rs:1840`, assertion `endOffset === 1` at `:1844`).
2. **`insertNode` does not move the end boundary.** Chrome over `"abcdef"`
   with a range `2..4` then `insertNode(<span>)` gives
   `start=(text "ab", 2)`, `end=(text "cdef", 2)` — different containers,
   still selecting `"cd"`. `range.rs:1499` performs the split and the
   insertion and returns without touching `self.end`, which then points at
   an offset past its container's new length, so the *next* `validate()` on
   that range fails `IndexSizeError`. That is a self-inflicted broken range.
3. **`Selection` is a one-range, no-live-view stub** whose several
   "documented divergences" are not divergences at all but missing spec
   steps (anchor/range liveness, `NotFoundError`, `InvalidStateError`
   guards), and whose 11 spec members are absent (6 methods, 5 accessors).

Everything else below is ranked so that the cheap, high-value, low-risk
work comes first.

## 1. What is installed today

`Range.prototype` (`bindings_range.rs:1294-1328`) — 20 methods +
7 accessors:

| Kind | Members |
|------|---------|
| setters | `setStart`, `setEnd`, `setStartBefore`, `setStartAfter`, `setEndBefore`, `setEndAfter`, `collapse`, `selectNode`, `selectNodeContents` |
| content | `deleteContents`, `extractContents`, `cloneContents`, `insertNode`, `surroundContents` |
| other | `compareBoundaryPoints`, `cloneRange`, `toString`, `isPointInRange`, `intersectsNode`, `detach` |
| getters | `startContainer`, `endContainer`, `startOffset`, `endOffset`, `commonAncestorContainer`, `collapsed`, `detached` (bowser extension) |
| constants | `START_TO_START`, `START_TO_END`, `END_TO_END`, `END_TO_START` on both ctor and prototype (`:1387-1395`) |

`Selection.prototype` (`:1341-1362`) — 11 methods + 7 accessors:
`getRangeAt`, `addRange`, `removeRange`, `removeAllRanges`, `collapse`,
`extend`, `setBaseAndExtent`, `collapseToStart`, `collapseToEnd`,
`selectAllChildren`, `toString`; `rangeCount`, `anchorNode`, `focusNode`,
`anchorOffset`, `focusOffset`, `isCollapsed`, `type`.

Hooks: `document.createRange` (`bindings.rs:5668`), `window.getSelection`
(`bindings.rs:5997`), `install_range` (`bindings.rs:5986`),
`remove_range_context` (`bindings.rs:563`).

## 2. The island's documentation is stale in three places

This matters because the docs are the contract the next agent reads.

**2.1 The "Wiring (orchestrator)" section is obsolete.** `:90-104` lists
four wiring steps as outstanding. All four are in `bindings.rs` today
(`:563`, `:5668`, `:5986`, `:5997`). A reader following the doc would
re-add them.

**2.2 `setBaseAndExtent` is claimed absent but is installed.** `:78` says
"`setBaseAndExtent` is still absent in v1". It is installed at `:1348`
(`("setBaseAndExtent", n_sel_set_base_and_extent)`), implemented at
`:1105-1126`, and tested at `:2192`
(`selection_set_base_and_extent_and_collapse_to_end`).

**2.3 `Selection.type` is claimed omitted but is implemented.** The stray
comment at `:1250` reads "`Selection.type` is omitted in v1 (no focus
events to derive it from)". `n_sel_type_get` is at `:1209`, installed at
`:1361`, and asserted at `:2182`/`:2205` (expects `"Range"` then
`"Caret"`). The comment is a leftover from an earlier draft and sits
directly above the installation block, so it is actively misleading.

**Fix (rank 1 in §7):** delete `:1250`, rewrite `:73-78`, replace `:90-104`
with the actual call sites. Zero behaviour change, zero risk, and it stops
the next reader from re-doing landed work.

## 3. Missing `Range` members

Method-name grep against `bindings_range.rs`: the four missing IDL methods
below (`comparePoint`, `createContextualFragment`, `getBoundingClientRect`,
`getClientRects`) all return 0 hits, as does the Chrome-only `expand`
(§3.4). §3.5 is not a missing member but a wrong property attribute.

### 3.1 `comparePoint(node, offset)` — ABSENT, and nearly free

Chrome: `comparePoint` is on `Range.prototype`. On a range `1..4` over
`"hello world"`: `comparePoint(t, 0) === -1`, `comparePoint(t, 2) === 0`,
`comparePoint(t, 4) === 0`, and `comparePoint(t, 99)` throws
`IndexSizeError`.

The DOM core **already implements exactly this**:
`DomRange::compare_point` at `range.rs:828-858`, returning
`Result<Ordering, RangeError>` with the same three validation steps
(foreign → `WrongDocumentError`, doctype → `InvalidNodeTypeError`,
offset past length → `IndexSizeError`, elsewhere → `WrongDocumentError`)
and `Ordering::{Less,Equal,Greater}`. `isPointInRange` is already built on
it (`range.rs:863-866`), and the island calls that (`:778-789`).

So the entire fix is a native wrapping an existing function plus a
name-mapping to `-1/0/1` — the same shape as
`n_compare_boundary_points` (`:631-660`), which the island **already
implements** and which already maps `Ordering` to the JS integer at
`:655-659`. `compare_point` is not currently called from the island
(grep: 0 hits in `bindings_range.rs`), so this is pure addition.

Notes for whoever lands it: the spec validates `offset` against the node
length *before* it checks the range, and answers `IndexSizeError` (not
`false`) for an out-of-range offset — `compare_point` does exactly that,
unlike `is_point_in_range` which deliberately swallows errors
(`range.rs:860-866`). Do not route `comparePoint` through
`is_point_in_range`; the error behaviour is the whole difference.

### 3.2 `createContextualFragment(html)` — ABSENT, medium

Chrome: `rr.createContextualFragment('<b>x</b>')` yields a fragment with
one element child. Spec steps: if the range's start container is a `Text`/
`Comment`/`PI`, let `node` be its parent; take `node`'s local name and
namespace; throw `NotSupportedError` for an XML document; otherwise parse
`html` as a fragment with `node` as the context element.

The substrate exists. `bowser_html::tree::parse_fragment(html, context)`
(`bowser_html/src/tree.rs:579`) takes exactly a context `Element`, and
`bowser_js` already depends on `bowser_html` (`crates/bowser_js/Cargo.toml`,
`bowser_html` entry). The `bowser_dom` side already builds the transient
context `Element` this needs from live `ElementData` — the fragment-parser
precedent is `crates/bowser_dom/src/lib.rs:1819-1827`, which constructs
`HtmlElement { tag, ns, attrs, children: vec![], template_contents: None,
shadow_root: None, loc: None }` from arena data.

Work required: (a) resolve the start container's `(tag, ns, attrs)` from
the arena into that shape; (b) call `parse_fragment`; (c) **import** the
resulting `bowser_html::tree::Node` tree into the `bowser_dom` arena as a
`DocumentFragment` (the dom crate parses through its own sink; a cross-arena
import needs a walker — `bindings_dom_parse.rs` is the existing precedent
for owning a parse result and wrapping it); (d) the `NotSupportedError`-for-
XML path is unreachable in bowser because the engine has no XML parser and
`parse_fragment` is HTML-only (`tree.rs:579`), so that arm should be
documented as inapplicable rather than faked.

The honest scope is "medium": the parse is cheap, the arena import is the
real work, and it is the same import problem `bindings_dom_parse.rs`
already solved once for whole documents.

### 3.3 `getBoundingClientRect()` / `getClientRects()` — ABSENT, high cost

Chrome returns a `DOMRect` (`typeof .width === 'number'`) and a
`DOMRectList` of 1 entry for a text range.

Both are geometry APIs: they need layout boxes mapped back to a range's
text span, which means (a) a `DOMRect` binding, (b) a `DOMRectList` binding,
and (c) range→layout-box mapping across `bowser_layout` and `bowser_paint`.
`getBoundingClientRect` exists 26 times in `bindings.rs` for elements, and
`getClientRects` 16 times, but zero in `bindings_range.rs` — the element
path is not reusable because it starts from an element's border box, and a
range spans a *substring*.

This is the most expensive item in the audit and should not be attempted
before a rect list type exists. Rank last.

### 3.4 `expand(unit)` — ABSENT, low value

Chrome exposes it (`Range.prototype` descriptor `data(w=true)`) but returns
`undefined` for `'word'` on a plain text range in the probe, and the spec
text (`DOM §5`) leaves "expand a range" largely unspecified / optional. Not
worth implementing; note it as a known-absent extension.

### 3.5 `Range` constants are writable — DIVERGENCE (small)

`Property::data` is `writable: true, enumerable: true, configurable: true`
(`value.rs:866-873`), so `def(heap, ctor, "START_TO_START", …)`
(`bindings_range.rs:1393`) produces writable constants. Chrome:
`Range.START_TO_START = 99` leaves the value at `0` ("readonly" in the
probe). Low impact (few pages assign them) but it is a one-line-per-member
change and the same `def` helper is used for both the ctor and the
prototype at `:1394`.

The engine has a private `def_locked_data` (`bindings.rs:6207`) for exactly
this non-writable case; it is `fn`, not `pub(crate)`, so the island's local
`def` (`:259-261`) needs a locked sibling. Straightforward.

## 4. Missing `Selection` members

Eleven spec members are absent (grep 0 hits each) — six methods
(`setPosition`, `empty`, `deleteFromDocument`, `containsNode`, `modify`,
`getComposedRanges`) and five accessors (`baseNode`, `baseOffset`,
`extentNode`, `extentOffset`, `direction`).

Chrome's `Selection.prototype` own-property list from the probe (29 names)
is the authoritative target: `addRange, anchorNode, anchorOffset, baseNode,
baseOffset, collapse, collapseToEnd, collapseToStart, constructor,
containsNode, deleteFromDocument, direction, empty, extend, extentNode,
extentOffset, focusNode, focusOffset, getComposedRanges, getRangeAt,
isCollapsed, modify, rangeCount, removeAllRanges, removeRange,
selectAllChildren, setBaseAndExtent, setPosition, toString, type`.
Bowser has 18 of Chrome's 30 own properties; the 12 absent ones are
`constructor`, `baseNode`, `baseOffset`, `extentNode`, `extentOffset`,
`containsNode`, `deleteFromDocument`, `direction`, `empty`,
`getComposedRanges`, `modify`, `setPosition`.

### 4.1 `empty()` — ABSENT, trivial

Chrome: `s.empty()` returns `undefined` and leaves `rangeCount === 0`. It
is exactly `removeAllRanges` under a second name (Chrome aliases them; the
spec has `empty()` as a Chrome extension). One native that calls
`n_sel_remove_all`'s body, one prototype slot. **Cheapest item in the
audit.**

### 4.2 `setPosition(node, offset)` — ABSENT, trivial

Chrome: with no ranges, `s.setPosition(t, 2)` leaves `rangeCount === 1`,
`type === "Caret"`, `anchorOffset === 2`. Spec: collapse to `(node,
offset)` when `node` is non-null; throw `IndexSizeError` when the offset is
past the length; no-op for a null node.

The island's `n_sel_collapse` (`:948-964`) already does the collapse, and
`valid_point` (`:1030-1038`) already validates a point by cloning a range
and trying `set_start`. `setPosition` is `collapse` plus a null guard plus
the "create a caret when there is no selection" branch — Chrome creates
one, and bowser's `seed_selection` (`:223-237`) already provides that
machinery (used by `extend`/`selectAllChildren`). Small.

### 4.3 `containsNode(node, allowPartial)` — ABSENT, cheap

Chrome: `true` for the fully-contained text node, `false` for
`containsNode(body, false)` on a partial. Spec: `false` for a doctype,
otherwise compare the node's start/end shorthands against the range
boundaries with `allowPartial` selecting strict vs. inclusive.

`is_fully_contained` in the DOM core (`range.rs:1052-1060`) is the exact
predicate for the `allowPartial === false` arm, and `intersects_node`
(`range.rs:881-916`) is a close relative for the partial arm. This is a
Rust-side addition of one predicate plus a native.

### 4.4 `deleteFromDocument()` — ABSENT, cheap

Chrome: `aef` from `"abcdef"` with `1..4` selected; `rangeCount` stays
`1` afterwards (the selection is not cleared). Spec is literally
"`deleteContents()` on the selection's range" — `DomRange::delete_contents`
is `range.rs:1429`. Small; the only subtlety is Chrome keeping the
selection alive and collapsed, matching `deleteContents`' collapse rule.

### 4.5 `direction` (accessor) — ABSENT, trivial once anchor/focus exist

Chrome: `"forward"`, `"backward"`, `"none"` (probe: forward for a
forward `addRange`, backward after a backwards `setBaseAndExtent`, none
with no ranges).

The island **already stores exactly the state needed**:
`sel_anchor`/`sel_focus` (`:153-154`), read by
`selection_boundaries` (`:203-209`), and `set_selection_points` (`:1063-1079`)
already preserves backwards order (that is the whole point of the pair —
`:151-153`, and the test at `:2167` pins it). `direction` is a comparison
of the two points: `compare_boundary_points(a, f)` →
`Greater` = backward, else forward, `None` when there is no selection.
`getRangeAt(0)`-normalised reads cannot lose this because the pair is
stored separately. **Three lines.**

### 4.6 `baseNode`/`baseOffset`/`extentNode`/`extentOffset` (accessors) — ABSENT, trivial

Chrome: aliases of `anchorNode`/`anchorOffset`/`extentNode`… on the probe
both `baseNode` and `extentNode` answered `#text`. In the DOM spec `base`
is `anchor` and `extent` is `focus`; Chrome exposes both spellings. The
island's `n_sel_anchor_node_get`/`n_sel_focus_node_get`/…offset getters
(`:966-1026`) are already implemented — the four aliases are four more
`def_accessor` entries pointing at the *same* natives. **Zero new logic.**

### 4.7 `modify(alter, direction, granularity)` — ABSENT, high cost

Chrome exposes it; it is a legacy Apple extension whose semantics
(character/word/line/paragraph granularity, direction-locked caret motion)
need text-segmentation and line-box knowledge this engine does not have.
Not worth it; document as absent.

### 4.8 `getComposedRanges()` — ABSENT, high cost, low value

Manifest-V3-era shadow-DOM API returning `StaticRange`s. Needs a
`StaticRange` type that does not exist. Skip.

## 5. Real behavioural divergences (not documented today)

These are distinct from the "documented v1 divergences" in the module
header (`:44-78`): the header's list is mostly accurate, but these items
are *not* on it, and two of them are outright bugs rather than choices.

### 5.1 `surroundContents` re-spans with `selectNodeContents` — WRONG

`DomRange::surround_contents` ends with

```rust
let _ = parent;
self.select_node_contents(doc, new_parent)   // range.rs:1568-1569
```

The spec's last step is `selectNode(newParent)`. Chrome vs. core on
`"hello world"`, range `1..4`, `surroundContents(<em>)`:

| | startContainer | startOffset | endContainer | endOffset |
|---|---|---|---|---|
| Chrome | `BODY` | `1` | `BODY` | `2` |
| core | `EM` | `0` | `EM` | `1` |

(Chrome cross-checks the spec by hand: `selectNode(em)` gives
`BODY 1..2`; `selectNodeContents(em)` gives `EM 0..1` — the core matches
the *second*, so it is calling the wrong one.)

The island then pins this as if it were a deliberate divergence
(`bindings_range.rs:1840-1844`, the "DOM-core divergence (documented on
`DomRange::surround_contents`)" asserting `endOffset === 1`). It is not
documented on `surround_contents` — that function's doc comment
(`:1505-1518`) says "On success the range selects `new_parent`'s
contents", so the code and the spec disagree and the test enshrines the
code. Fix: `select_node(doc, new_parent)` — and note that Chrome's
`endOffset === 2` is *not* an off-by-one bug, it is `selectNode`'s
`(parent, index+1)` shape (`range.rs:722-741`).

**One more defect in the same function:** `:1548-1549` read
`container`/`offset` from `self.start` **after** `extract_contents(doc)`
has already collapsed it (`collapse_after_removal`, `:1440-1448`). So the
insertion point used to place `new_parent` is the post-extract boundary,
not the pre-extract one the doc comment describes. In the fully-contained
case that is harmless (the collapsed start still names the right slot),
which is why no test shows it. `let _ = parent;` at `:1568` is dead
scaffolding from an earlier shape and can go with it.

Net for 5.1: one real spec violation (the re-span) plus one latent
boundary bug. The re-span is a two-line fix with browser-verified
expectations; the latent one wants a regression test with a partially
contained element, which the core currently rejects before reaching it
(`InvalidStateError`, `:1521-1530`) and Chrome rejects for the same input —
so it is only reachable via a fully contained child.

### 5.2 `insertNode` never moves the end boundary — BROKEN RANGE

`DomRange::insert_node` (`:1467-1501`) validates, splits the text
container if needed, inserts, and `Ok(())`. It never assigns `self.end`.
Chrome over `"abcdef"`, range `2..4`, `insertNode(<span>)`:

```
startContainer = (text "ab"),   startOffset = 2
endContainer   = (text "cdef"), endOffset   = 2
collapsed = false, text = "cd"
```

Bowser's range keeps `end = (original text node, 4)` while
`split_data_node` truncates that node to `"ab"` (length 2). Every
operation that calls `validate()` (`:505-515`) — `toString`, the content
algorithms, and any `set_start`/`set_end` — then answers
`IndexSizeError` (`offset > node_length`). Plain getters such as
`endOffset` (`bindings_range.rs:486-489`) do not validate and will report
`4` against a two-character node, so the range is *simultaneously*
lying and poisoned. That is worse than a divergence.

The container branch has the same defect in milder form. Chrome, a caret
at `(body, 1)` between two `<p>`s, `insertNode(<span>)`:

```
startContainer = BODY, startOffset = 1
endContainer   = BODY, endOffset   = 2      // [[end]] pushed past the insert
collapsed = false
```

That is the spec's "insert" live-range step: a boundary at or after the
insertion index moves right by one. Bowser leaves `end = (body, 1)`, so
start and end coincide at the slot *before* the inserted node and the
range collapses onto a caret. It does not throw (offset 1 is still ≤ the
new length 3), so this arm fails quietly rather than poisoning the range —
but it is the same missing adjustment.

The core's own test only covers the collapsed **text** case
(`insert_node_into_a_text_container_splits_it`, `:2583-2597`); the
non-collapsed text arm and the container arm are both untested, which is
why this survived landing.

Spec rule, for the fix: the "insert" live-range step sets `end` (when
`end`'s container is the split node and `end.offset > split offset`) to
`(newNode, end.offset - split)` i.e. the tail node. Note this is the same
"insert" algorithm the *live-range fixups* would apply globally
(§5.6) — fixing it inside `insert_node` for its own range is a local
patch, not the general solution, but it is the correct local behaviour.

### 5.3 `getRangeAt()` with a missing argument

Chrome: `TypeError: Failed to execute 'getRangeAt' on 'Selection':
1 argument required, but only 0 present.`

Bowser: `n_sel_get_range_at` (`:898-906`) does
`to_u32_webidl(arg(args, 0))?` and `arg` returns `Value::Undefined` for a
missing argument (`:451-453`); `to_u32_webidl` maps non-finite to `0`
(`:326-333`), so a missing argument silently becomes index `0` and
returns the selected range. On an empty selection it answers
`IndexSizeError`, which *looks* right for the wrong reason.

Same shape everywhere in the island: `setStart()` with no args is
`TypeError` in Chrome (probe) but `setStart(undefined, undefined)` here →
`resolve_node` fails on a non-node, so that one happens to throw. The
general rule "a WebIDL required argument that is missing is a `TypeError`"
is not implemented anywhere in the island. Low impact (pages rarely call
these with no args) but it is a systematic correctness gap, and
`getRangeAt` is the one where it changes the answer instead of the
message.

### 5.4 No `Symbol.toStringTag` on either interface

Chrome: `Object.prototype.toString.call(range) === "[object Range]"`,
`… (selection) === "[object Selection]"`. Grep: `toStringTag` has 0 hits
in `bindings_range.rs`, so both answer `"[object Object]"`.

Other islands already do this (`bindings_xml.rs:83`,
`bindings_collection*`), so there is a house helper to copy. Trivial and
visible to any feature-detection code.

### 5.5 No `Range`/`Selection` `constructor`/global wiring

`Selection` has no constructor of its own — the prototype is rooted
through a hidden global slot (`:1258`, `def(heap, global,
SELECTION_PROTO_KEY, …)` at `:1398`). Chrome has a `Selection` **global**
(a legal constructor that throws `Illegal constructor` when called) and
`selection instanceof Selection` works. Bowser: `typeof Selection` is
`"undefined"`, so `instanceof Selection` throws a `TypeError` (right-hand
side is not callable) — the failure is loud rather than silent, which is
at least honest.

`Selection.prototype` also carries no `constructor` of its own:
`install_proto` (`:1260-1283`) links it to `Object.prototype` (`:1268-1270`)
and sets no `constructor`, so `selection.constructor === Object`. Chrome
answers `Selection`. `Range.prototype`'s `constructor` *is* set (`:1384`),
so `Range` is the fine half of this pair.

`bindings_custom_el.rs` has the precedented pattern for an
illegal-constructor interface (`CustomElementRegistry`).

### 5.6 No live-range fixups (documented) — but note what it breaks

The core documents this (`range.rs:58-65`), pointing at
`exploration/selection-range-scoping.md` §6.1, and the island repeats it
(`bindings_range.rs:60-63`). The consequence is that a range whose
container shrinks fails `validate()` → `IndexSizeError` on the next call,
where Chrome adjusts silently. §5.2 is one instance of this class that is
*self-inflicted* (bowser breaks its own range during its own operation);
the general case needs the mutation choke-point hooks from the scoping doc.

### 5.7 `Selection` identity: a fresh object per `getSelection()`

`n_get_selection` (`:855-865`) calls `mint_selection` (`:834-849`), which
allocates a new ordinary object every call. Chrome:
`window.getSelection() === window.getSelection()` is `true`.

The island's test `selection_views_share_the_store` (`:2073-2089`) pins
the shared *store* rather than the shared *identity*, so the divergence is
deliberate — but it is observable (`s1.addRange(r); s1.rangeCount` vs.
`s2.rangeCount` both being 1 is fine, but code doing
`el.onselectionchange`-style identity checks is not). Cheap to fix: cache
the selection wrapper on the global (one hidden slot, the
`SUBTLE_CACHE_KEY` pattern at `bindings_crypto.rs:149`).

### 5.8 No `document.getSelection`

Chrome: `typeof document.getSelection === "function"` (it is an alias of
`window.getSelection`). Bowser defines `getSelection` only on the global
(`bindings.rs:5997`). One `def_native` on `doc_obj`, next to
`createRange` (`bindings.rs:5668`).

## 6. `Selection` store semantics that differ from Chrome

These are all consequences of the single-range store (`:149-154`,
`:46-50`) and are partly documented; the guards are what is missing.

| Case | Chrome | Bowser | Evidence |
|---|---|---|---|
| `collapse(node, off)` with **no** ranges | creates a caret (`rangeCount` 0→1, `type` `"Caret"`) | silent no-op | `:948-951` returns early; documented at `:51-53` |
| `removeRange(unrelatedRange)` | `NotFoundError` | silent no-op | `:922-934` (only clears when `h.selected == Some(handle)`) |
| `collapseToStart()`/`collapseToEnd()` with no ranges | `InvalidStateError` | silent no-op | `:1136-1141` |
| `extend()` with no ranges | `InvalidStateError` | **creates** a selection | `:1094`, `:1077` → `seed_selection` |
| `addRange(foreignDocumentRange)` | silently ignored (`rangeCount` stays 0) | `WrongDocumentError` thrown | `:913-915` |
| `addRange` twice | appends (2 ranges) | replaces (1 range) | `:918` `h.selected = Some(handle)` |
| mutate `getRangeAt(0).setStart(…)` | selection follows (live range) | store unchanged until re-framed | documented `:73-77` |

The `collapse`-creates-a-caret row is the one worth fixing: it is the
common programmatic-selection idiom (`sel.collapse(node, 0)` on a fresh
page), and bowser silently does nothing, which is the worst possible
failure mode. `seed_selection` already exists.

The `addRange` rows are the store's real limitation and should stay
documented until a multi-range store lands; but `extend`-creates vs.
`InvalidStateError` is inconsistent with `collapseToStart`'s guard
*within the same module*, so at minimum the two should agree.

## 7. Fixes ranked by implementability

"Cost" is the change surface in `bindings_range.rs` / `range.rs` only; no
item needs a new crate or a new dependency. "Risk" is the chance of
perturbing something already green (the island has 29 tests, the core 66).

### Tier A — do these first (tiny, no new concepts, fix an observable bug)

| # | Fix | Cost | Risk | Why |
|---|---|---|---|---|
| A1 | Delete the stale `Selection.type` comment (`:1250`) and correct the "Wiring" block (`:90-104`) and the `setBaseAndExtent` claim (`:78`) | ~10 lines, docs | none | Misleads the next agent into re-adding landed wiring. |
| A2 | `surroundContents` → `select_node` instead of `select_node_contents` (`range.rs:1569`), and update the island test (`bindings_range.rs:1840-1844`) + the core's doc | 2 lines + test | low | Real spec violation, observable boundaries (§5.1). |
| A3 | `insertNode` sets `self.end` into the tail node (`range.rs:1499` area) | ~8 lines + 1 test | low | Otherwise bowser hands back a range that throws on next use (§5.2). |
| A4 | `Symbol.toStringTag` on both prototypes | ~10 lines | none | `[object Range]` — visible to detection code (§5.4). |
| A5 | `Selection.empty()` | ~6 lines | none | Body is `n_sel_remove_all`; Chrome alias (§4.1). |
| A6 | `baseNode`/`baseOffset`/`extentNode`/`extentOffset` aliases | 4 `def_accessor` entries | none | Same natives, zero new logic (§4.6). |
| A7 | `Selection.direction` | ~8 lines | none | Anchor/focus pair already stored (`:153-154`) (§4.5). |
| A8 | `comparePoint` | ~20 lines | none | `DomRange::compare_point` already exists (`range.rs:828`); mirror `n_compare_boundary_points`' mapping (§3.1). |
| A9 | `document.getSelection` | 1 `def_native` in `bindings.rs` | none | Chrome alias (§5.8). |
| A10 | `Selection.setPosition` | ~15 lines | low | `collapse` + null guard + `seed_selection` (§4.2). |
| A11 | `Selection.deleteFromDocument` | ~15 lines | low | `DomRange::delete_contents` (`range.rs:1429`) (§4.4). |
| A12 | `Selection.containsNode` | ~25 lines | low | `is_fully_contained` (`range.rs:1052`) + `intersects_node` (§4.3). |

Tier A is roughly one focused session and takes the surface from "Range
complete, Selection stub" to "Selection complete except the four
long-tail members". A2/A3 are the only ones that change existing
behaviour, and both have a browser-verified target.

### Tier B — cheap but touch cross-cutting state

| # | Fix | Cost | Risk | Why |
|---|---|---|---|---|
| B1 | `Selection.collapse` with no ranges creates a caret | ~10 lines | low | `seed_selection` exists; the common idiom currently no-ops (§6). |
| B2 | `collapseToStart`/`collapseToEnd`/`extend` agree on the empty-selection guard | ~15 lines | low | The module is currently self-inconsistent (§6). |
| B3 | `getRangeAt` requires its argument (WebIDL arity) | ~10 lines | low | Changes an answer, not just a message (§5.3). |
| B4 | `Selection` global + `constructor` on both prototypes | ~30 lines | low | `instanceof`/`constructor` work; `bindings_custom_el` precedent (§5.5). |
| B5 | Cache the `Selection` wrapper on the global | ~15 lines | low | Restores `getSelection() === getSelection()` (§5.7). |
| B6 | Locked `Range` constants | ~15 lines | low | Needs a locked-`def` sibling of `:259` (§3.5). |
| B7 | `addRange` silently ignores a foreign-document range | ~8 lines | low | Chrome does not throw (§6). |

### Tier C — real work, needs a design decision

| # | Fix | Cost | Risk | Why |
|---|---|---|---|---|
| C1 | `createContextualFragment` | ~150 lines | medium | Needs a `bowser_html`→`bowser_dom` arena import for the parsed fragment (§3.2). |
| C2 | Multi-range `Selection` store | ~250 lines | medium | Fixes `addRange` append, `rangeCount > 1`, `removeRange`/`NotFoundError`; touches every selection native (§6). |
| C3 | Live-range fixups (the "insert"/"remove" boundary updates) | ~300 lines across `bowser_dom` | medium-high | The general form of §5.2; shares splice sites with the MutationObserver hooks (`range.rs:58-65`). |
| C4 | `getBoundingClientRect`/`getClientRects` | large | high | Needs `DOMRect`/`DOMRectList` and range→box mapping (§3.3). |

### Tier D — do not implement

`Range.expand` (§3.4), `Selection.modify` (§4.7),
`Selection.getComposedRanges` (§4.8): legacy/underspecified, or dependent
on types (line boxes, `StaticRange`) the engine does not have. Document
them as absent and move on.

## 8. Suggested sequence

1. **A1 alone**, as a docs commit — it unblocks any agent that reads the
   module header next.
2. **A2 + A3 together** with the browser-verified expectations from §5.1
   and §5.2, plus a core test each. They are the only correctness bugs
   here that produce a *wrong* answer (A3 produces a poisoned range).
3. **A4-A12 in one "Selection completion" change** — all additive, none
   touching the existing store shape.
4. **B1-B7** as a second pass, once the store's single-range semantics
   have been re-read against §6.
5. **C1 and C2** only with a design note; C3 belongs with the
   MutationObserver hook work; C4 needs a `DOMRect` prerequisite.

## 9. Verification recipe

The island's fixtures are already the right shape for the Tier A/B tests:
`setup(html)` (`:1446`) builds a page VM through `install_page_web_apis`,
`bind_a_and_text` (`:1564`) binds `el`/`t`, and `eval_str`/`eval_int`
(`:1478`/`:1492`) read results back. New tests should follow
`selection_set_base_and_extent_and_collapse_to_end` (`:2192`) and
`surround_contents_wraps_the_slice` (`:1822`).

Gates (per `AGENTS.md`, and the commands the other islands use):

```
cargo fmt --all -- --check
cargo clippy -p bowser_js --lib --tests -- -D warnings
cargo test -p bowser_js --lib bindings_range -- --test-threads=1
cargo test -p bowser_dom --lib range -- --test-threads=1
```

`bowser_js`'s full `--lib` suite carries the known
`vm::tests::str_append_bench_100k` load flake; `--skip` it when the box is
busy rather than chasing it.

## 10. Summary table

| Area | Verdict |
|---|---|
| `Range` methods | 20/24 installed. Missing: `comparePoint`, `createContextualFragment`, `getBoundingClientRect`, `getClientRects`. (`expand` is a Chrome extra, not in the IDL.) |
| `Range` accessors | 6/6 + 1 bowser extension (`detached`). |
| `Range` correctness | 2 real bugs: `surroundContents` boundary (§5.1), `insertNode` end boundary (§5.2). |
| `Selection` methods | 11/17 installed. Missing: `setPosition`, `empty`, `deleteFromDocument`, `containsNode`, `modify`, `getComposedRanges`. |
| `Selection` accessors | 7/12 installed. Missing: `baseNode`, `baseOffset`, `extentNode`, `extentOffset`, `direction`. |
| `Selection` semantics | Single-range store; 5 guard/behaviour differences from Chrome (§6). |
| Interface plumbing | No `toStringTag`; no `Selection` global; `Selection.prototype.constructor` inherits from `Object`; wrapper identity not stable. |
| DOM core | Strong: 66 tests, spec-shaped algorithms, correct validation. Holds the two correctness bugs above. |
| Documentation | 3 stale claims in the island header (§2). |
