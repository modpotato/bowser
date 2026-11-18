# CSS nesting, `@scope`, `:has()`, and cascade layers — engine audit

**Docs-only. No source edits, no commits.** Written against the
`task-ba723a88` worktree, `develop` at `a907eaf`. `git status` at writing
time shows only the long-standing untracked `.playwright-mcp/` and
`crates/bowser_js/src/bindings_dataview.rs` — nothing in this document
depends on uncommitted work.

Scope: `crates/bowser_css` (parser, selector, matcher, cascade) plus the
two surfaces that can observe these features from a page — the JS
`CSS.supports` / `querySelector` shims in `crates/bowser_js/src/bindings.rs`
and the stylesheet loader in `crates/bowser_app/src/loader.rs`.

## 0. Method, and one caveat about "WPT coverage"

Every claim below is grounded two ways:

1. **Code reading** with `file:line` citations, and
2. **Empirical probing** — a throwaway binary outside the repo
   (`/home/fare/fare/tmp/nestprobe`) that depends on the crate by path and
   calls `bowser_css::parse_stylesheet` / `parse_selector_list` directly.
   Probe output is quoted verbatim as `→` result lines. This matters: for
   nesting, reading the parser alone suggests "nested rules are ignored",
   and the probe shows the truth is worse (see §1.2).

**Caveat on the ranking in §6:** there is no WPT checkout on this machine.
Verified: `find / -maxdepth 6 -type d -name css-nesting` finds nothing, the
only `MANIFEST.json` under `/home/fare` is
`/home/fare/fare/Charon/reference_logs/MANIFEST.json` (unrelated), and
`crates/bowser_wpt/metadata/` carries only three catalogs — `CSS2.ini` (29
entries), `css-position.ini` (36), `css-tables.ini` (18) — with zero
`@layer` / `@scope` / nesting references. So nothing here has ever been
measured against WPT, and the "estimated test count" column in §6 is from
my knowledge of the WPT tree layout, **not** a measurement. Treat those
numbers as ordering hints, not data. `crates/bowser_wpt/docs/fetch-wpt.md:20-24`
requires pinning the WPT revision with any run; no such baseline exists.

Baseline size of the subsystem: `crates/bowser_css/src/` is 54,328 lines
across 11 files (`cascade.rs` 26,111; `value.rs` 9,621; `parse.rs` 6,730;
`matching.rs` 4,981; `token.rs` 2,406; `selector.rs` 2,362), with **672
`#[test]` in-src** plus 25 integration tests in `crates/bowser_css/tests/`.
Test weight is heavily cascade-side (`cascade.rs` alone has 327).

## 1. CSS Nesting (`&`) — absent, and it corrupts the enclosing rule

### 1.1 Verdict

No nesting support at any layer: not the `&` selector token, not nested
qualified rules, not nested declarations-after-rule ordering.

| Piece | State | Evidence |
| --- | --- | --- |
| `&` as a selector | **rejected** | `selector.rs:778-806` — `parse_compound` has no `Delim('&')` arm; probe → `"&"` ⇒ `Err("unexpected token in selector")` |
| `&.a`, `.a &`, `& > .b` | **rejected** | same arm; probe → all four forms error identically |
| Nested qualified rule | **not parsed; partially mis-parsed** | `parse.rs:672-694` (see §1.2) |
| `@nest` | **dropped cleanly** | `parse.rs:685` → `skip_at_rule_in_block`; probe → `.a { @nest & > .b { color: red } }` ⇒ one rule, no declarations |
| Implicit nesting (`article { p { … } }` without `&`) | **not parsed** | same arm as nested qualified rule |
| Nested declarations after a rule (CSS Nesting's "declarations after nested rules" ordering) | **impossible** | the nested `}` terminates the parent block (§1.2) |

The `&` token itself is produced correctly by the tokenizer — `&` falls
through to `Token::Delim(c)` in the catch-all at `token.rs:661-665` — the
loss is purely in the selector parser's `parse_compound` match
(`selector.rs:565-676`), which enumerates `Ident`, `Delim('*')`,
`Delim('|')`, `Hash`, `Delim('.')`, `LBracket`, `Colon` and errors on
everything else. So adding `&` is a *parser-surface* addition, not a
tokenizer change.

### 1.2 The real finding: nesting silently leaks declarations to the parent

This is the important part, and it is not visible from a code skim. Compare
what a reader expects (nested rules ignored) with what happens:

```
.a { color: red; .b { padding: 1px; margin: 2px } }
→ 1 rule: .a => [color, margin-top, margin-right, margin-bottom, margin-left]
```

The nested rule's `margin` became **`.a`'s own margin**. Mechanism, exactly:

1. `parse_declaration_block` (`parse.rs:672-694`) dispatches on the first
   token of each declaration slot. `.b` begins with `Token::Delim('.')`,
   which matches no arm, so it falls to the catch-all
   `_ => self.skip_to_decl_end()` at `parse.rs:691`.
2. `skip_to_decl_end` (`parse.rs:697-711`) is **brace-blind**: it stops at
   the first `Semicolon` (consuming it, `parse.rs:701-704`) or the first
   `RBrace` (leaving it, `parse.rs:705`). It does not track `LBrace`, so
   the nested block's opening brace is just another token to skip past.
3. Having consumed up to and including the `;` that terminated the nested
   `padding`, the parser resumes **inside the nested block**. `margin: 2px`
   now looks like an ordinary declaration and is parsed into the parent
   rule's declaration list.
4. The nested `}` then closes the *parent* block (`parse.rs:678-681`).

Two observable failure modes follow, both confirmed by probe:

- **Leak** — nested block with ≥2 declarations: every declaration after its
  first `;` is attributed to the parent selector.
  `.a { color: red; .b { padding: 1px; margin: 2px } }` ⇒ `.a` gets `margin-*`.
- **Truncation** — parent declarations written after a nested block are
  lost, because the nested `}` ended the parent early.
  `.a { .b { color: blue; } color: red }` ⇒ `.a` has **no** declarations at
  all (`color: red` never read).

Single-declaration nested blocks happen to do nothing visible
(`.a { .b { color: blue } }` ⇒ `.a` with no declarations), which is why
this has not been noticed: the simplest test case is also the only benign
one.

Note the contrast with at-rules: `@media`/`@supports`/`@nest` nested in a
declaration block go through `skip_at_rule_in_block` → `skip_at_prelude_and_block`
(`parse.rs:610-637`), which **is** brace-balanced. So
`.a { @media (min-width:1px) { color: red } color: blue }` skips the media
block correctly and yields `.a { color: blue }` — wrong, but wrong in a
contained way. Only the *property-path* fallback is unsafe. A five-line fix
(making `skip_to_decl_end` stop before `LBrace`, or routing it through the
balanced skipper) would convert the leak into a clean drop; it would not add
nesting.

### 1.3 What nesting would actually require

- `&` in `parse_compound`, and a "nesting parent selector" concept threaded
  through `Selector` (`selector.rs:16` — the struct is `{ compounds,
  combinators }` with no parent link).
- A rule-tree rather than a rule list: `Stylesheet` (`parse.rs:19-21`) holds
  a flat `Vec<Rule>`, and `Rule` (`parse.rs:125-134`) has exactly four
  fields — `selectors`, `declarations`, `order`, `media`. Nested rules need
  either flattening at parse time (`&` → parent selector substitution) or a
  real tree.
- Nesting-aware specificity (`&` contributes the parent selector's
  specificity, and `:is()`-folding semantics): `specificity` at
  `selector.rs:395-401` iterates compounds only.
- Relative-selector parsing for nested rules placed after declarations.
- The `parse_declaration_block` fallback must become rules-aware:
  block-vs-declaration disambiguation is spec'd as up-to-`;` lookahead,
  and today that path is the leak above.

Flatten-at-parse is by far the cheaper route here and is what the flat
`Vec<Rule>` + `Rule.order` design invites: substitute `&` with the parent
selector list and renumber `order`. It sidesteps the cascade entirely.
## 2. `@scope` — completely absent, and `:scope` is missing for a different reason

### 2.1 Verdict

`@scope` has no existence anywhere in the engine.

| Piece | State | Evidence |
| --- | --- | --- |
| `@scope` at-rule | **skipped whole** | `parse.rs:487-490` — the `else` arm routes every non-`media`/non-`font-face` at-rule to `skip_at_prelude_and_block`; probe → `@scope (.card) to (.content) { img { color: red } }` ⇒ **0 rules** |
| Scope root / scope limit | **absent** — nothing to carry them | `Rule` has no scope field (`parse.rs:125-134`) |
| `:scope` pseudo-class in a stylesheet | **rejected** | `selector.rs:782-806` (non-functional) and `:851` (functional) enumerate names; probe → `":scope"` ⇒ `Err("unknown pseudo-class ':scope'")` |
| `:scope` in `Element.querySelector` | **works, separately** | `bindings.rs:14407-14478` (see §2.2) |
| `:scope` in `document.querySelector` | **rejected by design** | documented at `bindings.rs:14416-14420` |

`@scope` is silent, not noisy: the block is brace-balanced and dropped, so
`@scope (...) { ... } .b { color: blue }` leaves `.b` intact. Nothing
leaks — probe confirms `rules()` still returns the following rule. This is
the one feature of the four where total absence has no collateral damage.

Properties that only make sense with `@scope` are also absent —
`container-type` / `container-name` do not appear in `cascade.rs` at all
(grep: 0 hits), consistent with `@container` also being skipped
(`@container (min-width: 10px) { … }` → 0 rules).

### 2.2 The `:scope` split-brain

`:scope` exists in exactly one place: a bespoke evaluator for the *element*
`querySelector` path. `bindings.rs:14407-14478` documents and implements
it — a scope-relative group is detected by `is_scope_relative_group`
(`bindings.rs:14463-14478`), which accepts a leading `>`/`+`/`~` or a
`:scope` prefix, then walks the group left-to-right from the receiver,
testing each compound with `Document::matches`.

The doc comment at `bindings.rs:14416-14420` states the split explicitly:
"the document path is deliberately untouched, so `document.querySelector`
still rejects those same strings: only the element path below routes
scope-relative groups through this evaluator". That is a deliberate,
documented divergence from the DOM spec (which allows `:scope` on
`document.querySelector`, denoting the document element's parent —
practically `:root`).

Consequence for this audit: adding `:scope` to `selector.rs` would make
`:scope` parseable in stylesheets for the first time, but the matcher has no
notion of a scope element. `matches` / `matches_with_state` /
`matches_with_state_and_scratch` (`lib.rs:38-41`, implemented in
`matching.rs`) take `(doc, node)` only — there is no scoping root argument
and no `MatchContext` to extend. So `:scope` support is really "add a
scoping element to the matching entry points, defaulting to the document
root", and it is a prerequisite for both `@scope` and the
`document.querySelector(":scope")` spec gap.

## 3. `:has()` — implemented, and the strongest area by a wide margin

### 3.1 Verdict

`:has()` is **fully implemented** across all four layers, with hostile-input
caps and dedicated conformance + allocation tests. This is not a stub.

| Layer | Evidence |
| --- | --- |
| Parser | `selector.rs:844-850` — the `"has"` arm of `parse_pseudo`; `PseudoClass::Has(Vec<RelativeSelector>)` at `selector.rs:160`; `RelativeSelector { combinator, selector }` at `selector.rs:168` |
| Relative-selector grammar | `parse_forgiving_relative_list` (`selector.rs:901-921`), `parse_relative_selector` (`selector.rs:926-959`) — optional leading `>`/`+`/`~`, defaulting to descendant (`selector.rs:947`) |
| Forgiving list | `parse_forgiving_selector_list` (`selector.rs:864-889`) drops invalid groups; all-invalid invalidates the selector |
| Nesting rejection | `selector.rs:845-847` — `in_has` flag; probe → `div:has(:has(.x))` ⇒ `Err(":has() has no valid relative selector argument")` |
| Specificity | `selector.rs:425-430` — most specific relative selector's specificity; probe-confirmed by `has_specificity` test (`selector.rs:2251`) |
| Matcher dispatch | `matching.rs:1678` — `PseudoClass::Has(args) => matches_has(...)` |
| Anchoring | `matches_has` (`matching.rs:2220-2230`), `matches_relative` (`matching.rs:2319`), `has_anchor_match` (`matching.rs:2684-2718`) — per-combinator anchoring for `>`, descendant, `+`, `~` |
| Traversal cost | lazy `Descendants` iterator (`matching.rs:2250-2280`), allocation-free, early-exit on first witness |
| Failed-state memo | `MatchScratch` (`matching.rs:434`, `has_memo_hit` at `:2418`) with bitset backing |
| Incremental-pipeline interaction | `ShareFlags.has` (`cascade.rs:2949`, set at `:3006-3010`) disables style sharing when any `:has()` exists; `selectors_are_subtree_local` (`cascade.rs:2971-2974`) forces full restyle |

Verified probe results:

```
div:has(> img)          => OK    div:has(+ .sib)   => OK
div:has(.a):has(.b)     => OK    div:has(~ .sib)   => OK
:not(:has(.x))          => OK    div:has(> img):hover => OK
:is(.a) .b:has(.c)      => OK    div:has(:has(.x)) => ERR  (nested :has, per spec)
```

Caps (all fail-closed, all documented):

| Cap | Value | Site | Purpose |
| --- | --- | --- | --- |
| `MAX_FUNC_NESTING` | 64 | `selector.rs:202` | functional-pseudo recursion |
| `MAX_HAS_RELATIVE_COMPOUNDS` | 16 | `selector.rs:227` | bounds the memo to 16 × subtree entries |
| `MAX_HAS_NESTED_COMPOUNDS` | 256 | `selector.rs:257` | |
| `MAX_COMPLEX_COMPOUNDS` | 64 | `selector.rs:323` | every complex selector, incl. `:has()` args |

Test coverage, which is the real signal of maturity here: 21 dedicated
`:has()` tests in `matching.rs` (`has_descendant_anchor:3770`,
`has_child_anchor:3787`, `has_sibling_anchors:3797`,
`has_relative_lists_and_forgiving:3812`, `has_with_element_state:3830`,
plus six hostile-input timing tests at `:2831`-`:3121`), 3 in
`selector.rs` (`has_parse:2083`, `has_complexity_caps:2128`,
`has_specificity:2251`), 2 in `cascade.rs` (`sharing_disabled_with_has:24829`,
`candidate_sharing_disabled_with_has:25976`), and 10 in
`crates/bowser_css/tests/has_conformance.rs` + `has_alloc.rs`.

### 3.2 The one real `:has()` gap: `of S` inside `:nth-child()`

`:nth-child(An+B of S)` is the sibling feature that shipped alongside
`:has()` in Selectors 4 and is heavily used in the same WPT directories.
It is **not** supported: probe → `li:nth-child(2n+1 of .x)` ⇒
`Err("invalid :nth-child() argument")`. `PseudoClass::NthChild(i32, i32)`
(`selector.rs:114`) has no selector-list slot, and
`parse_nth_unit`/`check_nth_fn_args` reject the `of` clause.

That is a parser-level subset limit, not a correctness bug, and it is
separate from `:has()` — worth listing because it lands in the same
`selectors/` WPT bucket and will be counted as a neighbouring failure.

### 3.3 Minor `:has()` observation

`:has()` inside `:not()`/`:is()`/`:where()` works (`:not(:has(.x))` ⇒ OK),
but `:has()`-in-`:has()` is rejected — correct per spec, and the error
message is precise. No action.
## 4. Cascade layers (`@layer`) — absent, and the rank model has a clean seam

### 4.1 Verdict

`@layer` does not exist. Both syntaxes are dropped:

| Piece | State | Evidence |
| --- | --- | --- |
| `@layer a, b;` (statement) | **skipped** | `parse.rs:487-490` → `skip_at_prelude_and_block`; probe → following rule survives, no layer recorded |
| `@layer name { … }` (block) | **dropped entirely** | same arm; probe → `@layer base { .a { color: red } }` ⇒ **0 rules** |
| `@layer { … }` (anonymous) | **dropped** | probe ⇒ 0 rules |
| `@import url() layer(base)` | **dropped, and `@import` itself is dropped** | `parse.rs:488` comment; `loader.rs:566-569` confirms "the CSS parser drops @import, so the cascade never saw them either" |
| `revert-layer` | **parses, behaves as `revert`** | `cascade.rs:11168-11172` — the comment is explicit: "Without a layer model every declaration is unlayered, so `revert-layer` rolls back to the previous origin exactly like `revert`" |

The `@layer` block drop is brace-balanced, so — unlike nesting — it cannot
corrupt a neighbouring rule. Probe on
`@layer x { @media screen { .a { color: red } } }` ⇒ 0 rules, no leakage.

`revert-layer`'s documented equivalence to `revert` is a *correct*
degradation given no layers (CSS Cascade 5 §8.2 says exactly that when the
declaration has no layer), so this is not a bug to fix in isolation — it
becomes wrong only once layers exist.

### 4.2 The cascade seam: `rank()` is a flat 6-value scale

This is the key structural fact for estimating the work.

```rust
// cascade.rs:1866-1885
enum Origin { Ua, Author, Inline }

fn rank(origin: Origin, important: bool) -> u8 {
    match (origin, important) {
        (Origin::Ua, false)      => 0,
        (Origin::Author, false)  => 1,
        (Origin::Inline, false)  => 2,
        (Origin::Author, true)   => 3,
        (Origin::Inline, true)   => 4,
        (Origin::Ua, true)       => 5,
    }
}
```

Candidates are sorted by the tuple
`(rank, spec, sheet, order, decl_idx)` — three identical sort sites:
`cascade.rs:4137-4140` (pseudo-element path), `:5041-5044` (main element
path), and the candidate construction points at `:4319` and `:5307` where
`rank: rank(origin, decl.important)` is stamped.

`Candidate` (`cascade.rs:1897-1912`) is:

```rust
struct Candidate<'a> {
    rank: u8,
    spec: (u32, u32, u32),
    sheet: usize,
    order: usize,
    decl_idx: usize,
    property: Cow<'a, PropertyName>,
    value: Cow<'a, CssValue>,
}
```

**Layer-ordering correctness note for any implementer:** a layer index
cannot simply be appended to the sort tuple after `rank`. Cascade 5 §6.4
orders `!important` declarations in *reverse* layer order. So the sort key
needs the layer index negated for the important ranks, or the layer
comparison has to be a function of `(rank, layer)`. In this codebase the
natural shape is:

- add `layer: u16` (or an interned layer id) to `Candidate` between `rank`
  and `spec`;
- make `rank()` return a wider key that already encodes origin+importance,
  and compare `(rank, layer_key, spec, sheet, order, decl_idx)` where
  `layer_key = if important { !layer } else { layer }` — a documented,
  testable inversion. The existing `!important`-beats-specificity test
  (`cascade.rs:14724`, `important_beats_specificity`) is the template for
  the layer equivalent.

Also required: `Origin` has no `Layer` variant and no "unlayered" marker.
Unlayered author declarations outrank *all* layered ones, so the model
needs either a sentinel layer index (highest for normal, lowest for
important) or an `Option<LayerId>` — the sentinel keeps the `u16` sort cheap
and matches the `usize::MAX` treatment already used for inline style
(`cascade.rs:5032-5033`: `sheet: usize::MAX, order: usize::MAX`).

### 4.3 Per-layer ordering is scoped by *stylesheets*, not layers

Worth flagging because it is easy to get wrong from the current code:
`Candidate.sheet` (`cascade.rs:1900`) is a per-**stylesheet** index —
`Styler::new` builds `rule_indexes` with the UA sheet at 0 and author sheets
at 1..n (`cascade.rs:3591-3597`). `@layer` ordering is global across the
document's sheet set, and layer *declaration* order (first `@layer a;`
establishes `a` below `b`) is independent of sheet order. So layer ids must
live in a document-global interner on the `Styler`, not be derived from
`sheet`.

### 4.4 No CSSOM, so `@layer` is unobservable to script

Relevant because several WPT layer tests are CSSOM-driven (`insertRule`,
`styleSheet.cssRules`, `adoptedStyleSheets`):

```
styleSheets        0 hits in crates/
CSSStyleSheet      0 hits
insertRule         0 hits
cssRules           0 hits
CSSRule            0 hits
adoptedStyleSheets 0 hits
```

There is no CSSOM at all. `CSS` exists only as a namespace object carrying
`supports` (`bindings.rs:25372-25381`). So any `@layer`-via-CSSOM test
stays red regardless of parser work; parser + cascade support alone will
move the non-CSSOM subset only.

## 5. Adjacent finding: `@supports` is skipped, and it gates the same WPT tree

Not one of the four asked-about features, but it is the single highest-value
neighbour and it interacts with all of them (WPT's `css-nesting` and
`css-cascade` tests routinely wrap their rules in `@supports` guards).

`crates/bowser_css/src/supports.rs` is a complete, tested CSS Conditional 3
§2.1 condition parser/evaluator: `pub fn supports` (`supports.rs:74`),
alias `supports_condition` (`supports.rs:101`), 14 tests, three-valued
`Option<bool>` with documented Chromium-141 divergences (`supports.rs:39-57`).

**It is not wired into the stylesheet parser.** Two independent proofs:

1. `parse_at_rule` (`parse.rs:456-492`) branches on `name == "media"`
   (`:461`) and `name == "font-face"` (`:482`) only; the `else` at `:487`
   skips everything else. There is no `"supports"` literal in `parse.rs`
   (grep: 0 hits).
2. The module has **zero callers outside its own tests** —
   `grep -rn "supports::supports\|bowser_css::supports"` across the repo
   returns nothing but `supports.rs` internals.

Probe: `@supports (display: grid) { .a { display: grid } }` ⇒ **0 rules**;
`@media screen { @supports (display: grid) { .a { color: red } } }` ⇒ 0 rules.

Note the JS `CSS.supports` does **not** use this module either — it has its
own separate implementation, `css_supports_value` (`bindings.rs:37659`) fed
by `n_parse_css_supports` (`bindings.rs:37779`), routing through
`parse_valid_style_decls` + `PARSE_COMPUTED_PROPS`. So there are two
independent `@supports` evaluators and neither is reachable from a
stylesheet. Wiring the existing `supports.rs` into `parse_at_rule` is a
small, self-contained change (parse the prelude tokens, evaluate, descend
into the block or skip it) that unlocks a broad band of guarded CSS.

Ordering caution: `@supports` is an at-rule *and* a condition, and
`supports.rs` evaluates declaration leaves against this engine's property
table — so `@supports (grid-template-columns: 1fr)` correctly returns FALSE
only if the property is genuinely unimplemented. Worth checking specific
guards before trusting the win.
## 6. Gap list, ranked by expected WPT yield

Ranking key: **(a)** does real-world authoring use it, **(b)** how many
distinct WPT files does it unblock, **(c)** is the fix contained. The
`~files` column is my estimate of files under the relevant WPT directory,
**not** a measurement — see the §0 caveat.

| # | Gap | Where | ~files | Contained? | Notes |
| --- | --- | --- | --- | --- | --- |
| **1** | **`@supports` not parsed** | `parse.rs:487`, `supports.rs` unused | `css-conditional/` (~40) + guards inside `css-nesting/`, `css-cascade/` | **Yes** — evaluator already exists and is tested | Highest value/effort ratio of anything here. Also unblocks the *guard* pattern used inside other suites. |
| **2** | **Nested-rule `skip_to_decl_end` leak/truncation** | `parse.rs:691`, `parse.rs:697-711` | `css-nesting/` + any author sheet using nesting | **Yes** — ~5 lines | Not a feature add: a correctness bug. Today nesting *corrupts* the parent rule (§1.2). Fix even if nesting is never implemented. |
| **3** | **`@layer` (parse + cascade + revert-layer)** | `parse.rs:487`, `cascade.rs:1866-1885`, `:1897-1912`, `:4137`, `:5041` | `css-cascade/` layer subtests (~60-80 of the dir) | Medium — touches the hottest sort path | Biggest single feature. Needs important-inverts-order handling (§4.2) and a document-global layer interner (§4.3). |
| **4** | **CSS Nesting (`&` + flatten)** | `selector.rs:565-676`, `parse.rs:672-694`, `parse.rs:19-21` | `css-nesting/` (large; ~100+ files) | Large | Cheapest viable shape is flatten-at-parse into the existing flat `Vec<Rule>`; avoids any cascade work. Depends on #2. |
| **5** | **`@scope`** | `parse.rs:487` + new scope fields on `Rule` | `css-scoping/` (~20-30) | Large | Needs a scoping-root notion in the matcher, which also fixes `:scope` (#6). Chronically lower priority in engines. |
| **6** | **`:scope` in stylesheets / `document.querySelector`** | `selector.rs:782-806`, `matching.rs` entry points | few standalone; prerequisite for #5 | Medium | Split-brain today: element path has a bespoke evaluator (`bindings.rs:14407+`), the shared matcher has nothing. |
| **7** | **`:nth-child(An+B of S)`** | `selector.rs:114`, `parse_nth_unit` | `selectors/` (`of-type`/`of` subtests) | Medium | Rides `:has()`'s relative-selector machinery, already present. |
| **8** | **CSSOM (`styleSheets`/`insertRule`/`cssRules`)** | absent repo-wide | `cssom/`, plus script-driven cases in all four suites | Large | Zero of it exists. Blocks every script-observable conformance test for #3/#4/#5. |

Two items deliberately **not** listed as work:

- **`:has()`** — done, tested, capped. §3. Only `of S` (#7) is missing.
- **`revert-layer`** — already parses and degrades correctly to `revert`
  (§4.1); it becomes wrong only once #3 lands, and then only for layered
  declarations.

## 7. Recommended order of work, with rationale

1. **Fix the nested-block leak (#2) first, alone, as a bug fix.** It is
   five lines, it cannot regress anything (`skip_to_decl_end` only ever
   discards tokens today), and it removes a class of silent author-facing
   corruption. Do not bundle it with nesting work — the temptation is to
   "fix" it while adding nesting, and then the leak never gets its own
   regression test.
2. **Wire `@supports` (#1).** `supports.rs` is finished and tested; the
   missing piece is a branch in `parse_at_rule` plus a rule-list recursion
   into the block. This is the highest test-yield change in the document
   and it de-risks everything after it by making WPT's guarded fixtures
   behave.
3. **Cascade layers (#3)**, because it is the one feature here whose
   semantics cannot be approximated: `!important`-inverts-layer-order is
   observable in ordinary author CSS, and `revert-layer` currently lies
   (it is aliased to `revert` at `cascade.rs:11168-11172`). Land it with
   the `rank()` widening and a test mirroring
   `important_beats_specificity` (`cascade.rs:14724`).
4. **Nesting (#4)** via flatten-at-parse, after #2 so the declaration-block
   fallback is already safe.
5. Leave **`@scope` / `:scope` (#5, #6)** and **CSSOM (#8)** as separate
   later waves — both are structurally larger than their test yield.

## 8. Summary

| Feature | Parsed | Matched | Cascaded | Tests | One-line verdict |
| --- | --- | --- | --- | --- | --- |
| `:has()` | yes (`selector.rs:844`) | yes (`matching.rs:1678`) | n/a | 21 + 10 + 3 + 2 | **Done.** Best-covered area of the four. |
| CSS Nesting | no | no | n/a | 0 | **Absent and actively harmful** — nested blocks leak declarations upward (§1.2). |
| `@scope` | no (skipped) | no | no | 0 | **Absent, harmlessly.** Silent, brace-balanced drop. |
| `@layer` | no (skipped) | n/a | **no** | 0 | **Absent.** `revert-layer` silently behaves as `revert`. Clean seam at `rank()`. |
| `@supports` (neighbour) | no (skipped) | n/a | n/a | 14 (module only) | **Evaluator written, never wired.** Highest-yield next step. |

Structural facts worth carrying forward:

- `Rule` (`parse.rs:125-134`) has four fields and no room for layer, scope,
  or nesting-parent metadata. Three of the four features want a fifth field;
  nesting additionally wants a rule *tree* (or a flattening pass).
- `Styler`'s cascade is driven by a candidate sort over
  `(rank, spec, sheet, order, decl_idx)`. `rank()` is the only place where
  an origin becomes an ordering — that is the single seam for layers.
- The matcher entry points take `(doc, node)` with no context object, so
  anything needing a scoping root (`:scope`, `@scope`) must widen those
  signatures: `matches`, `matches_with_state`, `matches_with_state_and_scratch`
  (`lib.rs:38-41`).
- Nothing here has ever been run against WPT, and no WPT checkout exists on
  this machine (§0). Before any of the ~files estimates are trusted, take a
  real baseline per `crates/bowser_wpt/docs/fetch-wpt.md:20-24`.
