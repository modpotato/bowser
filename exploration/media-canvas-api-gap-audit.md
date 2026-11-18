# Media & Canvas API gap audit — 2026-11

Scope: `crates/bowser_js/src/**`, `crates/bowser_paint/src/**`, and the
layout/app touchpoints that decide whether a media or canvas surface can
exist at all. Audited at worktree `task-901a9c0d` = `HEAD a907eaf`
("dom/js: wire real DOM mutations into MutationObserver records"), tree
clean apart from the pre-existing untracked `.playwright-mcp/` and
`bindings_dataview.rs`. Docs-only: no source edits, no commits.

Question asked: **JS-visible** gaps in (a) `HTMLMediaElement` / `Audio` /
`Video`, (b) Canvas 2D beyond the current surface, (c) `ImageBitmap`.
Ranked by WPT coverage against implementability, with file:line evidence.

Method: case-insensitive fixed-string greps over `crates/`, then reading
every hit's surrounding code before calling it PRESENT. "PRESENT" means
reachable from a page global/instance — either an own native on a
prototype the page holds, or a Rust API the binding can legally call
(`pub`, or `pub(crate)` within the same crate). A Rust helper that no
page path reaches is recorded as ABSENT with its path noted, because the
distance to a working feature is then the wiring, not the algorithm.

## Caveat on the WPT numbers (read this before trusting the ranks)

This box has **no WPT checkout**: `vendor-sources/` contains only
`fingerprint-gen/` and `wreq-util/`. `.gitignore` lists
`vendor-sources/test262/` (also absent) but not `wpt`, so nothing was ever
cloned here. `crates/bowser_wpt/` is the harness (`runner.rs`,
`manifest.rs`, `results.rs`, `report_diff.rs`) and carries no test corpus.

Consequence: every "WPT coverage" figure below is **qualitative** — my
estimate of subtest *breadth* from the WPT directory layout
(`html/canvas/element/2d-context/`,
`html/semantics/embedded-content/media-elements/`,
`html/canvas/element/drawing-images-to-the-canvas/`, etc.), not a measured
pass rate. Where a rank hinges on an estimate I say so. The repo's own
`exploration/wpt-scoreboard-state-2026-11.md:105` already scopes Canvas 2D
to `html/canvas/element/2d-context/` and notes the gradient-stroking
divergence, which is consistent with what I found reading the code.

Two neighbouring audits exist and are NOT superseded by this one:
`exploration/js-api-gap-audit-2026-11.md` (general JS surface, 20
surfaces) and `exploration/web-standards-scope.md` (scope tiers; its
`:44-45` already says "Canvas 2D — software raster is fine initially" and
"`<audio>`/`<video>` + MSE — decode pipeline is huge"). This document is
the depth pass on the two entries those left at one line each.

## Verdict summary

| Area | Verdict | One-line evidence |
|---|---|---|
| `HTMLMediaElement` / `HTMLAudioElement` / `HTMLVideoElement` | **ABSENT — entirely** | 0 hits for all three interface names across `crates/`; `bindings.rs` has 0 `Audio` hits |
| Media element IDL attributes (`src`, `currentTime`, `paused`, `readyState`, …) | **ABSENT** | the only replaced-element accessors are `<img>`'s `src`/`complete` (`bindings.rs:4817-4829`); every `currentTime`/`paused` hit in the repo is Web Animations (`animation.rs`) |
| Media events (`play`, `timeupdate`, `ended`, …) | **ABSENT** | no media type in any event table (`bindings_xhr.rs:213`, `bindings.rs:5158-5175`) |
| Media decode / playback (codecs, MSE, WebAudio, audio output) | **ABSENT, and out of reach without sign-off** | 0 files match `vorbis|opus|h264|webm|mp4`; `bowser_app/Cargo.toml` has no audio backend (only `winit`, `wgpu`) |
| Canvas 2D — current surface | **PRESENT** (17 methods + 3 accessors) | `bindings_canvas.rs:1238-1262` |
| Canvas 2D — `HTMLCanvasElement.width`/`height` IDL | **ABSENT** (attributes are read, never reflected) | `canvas_bitmap_size` `bindings_canvas.rs:1128-1143`; 0 `"width"` accessors in the prototype block at `bindings.rs:5125-5540` |
| Canvas 2D — `ImageData` suite (`getImageData`/`putImageData`/`createImageData`) | **ABSENT** | 0 hits for all three names, repo-wide |
| Canvas 2D — `toDataURL`/`toBlob` | **ABSENT** | 0 hits; no encoder in `bowser_paint` |
| Canvas 2D — path API beyond `moveTo`/`lineTo`/`closePath` | **ABSENT** | 0 hits for `stroke`, `arc`, `arcTo`, `ellipse`, `bezierCurveTo`, `quadraticCurveTo`, `rect`, `clip` |
| Canvas 2D — `drawImage` | **ABSENT** | 0 hits |
| Canvas 2D — text (`fillText`/`strokeText`/`measureText`/`font`) | **ABSENT** | 0 hits, including `"font"` as an accessor name |
| Canvas 2D — compositing/state knobs (`globalAlpha`, `globalCompositeOperation`, `lineCap`, `lineJoin`, `setLineDash`, shadows) | **ABSENT** | 0 hits each |
| `ImageBitmap` / `createImageBitmap` | **ABSENT** | 0 hits across `crates/` |
| `new Image()` / `HTMLImageElement` constructor | **ABSENT** | 0 hits for `new Image`; `is_img_element` (`bindings.rs:12989`) only classifies parsed nodes |
| `OffscreenCanvas` | **ABSENT** | 0 hits (consistent with `web-standards-scope.md:62`, Tier B) |

The headline is lopsided: **canvas is a real, working, deliberately
narrow surface; media is not a surface at all.** Canvas's gaps are
"methods missing from a working subsystem". Media's gap is "no subsystem",
and the three layers between here and something a page can use are laid
out in §2.

## 1. Media: what exists today, precisely

Nothing JS-visible. Three independent lines of evidence:

1. **No interface names.** `HTMLMediaElement`, `HTMLAudioElement`,
   `HTMLVideoElement`: 0 hits across `crates/`. There is no per-tag
   prototype chain in this engine — the shared element prototype
   (`bindings.rs:5125`, populated in the `with_temp_root` block at
   `:5136-5540`) is the only place element methods can live, and it
   carries no media member.
2. **No tag-conditional surface.** The two places that special-case a
   replaced tag for JS are `<a>` (`href`/`search`, `bindings.rs:4804-4812`)
   and `<img>` (`src`/`complete`, `:4817-4829`). `is_img_element`
   (`:12989`) is the classifier; there is no `is_media_element` and no
   analogous branch.
3. **No state to reflect.** There is no per-element media host table.
   For contrast, the canvas binding keeps `static STATE: RefCell<HashMap<NodeId, Ctx2dState>>`
   (`bindings_canvas.rs:311`) precisely because per-element mutable state
   needs a home that is not the DOM arena. A media element needs
   considerably more state than that (playback clock, buffered ranges,
   decoder handle) and none of the scaffolding exists.

The `volume`/`muted` hits in the repo are misleading and worth recording
so nobody greps them and concludes otherwise: `bowser_html/src/atom.rs:270`
and `:396` are just interned attribute-name atoms, and the only other
`volume` mention is a paint comment (`cpu.rs:7988`). Likewise
`currentTime` (18 hits in `animation.rs`, 13 in `bindings.rs`) and
`paused` (19 in `animation.rs`) are **Web Animations** members — a
different spec entirely. A grep-and-ship audit would have "found" media
support that does not exist.

### What the layout crate assumes

`<video>`/`<audio>` are already in the replaced-element tag lists, which
means layout has an opinion about them before any decoder exists:

- `bowser_layout/src/boxes.rs:919` — `"iframe" | "embed" | "object" | "video" => Some(IntrinsicDims::unknown())`,
  i.e. `<video>` gets the CSS 2.1 §10.3.2 300x150 default when no
  intrinsic size is known (`:906-928`, `:947`).
- `boxes.rs:1115-1116` — both `"video"` and `"audio"` are in
  `is_replaced_tag`, so they take the replaced path in table fixup
  (`:1093`) and never join an inline run (`:424`).
- `boxes.rs:2397` and `:2738` repeat the `<object>`/`<video>` 300x150
  fallback for the no-loaded-resource case.
- `bowser_layout/src/lib.rs:67` and `:239` document this as the v1
  contract.

So a `<video>` today lays out as a correctly-sized **grey placeholder
box with no JS surface**. That is a defensible v1 and it is *not* a gap I
am asking anyone to close — but it does mean the first media milestone
has a rendering target already waiting.

### What a media element would need, layer by layer

Stated plainly because the implementability rank depends on it:

| Layer | Current state | Evidence |
|---|---|---|
| JS interface + state table | absent | §1 above |
| Resource loading | **reusable** — `bowser_net::fetch` + the image loader's budget/cache pattern | `bowser_app/src/loader.rs:1276-1322`, `:1467` |
| Container demux (MP4/WebM) | absent | 0 hits for `mp4`/`webm` |
| Codec decode (H.264/VP8/VP9/AV1, AAC/Vorbis/Opus) | absent | 0 hits for `vorbis`/`opus`/`h264` |
| Audio output device | absent — no audio backend in the dep graph | `crates/bowser_app/Cargo.toml` (winit + wgpu only) |
| Video frame → canvas/display | absent, but the seam exists | `DisplayItem::Image { rect, image: ImageId }` (`display_list.rs:537`), `DecodedImage` (`:235`) |
| MSE / WebAudio | absent | 0 hits |

The decisive item is **codec decode + audio output**: both would need new
dependencies, and `AGENTS.md` rule 1 says a new `[dependencies]` entry is
a design failure until proven otherwise and needs explicit sign-off. That
is what pushes `play()`-actually-working from "large" to "blocked on a
decision".

## 2. Ranked gap list

Ranking rule: `WPT breadth` (how many subtests a feature unlocks) against
`implementability` (effort + dependency risk, judged from the code above).
A feature that is cheap *and* broad goes first. A feature that is broad
but needs a signed-off dependency goes last even though it is the
highest-impact item, because it is not a slice anyone can land this week.

### Tier 1 — cheap, broad, no new dependency

**#1 `getImageData` / `putImageData` / `createImageData` + `ImageData`.**
*WPT: high* (`html/canvas/element/2d-context/` dedicates a large
subdirectory to pixel manipulation; every canvas pixel test reads or
writes `ImageData`). *Implementability: high.*

This is the highest-leverage canvas gap by a wide margin. `bake_rgba8_at`
(`bowser_paint/src/canvas.rs:436-470`) already produces exactly the
straight-RGBA8 bytes `ImageData.data` wants, from the existing command
list. `createImageData(w,h)` is an allocation; `getImageData(x,y,w,h)` is
a bake plus a crop; `putImageData` is a new `CanvasCommand` variant
(`PutImageData { x, y, w, h, pixels }`) rendered as a blit. That variant
does not conflict with the four existing ones (`canvas.rs:62-98`) and the
raster loop at `:436` is a simple `match`, so it is a contained addition.

Two real hazards, both worth a design note before coding:

- **Colour space.** `bake_rgba8_at` ends in `unpremultiply(px)`
  (`canvas.rs:469`), so the bytes are already straight-alpha — matching
  the spec's `ImageData` contract. Good news for #1.
- **The command-list model.** Because drawing is a *recorded* command
  list replayed per bake, `putImageData` and `getImageData` are only
  consistent if the list is authoritative. A `getImageData` after 5000
  `fillRect` calls re-bakes 5000 commands. Correct, but O(commands) per
  read; a page doing pixel work in a loop will be slow. Mitigation (a
  cached bake keyed on `content_hash`, which `canvas.rs` already computes
  for display lists) is a follow-on, not a blocker.

**#2 `HTMLCanvasElement.width` / `height` IDL attributes.**
*WPT: medium* (canvas sizing tests; also affects every test that sets
`canvas.width = N` before drawing). *Implementability: high, but with a
semantics decision.*

Genuinely absent, and it is an inconsistency rather than an oversight:
`canvas_bitmap_size` (`bindings_canvas.rs:1128-1143`) *reads* the
`width`/`height` **attributes**, defaulting 300x150 per axis and clamping
to `MAX_CANVAS_BAKE_DIM` (`:1111`), but the production element prototype
installs no `width`/`height` accessors at all — 0 `"width"` entries in the
`bindings.rs:5125-5540` block. (`("width", …)` hits at `:28119`/`:28416`
are the *parse shim's* CSS-style declarations, `n_parse_sp_get_width` —
style, not geometry.) So `canvas.width` reads `undefined` today while the
attribute still influences the bitmap.

The decision to make before writing it: per spec, setting `canvas.width`
or `height` **resets the bitmap and the drawing state to defaults**, and
the binding would have to invalidate the existing `CanvasId`. That is now
possible in one place — `registry_alloc` is called at exactly one site
(`bindings_canvas.rs:1178`) and `node_canvas` at exactly two others
(`bindings_canvas.rs:1094`, `display_list.rs:4966`) — but it does need the
reset path to also reload `bowser_layout`'s replaced-element intrinsics.

**#3 `CanvasRenderingContext2D.stroke` + `arc` + path completion
(`arcTo`, `bezierCurveTo`, `quadraticCurveTo`, `rect`).**
*WPT: high* (`2d-context/paths/`). *Implementability: medium.*

`stroke()` is absent (0 hits) and the raster cannot express it: `CanvasCommand`
(`canvas.rs:62-98`) has `StrokeRect` but no `StrokePolygon`/`StrokePath`,
and 0 `StrokePolygon` hits exist in `bowser_paint`. So this is two-sided
work — a JS native plus a raster primitive that walks segments with
`lineWidth`-thick banding and joins. The existing `stroke_rect_cmd`'s
"ring coverage, outer minus inner" trick (documented `canvas.rs:413-416`, implemented
`:536-590`) is the right precedent for joins but generalizes non-trivially to
miter/bevel/round.
`arc` additionally needs arc→segment flattening (a documented divergence
against true conics is acceptable; browsers flatten too).

Related cheap win in the same family: `closePath` is currently **API
presence only** — the v1 rasterizer fills the whole point list as one
polygon regardless (`bindings_canvas.rs:135-137`). That is fine for
`fill()` and invisible for a single subpath, but it means multi-subpath
paths cannot work at all until the path model becomes "list of subpaths"
rather than "flat point list" (`Ctx2dState.path: Vec<(f32, f32)>`,
`bindings_canvas.rs:256`)). Consider doing the subpath refactor together
with #3 rather than twice.

**#4 `drawImage` for an already-decoded image.**
*WPT: high* (`2d-context/drawing-images-to-the-canvas/`).
*Implementability: medium-low.*

Blocked less by the canvas side than by the source side. `drawImage`
needs a source with pixels; the two natural ones are `ImageBitmap` (#6)
and an `<img>` that has loaded. The image *cache* lives in the app
(`bowser_app/src/loader.rs:200-214`, `ImageCache::cached_image_for_src`),
**not** in `bowser_js` — 0 `ImageCache`/`cached_image` hits in the JS
crate — so a JS binding cannot reach decoded pixels today. The display
path expects `ImageId`/`DecodedImage` (`display_list.rs:222-239`), not
raw RGBA. Whatever route is chosen, this needs one deliberate seam
(probably a new `pub(crate)` accessor on `WebApis` for "decoded pixels of
node N", mirroring how `bindings_canvas` reaches `registry_get`).

Note the happy accident that makes this tractable: `DecodedImage` is
already `{ width, height, rgba }` straight RGBA8 (`display_list.rs:235-239`), the same shape a canvas needs, so a blit command can take `DecodedImage`
directly with no repacking.

### Tier 2 — cheap, narrow (a rank lower because they unlock few tests)

**#5 Text metrics and drawing (`font`, `fillText`, `strokeText`, `measureText`).**
*WPT: medium* (text tests are numerous but many depend on font
availability and are marked as such — so the *passable* subset here is
smaller than the raw directory size suggests). *Implementability: low, despite good primitives.*

The primitives exist but are on the wrong side of the crate boundary:
`bowser_paint/src/text.rs` has `shape_text` (`:662`) and
`shape_text_with_direction` (`:920`), and a glyph cache at `:149-180`. But
they need a `FontData` + `FontKey` from the paint-side font stack, which a
`bowser_js` native holds no handle to. 0 `"font"` accessors exist on the
context. This is a plumbing problem (font handle on `WebApis` + canvas text
command variant), not an algorithm problem — but the metrics contract
(`measureText().width` in CSS px) usually disappoints tests that assume a
real font is installed, and this repo's fallback behaviour would need
documenting.

**#6 `ImageBitmap` + `createImageBitmap` (the `ImageBitmapSource` path that needs no decoder).**
*WPT: medium.* *Implementability: medium.*

Split it, because half of it is cheap and half is not:

- **Cheap half:** `createImageBitmap(blob)` where the Blob holds
  PNG/JPEG/GIF/ICO bytes. `bowser_paint::images::decode_image` is `pub`
  (`images.rs:128`) and dispatches PNG/JPEG/GIF/ICO by magic
  (`:129-146`). The Blob island already stores payloads and exposes a
  seam (`bindings_blob.rs:972 fetch_body_bytes_of`). So: Blob → `decode_image` → `DecodedImage` → `ImageBitmap`
  object holding `{width, height, rgba}` in a host table. Then
  `drawImage(bitmap, …)` blits it. **This is the cleanest route to
  `drawImage` and it needs no new dependency.**
- **Expensive half:** `createImageBitmap` from a video frame, an
  `OffscreenCanvas`, or a resizable source; and the `imageOrientation`/
  `premultiplyAlpha`/`resizeWidth` option surface.

**#7 Canvas state knobs: `globalAlpha`, `globalCompositeOperation`, `lineCap`, `lineJoin`, `setLineDash`.**
*WPT: medium, spread thin.* *Implementability: medium.*

All 0 hits. These are shallow individually: `globalAlpha` is one more
`f32` in `Ctx2dState` (`bindings_canvas.rs:243-259`) and one multiply in
`fill_rect_cmd`; the caps/joins belong with #3 (they only matter for
strokes); `setLineDash` needs a `StrokePolygon` consumer too. The reason
this is not Tier 1: **`globalCompositeOperation` is the trap.** All 26
`source-over`-adjacent modes would land in the raster's blend step, and
the `CanvasCommand` colour-carrying design (`canvas.rs:62-98` — "one fully
resolved Color per command", enforced by the read-at-call-time rule
documented at `bindings_canvas.rs:24-27`) means the mode has to be
recorded per command, not read from state at bake time. Do `globalAlpha`
alone if you want an easy win; treat the blend modes as their own slice.

### Tier 3 — needs a decision or a dependency first

**#8 `toDataURL` / `toBlob`.**
*WPT: medium.* *Implementability: low-medium, gated.*

0 hits. The bytes are free (`bake_rgba8`, `canvas.rs:423`), so the only
real cost is **encoding**. `bowser_paint` has decoders only
(`decode_png` `images.rs:416`, `decode_jpeg` `:642`, `decode_gif` `:795`)
and no encoder — 0 hits for `encode_png`/`encode_jpeg`/`deflate`/`crc32`.
The one PNG *writer* in the repo is a **test fixture**
(`bowser_app/src/loader.rs:1636 png_bytes`, zlib with stored deflate blocks
+ adler32, `:1643-1655`) — not `pub`, not production, and it emits
uncompressed IDAT (a 300x150 canvas would be ~180 KB, which is why
`toDataURL` in production wants real deflate). So: either promote that
fixture writer into `bowser_paint` as an honest "uncompressed PNG output"
v1 (cheap, big output, passes tests that only decode what they encoded), or
take a deflate dependency (needs sign-off). `image/jpeg` output is a much
bigger job. Recommend: PNG-only v1 via the promoted fixture writer,
documented as uncompressed.

**#9 `HTMLMediaElement` — the metadata-only subset.**
*WPT: very high* (the `media-elements/` tree is one of the largest in
`html/semantics/embedded-content/`). *Implementability: low for the
surface, near-zero for behaviour.*

If any media work happens, the honest first slice is **property and event
surface with no decoding**:

- `HTMLMediaElement.prototype` members: `src` (reflect), `currentSrc`
  (""), `duration` (NaN), `currentTime` (0, settable no-op),
  `paused` (true), `ended` (false), `readyState` (`HAVE_NOTHING`),
  `networkState`, `volume`/`muted` (state only), `playbackRate`, plus the
  `canPlayType()` → `""` and the `play()` → **rejecting Promise**. Then
  `HTMLAudioElement`/`HTMLVideoElement` as the shared prototype (no
  per-tag chain — the established pattern here, `bindings.rs:5214-5218`),
  and the `Audio(src)` constructor minting a wrapper for a new element.
  The `duration`/`paused`/`ended` semantics would be honest but inert.

This unlocks a real fraction of media tests that assert *shape* rather
than playback (`canPlayType` returns "", unsupported types fire `error`,
initial `readyState` is 0, `play()` rejects without a decodable source).
It also makes feature-detecting sites take their no-media branch
gracefully instead of throwing `TypeError: video.play is not a function`.

**#10 Actual playback (decode + audio output).**
*WPT: very high but unreachable here.* *Implementability: low; blocked.*

Needs a demuxer, codecs, and an audio device — i.e. dependencies
(`AGENTS.md` rule 1) and a large amount of code. `web-standards-scope.md:45`
already scopes it that way ("decode pipeline is huge; MSE is what
YouTube-likes need") and `:74` orders it after canvas/forms. Nothing in
this audit changes that verdict; the only new information is that the
*layout* side is ready (§1) and the *resource-loading* side is reusable.
Do not start here.

## 3. Two divergences worth pinning before anyone builds on this

**3a. `getContext("2d")` does not reuse the existing `CanvasId` across a
wrapper GC, contrary to the module docs.** `bindings_canvas.rs:102-107`
states: "Drawing survives wrapper GC anyway: the bitmap belongs to the
element, so a fresh `getContext` resolves the same `CanvasId` through the
node map and keeps publishing to the same registry entry — previously
drawn content stays on screen." But `n_get_context` (`:1145-1214`) never
calls `node_canvas(node)`: its only reuse path is the wrapper-local
`ctx_2d_of` cache (`:1173-1176`, reading `CTX_2D_KEY` off `this`), and it
otherwise calls `registry_alloc(w, h)` unconditionally at `:1178`. Since
`node_canvas` has exactly one caller outside tests (`:1094`, which *errors*
with "canvas context is gone" when absent), a re-`getContext` after the
wrapper is collected allocates a fresh id and the previous drawing is
orphaned in the registry until `remove_canvas_context`.

Whether that is a bug or a doc overstatement, it matters for the canvas
work above: **#1's `getImageData` and any pixel-roundtrip test will be
confounded by it.** A one-line fix (`if let Some(id) = node_canvas(node) { … }`
before `registry_alloc`) would make the docs true and simultaneously make
re-`getContext` continuity work. Recording it rather than fixing it, per
the docs-only scope.

**3b. `MAX_STRIPS` banding is visible to `getImageData`.** Gradient fills
expand to at most 256 solid strips (`bindings_canvas.rs:700`, docs
`:59-64`). Once pixels are readable (#1), that banding becomes directly
observable to page script — and to WPT. Any pixel-comparison test against
a browser gradient will fail on this by design. Worth documenting in the
same place as the gradient divergence rather than rediscovering it as a
"regression" during a pixel-test bring-up.

## 4. What not to re-spawn

Canvas 2D is committed and working: 17 methods + `fillStyle`/`strokeStyle`/
`lineWidth`, 2 gradient factories with `addColorStop` on a committed
paint-side `CanvasGradient` (`bindings_canvas.rs:1238-1262`; paint side
`canvas_gradient.rs`, `CanvasGradient::sample` `:287`), 6 `#[test]`s.
`getContext` is wired on the shared element prototype
(`bindings.rs:5221-5223`), `remove_canvas_context` is wired into
`remove_context` (`bindings.rs:586`), and the display list already paints
recorded canvases (`display_list.rs:4965-4975`). Do not spawn "canvas 2D
bindings" as a fresh island.

Also present and not gaps: `Blob`/`File`/`FileReader` (with
`Blob.stream()` now minting a real `ReadableStream`), `createObjectURL`'s
absence is a *Blob-URL* gap not a canvas/media one, `atob`/`btoa`
(`bindings_url.rs:173-174`), and `structuredClone`
(`bindings_url.rs:175`).

## 5. Suggested order, if this is picked up

1. `canvas.width`/`height` IDL + reset semantics (#2) — small, removes an
   inconsistency, and every canvas test that sizes a canvas depends on it.
2. `ImageData` + `getImageData`/`putImageData`/`createImageData` (#1) —
   biggest test-count win per unit of risk; forces the pixel-readability
   story to be settled.
3. Fix 3a while the pixel tests are being written, then `ImageBitmap` from
   Blob (#6) + `drawImage` (#4) — the decoded-image seam is shared.
4. `stroke`/`arc`/path completion (#3) with the subpath refactor, then the
   stroke-adjacent state (#7 minus composite modes).
5. Text (#5) once a font handle on `WebApis` exists.
6. Media surface-only (#9) only if a media story is wanted before a codec
   decision; #10 never without sign-off.

Steps 1-2 are each a single-file island with no new dependency and no
touching of the current 17 methods. Step 3 is where a seam into the
decoded-image world has to be argued for explicitly, because that is the
one place this audit found a genuine architectural boundary rather than
just missing code.
