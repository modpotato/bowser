//! HTML5 `<canvas>` 2D: the shared command stream and the JS-side
//! drawing state that records it.
//!
//! Design (v1 vertical slice): JS records drawing commands into a
//! [`CanvasCommandList`] owned here, keyed by [`CanvasId`] in a
//! process-global registry ([`registry`]). Paint reads the list back
//! at raster time — there is **no** JS-side rasterization at record
//! time, so a draw call is O(1) allocation-wise and the pixels come
//! out of whatever backend renders the display list.
//!
//! The registry lives in `bowser_paint` because that is the only crate
//! both producers and consumers already depend on: `bowser_js` records
//! (its `Cargo.toml` depends on `bowser_paint`), and `bowser_paint`
//! rasterizes. No dependency cycle is created; the alternative (a
//! dedicated `bowser_canvas` crate) is the same thing plus a new crate
//! entry, which AGENTS.md's "one crate per subsystem" discourages for
//! something this small.
//!
//! ## Identity and invalidation
//!
//! A display list's [`DisplayItem::Canvas`] references a canvas by
//! [`CanvasId`] plus the command list's content hash (like
//! [`crate::display_list::DecodedImage::content_hash`]). The hash is
//! what makes redraw-without-relayout work: two display lists for the
//! same canvas compare unequal when the commands changed, so the
//! backend's per-canvas raster cache (keyed by the hash) misses and the
//! canvas repaints.
//!
//! ## Determinism
//!
//! Every command carries fully-resolved f32 coordinates and packed
//! [`Color`](crate::display_list::Color) values. JS resolved the color
//! string (through `bowser_css::parse_css_color`) and the transform
//! matrix at record time, so the CPU backend replays the list with no
//! CSS parsing, no JS calls, and no allocation beyond its raster
//! scratch.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use bowser_dom::NodeId;

use crate::display_list::Color;

/// Opaque handle to one canvas's command list: what
/// [`DisplayItem::Canvas`](crate::display_list::DisplayItem::Canvas)
/// references. Minted by [`registry_handle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanvasId(pub u32);

/// One recorded 2D drawing command, fully resolved (no JS values, no
/// color strings). Coordinates are in the canvas's *bitmap* space: the
/// origin is the canvas's top-left, one unit is one bitmap pixel, and
/// the backend maps bitmap space onto the placed layout rect.
///
/// Every drawing command carries the *resolved* color it was recorded
/// with: the spec reads `fillStyle`/`strokeStyle` at call time, so a
/// later `fillStyle = "blue"` must not recolor an already-recorded
/// `fillRect`. That is also why no command references shared state on
/// the list — a snapshot's bytes alone determine its pixels.
#[derive(Clone, Debug, PartialEq)]
pub enum CanvasCommand {
    /// `fillRect(x, y, w, h)`: fill the rect with the fill style.
    FillRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        /// `fillStyle` at record time.
        color: Color,
    },
    /// `strokeRect(x, y, w, h)`: stroke the rect's outline in the
    /// `lineWidth`-thick band centered on the rect's edge.
    StrokeRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        /// `strokeStyle` at record time.
        color: Color,
        /// `lineWidth` at record time.
        width: f32,
    },
    /// `clearRect(x, y, w, h)`: write transparent black over the rect
    /// (the canvas bitmap's cleared state). When the backend composites
    /// the canvas over the page, transparent pixels show the page
    /// background through — the CPU backend's composite-over-white
    /// contract makes that white, which is the documented v1 behavior.
    ClearRect { x: f32, y: f32, w: f32, h: f32 },
    /// `fill()` on the open path: fill the polygon in the fill style.
    /// `points` are the path's vertices in bitmap space, already
    /// transformed by the CTM at `fill()` time.
    FillPolygon {
        points: Vec<(f32, f32)>,
        /// `fillStyle` at record time.
        color: Color,
    },
}

/// One canvas's recorded commands plus the bitmap size they were
/// recorded against.
#[derive(Clone, Debug)]
pub struct CanvasCommandList {
    /// Commands in record order.
    pub commands: Vec<CanvasCommand>,
    /// Bitmap dimensions the commands were recorded against: the
    /// canvas element's `width`/`height` attribute pair (HTML default
    /// 300x150). The backend scales bitmap space onto the layout rect,
    /// so a CSS-stretched canvas draws the same content at a different
    /// display size, exactly like a browser.
    pub width: u32,
    pub height: u32,
}

impl CanvasCommandList {
    /// An empty list for a `width`x`height` bitmap.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            commands: Vec::new(),
            width,
            height,
        }
    }

    /// Append one command.
    pub fn push(&mut self, cmd: CanvasCommand) {
        self.commands.push(cmd);
    }

    /// Content hash: FNV-1a 64 over the bitmap dimensions and every
    /// command's discriminant and fields. This is the invalidation key
    /// the display item carries (see the module docs): two snapshots
    /// with equal bytes are the same drawing, and the backends may
    /// cache their raster of a hash.
    pub fn content_hash(&self) -> u64 {
        /// FNV-1a 64 accumulator, factored so the float, color, and
        /// command loops share one mutable state (closures cannot:
        /// two closures over one `&mut h` is a double borrow).
        struct H(u64);
        impl H {
            fn mix(&mut self, word: u64) {
                const PRIME: u64 = 0x1000_0000_01b3;
                self.0 ^= word;
                self.0 = self.0.wrapping_mul(PRIME);
            }
            fn f(&mut self, v: f32) {
                self.mix(if v.is_finite() { v.to_bits() as u64 } else { 0 });
            }
            fn color(&mut self, c: Color) {
                self.mix(u64::from(c.r8()));
                self.mix(u64::from(c.g8()));
                self.mix(u64::from(c.b8()));
                self.mix(u64::from(c.a8()));
            }
        }
        let mut acc = H(0xcbf2_9ce4_8422_2325);
        acc.mix(u64::from(self.width));
        acc.mix(u64::from(self.height));
        for cmd in &self.commands {
            let tag: u64 = match cmd {
                CanvasCommand::FillRect { .. } => 1,
                CanvasCommand::StrokeRect { .. } => 2,
                CanvasCommand::ClearRect { .. } => 3,
                CanvasCommand::FillPolygon { .. } => 4,
            };
            acc.mix(tag);
            match cmd {
                CanvasCommand::ClearRect { x, y, w, h } => {
                    acc.f(*x);
                    acc.f(*y);
                    acc.f(*w);
                    acc.f(*h);
                }
                CanvasCommand::FillRect { x, y, w, h, color } => {
                    acc.f(*x);
                    acc.f(*y);
                    acc.f(*w);
                    acc.f(*h);
                    acc.color(*color);
                }
                CanvasCommand::StrokeRect {
                    x,
                    y,
                    w,
                    h,
                    color,
                    width,
                } => {
                    acc.f(*x);
                    acc.f(*y);
                    acc.f(*w);
                    acc.f(*h);
                    acc.color(*color);
                    acc.f(*width);
                }
                CanvasCommand::FillPolygon { points, color } => {
                    acc.color(*color);
                    acc.mix(points.len() as u64);
                    for (px, py) in points {
                        acc.f(*px);
                        acc.f(*py);
                    }
                }
            }
        }
        acc.0
    }
}

/// The process-global canvas registry: [`CanvasId`] -> command list.
///
/// `bowser_js` allocates an id per `<canvas>` element (see
/// `bindings_canvas::canvas_id_for`), appends commands as script draws,
/// and marks the canvas dirty; paint resolves ids to lists at display-
/// list build time.
///
/// Lock discipline: the registry is a `Mutex<HashMap>` behind a
/// `OnceLock`. Both sides hold the lock only for the duration of one
/// map operation (a `get` clones nothing — callers get an `Arc`
/// snapshot), never across a JS call, a raster, or an allocation that
/// can re-enter.
pub fn registry() -> &'static Mutex<HashMap<CanvasId, CanvasSnapshot>> {
    static REGISTRY: OnceLock<Mutex<HashMap<CanvasId, CanvasSnapshot>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// An immutable snapshot of one canvas's command list, shared with the
/// display list and the rasterizer.
///
/// `Arc` so a display-list build can hold a stable view while JS
/// appends to the live list: the build clones the `Arc`, and a later
/// rebuild sees the newer snapshot. The pixels of one frame therefore
/// always come from a single consistent list, never a torn mix.
pub type CanvasSnapshot = std::sync::Arc<CanvasCommandList>;

/// Allocate a fresh canvas id with an empty `width`x`height` list
/// (used by the JS binding when a `<canvas>` element first acquires a
/// 2D context). Ids never repeat within a process, so a stale display
/// list can never alias a new canvas's content.
pub fn registry_alloc(width: u32, height: u32) -> CanvasId {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let id = CanvasId(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let mut reg = registry().lock().expect("canvas registry lock poisoned");
    reg.insert(
        id,
        CanvasSnapshot::new(CanvasCommandList::new(width, height)),
    );
    id
}

/// Replace the snapshot stored under `id`. A no-op for an unknown id.
pub fn registry_store(id: CanvasId, list: CanvasSnapshot) {
    let mut reg = registry().lock().expect("canvas registry lock poisoned");
    reg.insert(id, list);
}

/// Append one command to the snapshot stored under `id`, in place
/// when possible: the drawing side's hot path (every
/// `fillRect`/`fill`/... call from `bowser_js` funnels through here).
/// O(1) amortized — `Arc::make_mut` appends into the stored list
/// directly when no display list (or bake) holds a clone of the
/// snapshot, and clones the list exactly once when one does (then
/// keeps the unique copy for the rest of that drawing sequence). A
/// no-op for an unknown id (same posture as [`registry_store`]).
///
/// Why not `get`-clone-`store`: that is O(commands) per draw call,
/// O(commands²) for a script that animates a busy canvas — the shape
/// this replaces. The lock discipline is unchanged (one map
/// operation, never held across a JS call or a raster).
pub fn registry_push(id: CanvasId, cmd: CanvasCommand) {
    let mut reg = registry().lock().expect("canvas registry lock poisoned");
    if let Some(list) = reg.get_mut(&id) {
        Arc::make_mut(list).push(cmd);
    }
}

/// The snapshot stored under `id`, or `None` (the backend paints
/// nothing for an unknown canvas, same as an unresolvable image).
pub fn registry_get(id: CanvasId) -> Option<CanvasSnapshot> {
    let reg = registry().lock().expect("canvas registry lock poisoned");
    reg.get(&id).cloned()
}

/// Drop `id`'s registry entry: the teardown path when a document
/// dies (the JS side drops its node binding via [`remove_node_canvas`]
/// first, then the list the binding pointed at, so neither map can
/// outgrow the live pages). Ids never repeat, so a display-list
/// reference to a removed id cannot alias new content mid-frame.
pub fn registry_remove(id: CanvasId) {
    let mut reg = registry().lock().expect("canvas registry lock poisoned");
    reg.remove(&id);
}

/// The DOM node -> canvas identity map: which `<canvas>` element owns
/// which registry entry. The JS binding writes it when an element first
/// acquires a 2D context; the display-list builder reads it at build
/// time to resolve `NodeId` -> [`CanvasId`].
///
/// Why a global here and not a field on some session object: two
/// independent crates need the association and should not learn about
/// each other. `bowser_js` records (it owns the element) and
/// `bowser_paint` resolves (it owns both the registry and the build).
/// A process-global map is the minimal seam — like the registry, it is
/// a `Mutex<HashMap>` behind a `OnceLock`, and like the registry it is
/// keyed by ids that are process-unique: [`NodeId`] embeds its
/// document's identity (see `bowser_dom`'s node-id docs), so nodes of
/// different documents can never alias, and `CanvasId`s never repeat.
///
/// Lock discipline is identical to the registry's: hold the lock only
/// across one map operation, never across a JS call, a raster, or
/// anything that can re-enter.
pub fn node_canvas_map() -> &'static Mutex<HashMap<NodeId, CanvasId>> {
    static MAP: OnceLock<Mutex<HashMap<NodeId, CanvasId>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Bind `node` (a `<canvas>` element) to canvas `id`. Overwrites any
/// previous binding: a `width`/`height` attribute change reallocates the
/// bitmap, which the JS side expresses as a fresh registry entry.
pub fn set_node_canvas(node: NodeId, id: CanvasId) {
    let mut map = node_canvas_map()
        .lock()
        .expect("node canvas map lock poisoned");
    map.insert(node, id);
}

/// The canvas bound to `node`, if the element ever acquired a 2D
/// context. `None` = an untouched `<canvas>` (paints the transparent
/// placeholder, same as a missing image).
pub fn node_canvas(node: NodeId) -> Option<CanvasId> {
    let map = node_canvas_map()
        .lock()
        .expect("node canvas map lock poisoned");
    map.get(&node).copied()
}

/// Drop `node`'s binding, if any. The JS side calls this when an element
/// leaves the document tree (its context outlives removal per spec, but
/// no display list can reference an unattached element, so the entry
/// becomes unreachable garbage to free now rather than at exit).
pub fn remove_node_canvas(node: NodeId) {
    let mut map = node_canvas_map()
        .lock()
        .expect("node canvas map lock poisoned");
    map.remove(&node);
}

// ---------------------------------------------------------------------------
// Rasterization (shared by both backends)
// ---------------------------------------------------------------------------

/// Max bake dimension (bitmap px, per axis) for one canvas. A hostile
/// `width`/`height` attribute pair must not allocate a gigantic bitmap;
/// the backends stretch the capped bake over the element's rect like
/// they do for gradient bakes (`MAX_GRADIENT_BAKE_DIM` in each backend).
pub const MAX_CANVAS_BAKE_DIM: u32 = 4096;

/// Capped bitmap dimensions for a bake of `list`: the list's own
/// dimensions clamped to [`MAX_CANVAS_BAKE_DIM`] per axis, never zero.
fn bake_dims(list: &CanvasCommandList) -> (u32, u32) {
    (
        list.width.clamp(1, MAX_CANVAS_BAKE_DIM),
        list.height.clamp(1, MAX_CANVAS_BAKE_DIM),
    )
}

/// Source-over blend of a straight-RGBA8 `color` under a coverage-alpha
/// `a` into one *premultiplied* pixel. `a` is the source alpha already
/// multiplied by the pixel's geometric coverage (0..=255).
///
/// The bake buffer is kept premultiplied while commands replay (source-
/// over is then add-and-scale, no per-pixel divide); one unpremultiply
/// pass produces the straight-RGBA8 bytes the backends' image pipes
/// take (decoded images are straight, so both compositors already
/// speak straight alpha).
#[inline]
fn blend_over_premult(dst: &mut [u8], color: [u8; 4], a: u16) {
    debug_assert!(a <= 255);
    if a == 0 {
        return;
    }
    let inv = 255 - a;
    // Premultiplied source: c * a/255, rounded. Each component ≤ 255.
    for i in 0..3 {
        let src_p = (u16::from(color[i]) * a + 127) / 255;
        let dst_p = u16::from(dst[i]);
        let kept = (dst_p * inv + 127) / 255;
        dst[i] = src_p.saturating_add(kept).min(255) as u8;
    }
    let da = u16::from(dst[3]);
    dst[3] = (a).saturating_add((da * inv + 127) / 255).min(255) as u8;
}

/// Rasterize one command list to straight RGBA8, row-major, top-to-
/// bottom, `width * height * 4` bytes — the shared bake both backends
/// call (the CPU backend composites it as a pixmap, the GPU backend
/// uploads it as a texture and draws one stretched quad). Coordinates
/// are in bitmap space; the backends map bitmap px onto the element's
/// placed rect like any replaced element (see
/// [`DisplayItem::Canvas`](crate::display_list::DisplayItem::Canvas)).
///
/// A fresh bitmap is transparent black (HTML), so undrawn regions show
/// the page through — the CPU composite-over-white contract makes that
/// white, same as a missing image's placeholder.
///
/// Semantics (HTML 2D context, v1 subset):
///
/// - `fillRect`: source-over with the recorded color, box-coverage
///   antialiasing on all four edges (a boundary pixel blends by its
///   overlap fraction, the same convention the CSS quad raster uses).
/// - `strokeRect`: the `lineWidth`-thick band centered on the rect
///   edge. Rasterized as ring coverage (outer-rect coverage minus
///   inner-rect coverage), so semi-transparent strokes do not
///   double-blend at the corners the way four separate bands would.
///   A zero-area rect strokes as a line through it, per spec.
/// - `clearRect`: hard zero fill (transparent black), no blend.
/// - `fill()` on the open path: even-odd scanline fill sampled at
///   pixel centers — v1 polygon edges are not antialiased (documented
///   divergence from browsers; interior pixels are exact).
///
/// Non-finite coordinates and negative/zero extents draw nothing, per
/// the spec's "If width/height are zero or negative, do nothing" rule.
pub fn bake_rgba8(list: &CanvasCommandList) -> Vec<u8> {
    let (w, h) = bake_dims(list);
    bake_rgba8_at(list, w, h)
}

/// [`bake_rgba8`] at caller-chosen dimensions: the bake's dimensions
/// must match the texture/pixmap the caller creates from it exactly
/// (the backends must never create one and bake the other). `w`/`h`
/// must be >= 1; both backends clamp to their own caps first. A cap
/// smaller than the bitmap *crops* the drawing rather than
/// downsampling it (command coordinates stay in bitmap space, so the
/// pixels past the cap are cut — same guard posture as the vertex
/// caps).
pub fn bake_rgba8_at(list: &CanvasCommandList, w: u32, h: u32) -> Vec<u8> {
    debug_assert!(w >= 1 && h >= 1);
    let (w, h) = (w as usize, h as usize);
    let mut px = vec![0u8; w * h * 4];
    for cmd in &list.commands {
        match cmd {
            CanvasCommand::ClearRect { x, y, w: cw, h: ch } => {
                clear_rect_cmd(&mut px, w, h, *x, *y, *cw, *ch);
            }
            CanvasCommand::FillRect {
                x,
                y,
                w: cw,
                h: ch,
                color,
            } => {
                fill_rect_cmd(&mut px, w, h, *x, *y, *cw, *ch, vec8(*color));
            }
            CanvasCommand::StrokeRect {
                x,
                y,
                w: cw,
                h: ch,
                color,
                width,
            } => {
                stroke_rect_cmd(&mut px, w, h, *x, *y, *cw, *ch, vec8(*color), *width);
            }
            CanvasCommand::FillPolygon { points, color } => {
                fill_polygon_cmd(&mut px, w, h, points, vec8(*color));
            }
        }
    }
    unpremultiply(px)
}

/// One pixel of straight RGBA8 from a packed [`Color`].
#[inline]
fn vec8(c: Color) -> [u8; 4] {
    [c.r8(), c.g8(), c.b8(), c.a8()]
}

/// Overlap fraction of the half-open span `[s0, s1)` with `[p, p + 1)`,
/// clamped to `0..=1`. One axis of a rect's pixel coverage.
#[inline]
fn span_coverage(p: usize, s0: f32, s1: f32) -> f32 {
    let lo = (p as f32).max(s0);
    let hi = (p as f32 + 1.0).min(s1);
    (hi - lo).clamp(0.0, 1.0)
}

/// Whole-pixel row/column range a rect can touch: `[floor(lo).max(0),
/// ceil(hi).min(max))`. Empty when the rect is outside the bound.
#[inline]
fn pixel_range(lo: f32, hi: f32, max: usize) -> (usize, usize) {
    let lo = lo.floor().max(0.0) as usize;
    let hi = hi.ceil().min(max as f32) as usize;
    (lo, lo.min(hi))
}

/// `fillRect`: box-coverage fill. Coverage is the product of the x and
/// y overlap fractions, so all four edges antialias independently.
#[allow(clippy::too_many_arguments)]
fn fill_rect_cmd(
    px: &mut [u8],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    cw: f32,
    ch: f32,
    color: [u8; 4],
) {
    if !rect_args_finite(x, y, cw, ch) || cw <= 0.0 || ch <= 0.0 {
        return;
    }
    let (x0, x1) = pixel_range(x, x + cw, w);
    let (y0, y1) = pixel_range(y, y + ch, h);
    for py in y0..y1 {
        let cy = span_coverage(py, y, y + ch);
        if cy <= 0.0 {
            continue;
        }
        for pxx in x0..x1 {
            let cov = cy * span_coverage(pxx, x, x + cw);
            if cov <= 0.0 {
                continue;
            }
            let a = (cov * f32::from(color[3])).round().min(255.0) as u16;
            let i = (py * w + pxx) * 4;
            blend_over_premult(&mut px[i..i + 4], color, a);
        }
    }
}

/// `strokeRect`: ring-coverage fill of the band between the rect
/// inflated by `width / 2` and the same rect deflated by `width / 2`.
/// A degenerate (negative-extent) inner rect is empty, so a zero-area
/// rect strokes as a solid line of the full `width`, per spec.
#[allow(clippy::too_many_arguments)]
fn stroke_rect_cmd(
    px: &mut [u8],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    cw: f32,
    ch: f32,
    color: [u8; 4],
    width: f32,
) {
    if !rect_args_finite(x, y, cw, ch) || !width.is_finite() || width <= 0.0 {
        return;
    }
    let hw = width / 2.0;
    let (ox, oy, ow, oh) = (x - hw, y - hw, cw + width, ch + width);
    if ow <= 0.0 || oh <= 0.0 {
        return;
    }
    // Inner rect: empty when deflating flips an axis.
    let (ix, iy, iw, ih) = (x + hw, y + hw, cw - width, ch - width);
    let has_inner = iw > 0.0 && ih > 0.0;
    let (x0, x1) = pixel_range(ox, ox + ow, w);
    let (y0, y1) = pixel_range(oy, oy + oh, h);
    for py in y0..y1 {
        let cy_o = span_coverage(py, oy, oy + oh);
        let cy_i = if has_inner {
            span_coverage(py, iy, iy + ih)
        } else {
            0.0
        };
        if cy_o <= cy_i {
            continue;
        }
        for pxx in x0..x1 {
            let cx_o = span_coverage(pxx, ox, ox + ow);
            if cx_o <= 0.0 {
                continue;
            }
            let cx_i = if has_inner {
                span_coverage(pxx, ix, ix + iw)
            } else {
                0.0
            };
            let ring = (cx_o * cy_o - cx_i * cy_i).clamp(0.0, 1.0);
            if ring <= 0.0 {
                continue;
            }
            let a = (ring * f32::from(color[3])).round().min(255.0) as u16;
            let i = (py * w + pxx) * 4;
            blend_over_premult(&mut px[i..i + 4], color, a);
        }
    }
}

/// `clearRect`: hard transparent-black write, clipped to the bitmap.
/// Fractional edges snap to whole pixels (no blend) — a clear cuts.
fn clear_rect_cmd(px: &mut [u8], w: usize, h: usize, x: f32, y: f32, cw: f32, ch: f32) {
    if !rect_args_finite(x, y, cw, ch) || cw <= 0.0 || ch <= 0.0 {
        return;
    }
    let (x0, x1) = pixel_range(x, x + cw, w);
    let (y0, y1) = pixel_range(y, y + ch, h);
    for py in y0..y1 {
        px[py * w * 4 + x0 * 4..py * w * 4 + x1 * 4].fill(0);
    }
}

/// `fill()` on the open path: even-odd scanline fill sampled at pixel
/// centers. Per row, the polygon's edge crossings of the scanline
/// pair up left-to-right and the spans between pairs fill; the classic
/// two-crossings sort handles self-intersecting and concave paths
/// identically to browsers' even-odd rule. Edges are not antialiased
/// in v1 (see [`bake_rgba8`]).
fn fill_polygon_cmd(px: &mut [u8], w: usize, h: usize, points: &[(f32, f32)], color: [u8; 4]) {
    if points.len() < 3 {
        return;
    }
    // Reject the whole command on any non-finite vertex: the spec
    // clamps silently, but a NaN vertex makes every crossing undefined.
    if points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
        return;
    }
    let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
    );
    for &(x, y) in points {
        lo_x = lo_x.min(x);
        hi_x = hi_x.max(x);
        lo_y = lo_y.min(y);
        hi_y = hi_y.max(y);
    }
    let (y0, y1) = pixel_range(lo_y, hi_y, h);
    let a_base = f32::from(color[3]);
    // Crossing xs per scanline; 32 covers every authored path (the JS
    // binding caps `moveTo`/`lineTo` count far below this), and a
    // longer path degrades to multiple spans, not a wrong fill.
    let mut xs = [0f32; 32];
    for py in y0..y1 {
        let sy = py as f32 + 0.5;
        let mut n = 0usize;
        for i in 0..points.len() {
            let (ax, ay) = points[i];
            let (bx, by) = points[(i + 1) % points.len()];
            // Half-open edge span [min(ay,by), max(ay,by)) so a vertex
            // shared by two edges crosses exactly once.
            let (y_lo, y_hi) = if ay < by { (ay, by) } else { (by, ay) };
            if sy >= y_lo && sy < y_hi {
                let t = (sy - ay) / (by - ay);
                let cx = ax + (bx - ax) * t;
                if n < xs.len() {
                    xs[n] = cx;
                    n += 1;
                }
            }
        }
        xs[..n].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut k = 0;
        while k + 1 < n {
            let (xa, xb) = (xs[k], xs[k + 1]);
            k += 2;
            if xb <= xa {
                continue;
            }
            // Pixels whose center lies inside the span: px + 0.5 in [xa, xb).
            let sx0 = (xa - 0.5).ceil().max(0.0) as usize;
            let sx1 = ((xb - 0.5).ceil()).min(w as f32) as usize;
            for pxx in sx0..sx1.max(sx0) {
                let a = a_base.round().min(255.0) as u16;
                let i = (py * w + pxx) * 4;
                blend_over_premult(&mut px[i..i + 4], color, a);
            }
        }
    }
}

/// All four rect arguments finite (NaN/Inf commands draw nothing).
#[inline]
fn rect_args_finite(x: f32, y: f32, w: f32, h: f32) -> bool {
    x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()
}

/// Unpremultiply the whole buffer in place: straight c = c_p * 255 / a
/// per component (rounded), transparent stays all-zero. One divide
/// per non-transparent pixel, once per bake — not per command.
fn unpremultiply(mut px: Vec<u8>) -> Vec<u8> {
    let (chunks, _) = px.as_chunks_mut::<4>();
    for p in chunks {
        let a = u16::from(p[3]);
        if a == 0 {
            continue;
        }
        if a == 255 {
            // Already straight; the blend path can produce this when
            // only opaque colors were recorded.
            continue;
        }
        for c in p.iter_mut().take(3) {
            let v = (u16::from(*c) * 255 + a / 2) / a;
            *c = v.min(255) as u8;
        }
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_list::Color;

    // `Color::rgba8` is not a const fn, so the test builds the
    // reference color at runtime like the production color parser.
    fn red() -> Color {
        Color::rgba8(255, 0, 0, 255)
    }

    fn list(width: u32, height: u32, cmds: Vec<CanvasCommand>) -> CanvasCommandList {
        let mut l = CanvasCommandList::new(width, height);
        for c in cmds {
            l.push(c);
        }
        l
    }

    #[test]
    fn hash_covers_dimensions_and_commands() {
        // Same commands, different bitmap size: different drawings.
        let a = list(
            300,
            150,
            vec![CanvasCommand::FillRect {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 10.0,
                color: red(),
            }],
        );
        let b = list(
            600,
            300,
            vec![CanvasCommand::FillRect {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 10.0,
                color: red(),
            }],
        );
        assert_ne!(a.content_hash(), b.content_hash());

        // Same size, different commands.
        let c = list(
            300,
            150,
            vec![CanvasCommand::FillRect {
                x: 0.0,
                y: 0.0,
                w: 11.0,
                h: 10.0,
                color: red(),
            }],
        );
        assert_ne!(a.content_hash(), c.content_hash());

        // Identical content: identical hash.
        let d = list(
            300,
            150,
            vec![CanvasCommand::FillRect {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 10.0,
                color: red(),
            }],
        );
        assert_eq!(a.content_hash(), d.content_hash());

        // Append-order matters.
        let mut e = CanvasCommandList::new(300, 150);
        e.push(CanvasCommand::ClearRect {
            x: 0.0,
            y: 0.0,
            w: 5.0,
            h: 5.0,
        });
        e.push(CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            color: red(),
        });
        let mut f = CanvasCommandList::new(300, 150);
        f.push(CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            color: red(),
        });
        f.push(CanvasCommand::ClearRect {
            x: 0.0,
            y: 0.0,
            w: 5.0,
            h: 5.0,
        });
        assert_ne!(e.content_hash(), f.content_hash());
    }

    #[test]
    fn registry_alloc_get_store_roundtrip() {
        let id = registry_alloc(10, 20);
        let got = registry_get(id).expect("freshly allocated");
        assert_eq!(got.width, 10);
        assert_eq!(got.height, 20);
        assert!(got.commands.is_empty());
        let mut next = CanvasCommandList::new(10, 20);
        next.push(CanvasCommand::FillRect {
            x: 1.0,
            y: 2.0,
            w: 3.0,
            h: 4.0,
            color: Color::rgba8(255, 0, 0, 255),
        });
        registry_store(id, CanvasSnapshot::new(next));
        let got = registry_get(id).expect("stored");
        assert_eq!(got.commands.len(), 1);
        assert!(registry_get(CanvasId(u32::MAX)).is_none());
    }
}
