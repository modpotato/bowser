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
use std::sync::{Mutex, OnceLock};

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
#[derive(Debug)]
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
                CanvasCommand::StrokeRect { x, y, w, h, color, width } => {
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
    reg.insert(id, CanvasSnapshot::new(CanvasCommandList::new(width, height)));
    id
}

/// Replace the snapshot stored under `id`. A no-op for an unknown id.
pub fn registry_store(id: CanvasId, list: CanvasSnapshot) {
    let mut reg = registry().lock().expect("canvas registry lock poisoned");
    reg.insert(id, list);
}

/// The snapshot stored under `id`, or `None` (the backend paints
/// nothing for an unknown canvas, same as an unresolvable image).
pub fn registry_get(id: CanvasId) -> Option<CanvasSnapshot> {
    let reg = registry().lock().expect("canvas registry lock poisoned");
    reg.get(&id).cloned()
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
        let a = list(300, 150, vec![CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            color: red(),
        }]);
        let b = list(600, 300, vec![CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            color: red(),
        }]);
        assert_ne!(a.content_hash(), b.content_hash());

        // Same size, different commands.
        let c = list(300, 150, vec![CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 11.0,
            h: 10.0,
            color: red(),
        }]);
        assert_ne!(a.content_hash(), c.content_hash());

        // Identical content: identical hash.
        let d = list(300, 150, vec![CanvasCommand::FillRect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            color: red(),
        }]);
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
