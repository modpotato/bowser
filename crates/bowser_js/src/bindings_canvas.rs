//! `<canvas>` 2D context bindings: `HTMLCanvasElement.getContext("2d")`
//! plus the recording drawing state.
//!
//! The paint crate owns the command registry (`bowser_paint::canvas`):
//! one command list per `CanvasId`, rasterized by whichever backend
//! renders the display list. This module is the recording side — the JS
//! surface that turns `canvas.getContext("2d").fillRect(...)` into
//! appended commands.
//!
//! ## State
//!
//! JS-observable state (`fillStyle`/`strokeStyle`/`lineWidth`) lives in
//! the heap as accessor properties over Rust-side storage; everything
//! else — the CTM, the save/restore stack, and the open path — lives
//! Rust-side in a thread-local map keyed by the canvas element's
//! `NodeId` ([`STATE`]).
//!
//! Paint never sees the Rust-side state: the command list itself
//! lives in the paint-side registry (one `Arc` per canvas), and every
//! drawing call appends through `registry_push` (`Arc::make_mut`), so
//! there is exactly one copy of the drawing and a display-list build
//! holding an older `Arc` cannot see a torn list. Appending is O(1)
//! amortized — in place while no build holds the snapshot, one
//! copy-on-write clone when one does. Copying the resolved color into
//! each command is what enforces the spec's read-at-call-time rule: a
//! later `fillStyle` change cannot recolor an already-recorded
//! command.
//!
//! The per-command publish is one `Vec::push` under the registry
//! lock — per-*call*, not per-pixel (raster dominates), and it keeps
//! `registry_push` — the seam paint already owns — the only mutation
//! path.
//!
//! ## Gradients
//!
//! `createLinearGradient` / `createRadialGradient` return wrapper
//! objects whose geometry and colour stops live Rust-side, in the
//! paint crate's committed
//! [`bowser_paint::canvas_gradient::CanvasGradient`] — the JS side
//! only converts arguments, throws the spec's exceptions, and holds
//! the handle. The wrapper is an ordinary object with `addColorStop`
//! plus a hidden (ctx, handle) brand pair; no `Gc` handle is ever
//! stored in a Rust-side table (the GC discipline every binding
//! follows), and the gradient table is dropped wholesale at context
//! teardown ([`remove_canvas_context`]).
//!
//! Because [`CanvasCommand`] carries one fully resolved [`Color`] per
//! command, a gradient fill cannot record one command: it is
//! **expanded at record time into at most [`MAX_STRIPS`] solid
//! commands** — axis-aligned strips along the gradient's dominant
//! device-space axis, each strip's colour sampled at its geometric
//! midpoint through the *current* transform (per the
//! read-at-call-time rule above: a later `fillStyle` change cannot
//! recolor a recorded strip). `fillRect` under an identity CTM
//! records `FillRect` strips; any other shape (a transformed rect, a
//! `fill()` path) records per-strip `FillPolygon` commands by
//! clipping the polygon to each strip's slab.
//!
//! Divergences (canvas-gradient specific):
//! * **Banded, not smooth.** At most [`MAX_STRIPS`] strips per fill:
//!   the ramp is a staircase, not the spec's infinitely smooth ramp.
//!   Strips are laid out in device space and sized to the drawing's
//!   extent along the gradient axis, so a `scale(4)` CTM widens the
//!   ramp but does not add bands.
//! * **`IndexSizeError`/`SyntaxError` are engine errors.** The
//!   engine has no `DOMException` type: `createRadialGradient`'s
//!   negative-radii `IndexSizeError` and `addColorStop`'s
//!   out-of-range offset surface as `TypeError`s carrying the DOM
//!   name in the message (the `createElementNS`/
//!   `requestClose` convention), while `addColorStop`'s unparsable
//!   color string throws a real `SyntaxError` — the same split
//!   `querySelector` (SyntaxError) and `InvalidCharacterError`
//!   (TypeError) already use.
//! * **Non-finite geometry passes through.** The spec's
//!   `unrestricted double` arguments are only sign-checked (radial
//!   radii); `NaN`/infinite coordinates are accepted and make the
//!   gradient sample the first stop's colour everywhere, matching
//!   `CanvasGradient::sample`'s never-NaN contract. This matches the
//!   existing rect-command pattern, where non-finite args record a
//!   command that rasterizes to nothing.
//! * **Gradient strokes collapse to one sample.** `strokeRect` draws
//!   an `axis-aligned` band (see the CTM notes); with a gradient
//!   style it records a single band sampled at the rect's centre
//!   rather than trying to band the ring.
//! * **Read-back is an opaque string.** The spec returns the
//!   `CanvasGradient` object itself from `fillStyle`; the getter here
//!   returns the wrapper object when possible. If the wrapper was
//!   collected (GC'd with no other reference) the getter rebuilds an
//!   *inert* wrapper — same handle brand, no `addColorStop` — so
//!   identity is lost after collection (documented v1 limit).
//! * **No pattern/shadow interplay.** Only `CanvasGradient` is a
//!   non-string style; `CanvasPattern` does not exist and shadow
//!   state is untouched by gradient fills, beyond what already does.
//!
//! ## Identity
//!
//! `getContext("2d")` returns the same context object for the same
//! element across calls (HTML). The object is cached on the element
//! wrapper under a hidden key ([`CTX_2D_KEY`]); wrappers are canonical
//! per node (`crate::bindings::wrap_node`). Element wrappers are
//! weakly cached and can be collected; losing the wrapper loses the
//! hidden cache. Drawing survives wrapper GC anyway: the bitmap
//! belongs to the element, so a fresh `getContext` resolves the same
//! `CanvasId` through the node map and keeps publishing to the same
//! registry entry — previously drawn content stays on screen. The
//! fresh context's styles and path restart at defaults (documented
//! divergence: browsers keep the full drawing state).
//!
//! ## CTM
//!
//! `save`/`restore` push/pop the full drawing state; `translate` /
//! `rotate` / `scale` / `setTransform` multiply onto the CTM (a
//! `restore()` on an empty stack is a no-op, per spec). Coordinates
//! are recorded **already transformed** into bitmap space, so the
//! command list needs no matrix knowledge and a snapshot's bytes
//! alone determine its pixels. Under a non-identity CTM, `fillRect`
//! records its four transformed corners as a polygon (rotation-safe);
//! `strokeRect`/`clearRect` translate the corner only (their commands
//! are axis-aligned — documented divergence).
//!
//! ## Surface (v1)
//!
//! - `fillStyle`/`strokeStyle` (accessor): CSS color strings parsed at
//!   set time via `bowser_css::parse_css_color`; unparsable values are
//!   ignored silently (spec). The canonical string lives Rust-side so
//!   the getter reads back exactly what was set (default `#000000`).
//! - `lineWidth` (accessor): finite positive doubles only; anything
//!   else is ignored (spec). Default `1`.
//! - Methods: `fillRect`, `strokeRect`, `clearRect`, `beginPath`,
//!   `moveTo`, `lineTo`, `closePath`, `fill`, `save`, `restore`,
//!   `translate`, `rotate`, `scale`, `setTransform`, and `getContext`
//!   itself (installed on the shared element prototype, see
//!   `crate::bindings`'s install).
//!
//! Shared raster-side divergences (see `bowser_paint::canvas`):
//! polygon edges are not antialiased; `closePath` is API presence only
//! (the v1 rasterizer fills the whole point list as one polygon).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::{NodeId, NodeKind};
use bowser_paint::canvas::{
    CanvasCommand, CanvasId, node_canvas, registry_alloc, registry_push, set_node_canvas,
};
use bowser_paint::canvas_gradient::{CanvasGradient, GradientKind};
use bowser_paint::display_list::Color;

use crate::bindings::{WebApis, apis_rc, arg_to_string, def_native, err_type, target_node};
use crate::builtin_object_array::{PrimitiveHint, to_number, to_primitive_with_hint};
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// The canvas element's node handle on the 2D-context object: the same
/// `node_handles` slot type the element wrapper carries (see
/// `target_node`), resolved through `WebApis::node_handles` — the
/// forge-proof identity path (a page-forged receiver without the slot
/// is a TypeError, a stale integer a lookup miss).
const CTX_NODE_KEY: &str = "\u{0}bowser:canvas-node";

/// The 2D-context object cached on the element wrapper: repeated
/// `getContext("2d")` calls return the same object (HTML). Hidden,
/// non-enumerable, like the wrapper's other caches
/// (`crate::bindings::EL_CLASS_LIST_KEY`).
const CTX_2D_KEY: &str = "\u{0}bowser:ctx2d";

/// The JS context id on a `CanvasGradient` wrapper object. Paired with
/// [`GRAD_KEY`], it is the wrapper's forge-proof brand: creating a
/// gradient mints a handle in the owning context's table, and only the
/// pair resolves (same slot/idiom as `bindings_dom_parse`'s
/// `"\u{0}bowser:ctx"`).
const GRAD_CTX_KEY: &str = "\u{0}bowser:gradient-ctx";

/// The gradient handle on a `CanvasGradient` wrapper object.
const GRAD_KEY: &str = "\u{0}bowser:gradient";

/// Prefix of the hidden cache slot under which this module keeps the
/// JS wrapper object alive (heap-to-heap) for every gradient *pinned*
/// by a context's style, keyed by the gradient's handle. A hidden
/// property on an ordinary object is writable by page script, so this
/// is a cache, not storage: the brand pair is what authorizes a
/// gradient, and a page writing garbage under the prefix key only
/// wastes a property slot. (The alternative — storing `Gc<Object>`
/// handles in the Rust-side table — would keep unrooted handles
/// alive and is the one pattern this engine forbids.)
const GRAD_CACHE_PREFIX: &str = "\u{0}bowser:gradient-cache:";

// ---------------------------------------------------------------------------
// Rust-side mutable state
// ---------------------------------------------------------------------------

/// The style recorded in one style slot at the time it was assigned:
/// either a solid colour parsed from a CSS colour string (with the
/// canonical string the getter reads back), or one of this context's
/// gradient handles. The spec's `fillStyle` accepts strings,
/// `CanvasGradient` objects, and `CanvasPattern`; patterns do not exist
/// here, so the two variants cover the surface (an unparsable string or a
/// foreign object assigns nothing, spec).
#[derive(Clone, Debug)]
enum PaintStyle {
    /// `fillStyle = "#808080"` (or any parsable CSS colour string).
    Solid { color: Color, css: String },
    /// `fillStyle = someCanvasGradient`: the gradient's
    /// `(ctx, handle)` brand pair in this realm's gradient table
    /// ([`GRADIENTS`]). The colour is resolved per command at record
    /// time (module docs), never up front.
    Gradient { ctx: u32, handle: u32 },
}

impl PaintStyle {
    /// The default black fill/stroke: `"#000000"`.
    fn black() -> Self {
        PaintStyle::Solid {
            color: Color::rgba8(0, 0, 0, 255),
            css: "#000000".to_string(),
        }
    }

    /// This style's solid colour, when the style is solid. A gradient
    /// answers `None` so the drawing paths take the strip expansion
    /// instead of recording one flat colour.
    fn solid_color(&self) -> Option<Color> {
        match *self {
            PaintStyle::Solid { color, .. } => Some(color),
            PaintStyle::Gradient { .. } => None,
        }
    }
}

/// Per-context mutable state (see module docs): the CTM, the
/// save/restore stack, and the open path. Never directly JS-visible;
/// the style accessors below are the only read path. The command
/// list itself is NOT held here — it lives in the paint-side
/// registry (one `Arc` per canvas), and [`Ctx2dState::record`] appends
/// through [`registry_push`], so there is exactly one copy of the
/// drawing.
struct Ctx2dState {
    /// The `save()` stack; `restore()` pops.
    stack: Vec<SaveSlot>,
    /// The CTM as `[a, b, c, d, e, f]`: `x' = a*x + c*y + e`,
    /// `y' = b*x + d*y + f`.
    ctm: [f32; 6],
    /// `fillStyle` resolved at set time (default black).
    fill: PaintStyle,
    /// `strokeStyle` resolved at set time (default black).
    stroke: PaintStyle,
    /// `lineWidth` (default 1; always finite positive).
    line_width: f32,
    /// The open path's points, already transformed into bitmap space.
    path: Vec<(f32, f32)>,
}

/// The drawing state one `save()` snapshots / one `restore()`
/// reinstates: everything but the append buffer.
struct SaveSlot {
    ctm: [f32; 6],
    fill: PaintStyle,
    stroke: PaintStyle,
    line_width: f32,
    path: Vec<(f32, f32)>,
}

impl Ctx2dState {
    fn new(width: u32, height: u32) -> Self {
        let _ = (width, height);
        Ctx2dState {
            stack: Vec::new(),
            ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            fill: PaintStyle::black(),
            stroke: PaintStyle::black(),
            line_width: 1.0,
            path: Vec::new(),
        }
    }

    /// Apply the CTM to one point.
    #[inline]
    fn transform_point(&self, x: f32, y: f32) -> (f32, f32) {
        let [a, b, c, d, e, f] = self.ctm;
        (a * x + c * y + e, b * x + d * y + f)
    }

    /// Whether the CTM is axis-aligned identity (the fast path every
    /// rect command can take, recording a plain rect command instead
    /// of a polygon).
    #[inline]
    fn ctm_is_identity(&self) -> bool {
        let [a, b, c, d, e, f] = self.ctm;
        a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0 && e == 0.0 && f == 0.0
    }

    /// Append one command and publish (the commit step, module docs).
    fn record(&mut self, id: CanvasId, cmd: CanvasCommand) {
        // The registry holds the one copy of the drawing (see the
        // struct docs): appending is a `Vec::push` into the snapshot
        // in place, O(1) amortized.
        registry_push(id, cmd);
    }
}

thread_local! {
    /// Per-context state keyed by the canvas element's node id — keyed
    /// by the node, not the context object: the object is rebuilt after
    /// wrapper GC but the element survives (module docs).
    static STATE: RefCell<HashMap<NodeId, Ctx2dState>> =
        RefCell::new(HashMap::new());
}

/// Per-element canvas bookkeeping for one JS context: the nodes that
/// acquired a 2D context, so context teardown
/// ([`remove_canvas_context`]) can drop the paint-side state without
/// a document scan. One entry per `getContext` call that allocated.
struct CanvasBinding {
    node: NodeId,
    id: CanvasId,
}

thread_local! {
    /// The per-context bindings, keyed by the JS context id: which
    /// canvas elements this realm created 2D contexts for.
    static CONTEXT_BINDINGS: RefCell<HashMap<u32, Vec<CanvasBinding>>> =
        RefCell::new(HashMap::new());
}

/// One gradient created by a realm: the paint-side spec (geometry +
/// stops) under an `Rc`, plus its pin count and its creation order
/// (FIFO position, for the table's bounded-eviction rule).
struct GradientEntry {
    gradient: Rc<CanvasGradient>,
    /// How many style slots currently reference this gradient
    /// (`fill`/`stroke` per canvas state, plus every `save()` snapshot
    /// of them). Diagnosing and re-pinning happens only through
    /// [`PaintStyle`] assignment and [`remove_canvas_context`], so
    /// a pinned gradient can never be evicted out from under a live
    /// style.
    pins: usize,
    /// Insertion sequence, for FIFO tie-breaking at eviction. Monotonic
    /// per table; equal counts keep insertion order.
    seq: u64,
}

/// One realm's gradients: handle -> entry. Handles are dense (`u32`),
/// so [`std::collections::HashMap`] is fine here (the FNV maps in this
/// file are for two-word keys).
struct GradientTable {
    next_handle: u32,
    next_seq: u64,
    gradients: HashMap<u32, GradientEntry>,
}

impl Default for GradientTable {
    fn default() -> Self {
        GradientTable {
            next_handle: 1,
            next_seq: 0,
            gradients: HashMap::new(),
        }
    }
}

thread_local! {
    /// Live gradients per realm, keyed by the JS context id. The JS side
    /// holds no reference into this table; handles brand
    /// `CanvasGradient` wrapper objects, and the table is dropped wholesale
    /// at context teardown ([`remove_canvas_context`]). A realm's table is
    /// capped ([`MAX_GRADIENTS`]) so a `while(true) createLinearGradient()`
    /// loop cannot grow it without bound: once full, creating a new gradient
    /// evicts the oldest **unpinned** entry (a gradient still referenced by
    /// an active style, including through `save()`s, is pinned and never
    /// evicted; a table where every entry is pinned rejects the create with
    /// a `TypeError` instead of growing).
    static GRADIENTS: RefCell<HashMap<u32, GradientTable>> =
        RefCell::new(HashMap::new());
}

/// Gradients retained per realm (see [`GRADIENTS`]).
const MAX_GRADIENTS: usize = 1024;

/// Insert `gradient` into `ctx`'s table, evicting the oldest unpinned
/// entry if the table is at the cap. `Err(())` when the table is at the
/// cap with every entry pinned.
fn gradient_insert(ctx: u32, gradient: CanvasGradient) -> Result<u32, ()> {
    GRADIENTS.with(|g| {
        let mut map = g.borrow_mut();
        let table = map.entry(ctx).or_default();
        if table.gradients.len() >= MAX_GRADIENTS {
            // Oldest unpinned entry, by insertion sequence. Linear scan
            // over at most `MAX_GRADIENTS` entries and only on the exact
            // collision path — never per frame.
            let victim = table
                .gradients
                .iter()
                .filter(|(_, e)| e.pins == 0)
                .min_by_key(|(_, e)| e.seq)
                .map(|(h, _)| *h);
            let Some(victim) = victim else {
                return Err(());
            };
            table.gradients.remove(&victim);
        }
        let handle = table.next_handle;
        table.next_handle = table.next_handle.wrapping_add(1).max(1);
        let seq = table.next_seq;
        table.next_seq += 1;
        table.gradients.insert(
            handle,
            GradientEntry {
                gradient: Rc::new(gradient),
                pins: 0,
                seq,
            },
        );
        Ok(handle)
    })
}

/// Look up `handle` in `ctx`'s table, cloned out as an `Rc` (the table
/// is never borrowed while script runs; the strip expansion runs inside
/// the `STATE` borrow, where no GC can occur — it only records).
fn gradient_of(ctx: u32, handle: u32) -> Option<Rc<CanvasGradient>> {
    GRADIENTS.with(|g| {
        let map = g.borrow();
        let table = map.get(&ctx)?;
        let entry = table.gradients.get(&handle)?;
        Some(Rc::clone(&entry.gradient))
    })
}

/// Adjust `handle`'s pin count in `ctx`'s table by `delta`. Silently
/// clamps at zero: a gradient whose table entry was evicted... cannot
/// happen while pinned (eviction only frees unpinned entries), so the
/// clamp is defensive only.
fn gradient_pin(ctx: u32, handle: u32, delta: i32) {
    GRADIENTS.with(|g| {
        let mut map = g.borrow_mut();
        let Some(table) = map.get_mut(&ctx) else {
            return;
        };
        if let Some(entry) = table.gradients.get_mut(&handle) {
            let v = entry.pins as i64 + i64::from(delta);
            entry.pins = v.max(0) as usize;
        }
    });
}

/// Drop every gradient this context created (the gradient-side
/// counterpart of the bindings, node maps, and registry lists below).
fn remove_gradients_context(ctx: u32) {
    GRADIENTS.with(|g| g.borrow_mut().remove(&ctx));
}

// ---------------------------------------------------------------------------
// CanvasGradient wrapper objects
// ---------------------------------------------------------------------------

/// Resolve a `CanvasGradient` wrapper's brand pair from its hidden
/// properties. `None` for anything that is not one of this module's
/// wrappers (a page-forged object, another host object, or a wrapper
/// whose context table is gone — a stale brand never aliases a live
/// gradient).
fn gradient_brand(heap: &Heap, v: Value) -> Option<(u32, u32)> {
    let Value::Object(obj) = v else {
        return None;
    };
    let ctx_prop = heap.get_property(obj, Wtf8::from_str(GRAD_CTX_KEY))?;
    let Value::Int(ctx) = ctx_prop.value else {
        return None;
    };
    let handle_prop = heap.get_property(obj, Wtf8::from_str(GRAD_KEY))?;
    let Value::Int(handle) = handle_prop.value else {
        return None;
    };
    Some((ctx as u32, handle as u32))
}

/// Build a `CanvasGradient` wrapper object for `(ctx, handle)`:
/// `addColorStop` plus the hidden brand pair. `with_acs` adds the
/// add-color-stop method (absent on the inert rebuilt wrappers the
/// style getter hands back after the original was collected — see
/// [`style_get`]); every signature that can collect passes `true`.
fn build_gradient_wrapper(
    heap: &mut Heap,
    ctx: u32,
    handle: u32,
    with_acs: bool,
    proto: Option<Gc<Object>>,
) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(obj, Value::Object(p));
        }
        heap.define_property_str(
            obj,
            GRAD_CTX_KEY,
            Property {
                value: Value::Int(ctx as i32),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .map_err(|_| NativeError::OutOfMemory)?;
        heap.define_property_str(
            obj,
            GRAD_KEY,
            Property {
                value: Value::Int(handle as i32),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .map_err(|_| NativeError::OutOfMemory)?;
        if with_acs {
            def_native(heap, obj, "addColorStop", n_add_color_stop)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

/// The hidden cache-key under which this context caches the wrapper for
/// `handle` (see [`GRAD_CACHE_PREFIX`]).
fn gradient_cache_key(handle: u32, out: &mut String) {
    out.clear();
    out.push_str(GRAD_CACHE_PREFIX);
    out.push_str("");
    let mut buf = [0u8; 11];
    out.push_str(crate::builtin_object_array::int_to_str(
        handle as i32,
        &mut buf,
    ));
}

/// The CSS-colour parse the solid-style path shares with
/// `addColorStop`'s colour argument: trim, parse, and convert to the
/// paint `Color`. `None` when the string is not a CSS colour.
fn parse_css_color(s: &str) -> Option<Color> {
    bowser_css::parse_css_color(s.trim()).map(|c| Color::rgba8(c.r, c.g, c.b, c.a))
}

/// `ctx.createLinearGradient(x0, y0, x1, y1)` (WHATWG: the returned
/// object paints with the last stop's colour on a degenerate axis;
/// coordinates are unrestricted doubles and are never rejected here).
fn n_create_linear_gradient(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let mut g = |i: usize| -> Result<f32, NativeError> {
        arg_to_f64(heap, args.get(i).copied().unwrap_or(Value::Undefined)).map(|n| n as f32)
    };
    let [x0, y0, x1, y1] = [g(0)?, g(1)?, g(2)?, g(3)?];
    let ctx = gradient_context_of(heap, this)?;
    let gradient = CanvasGradient::linear(x0, y0, x1, y1);
    mint_wrapper(heap, this, ctx, gradient)
}

/// `ctx.createRadialGradient(cx0, cy0, r0, cx1, cy1, r1)`. Negative
/// radii throw the spec's `IndexSizeError` (an engine `TypeError`
/// carrying the DOM name — see the module docs).
fn n_create_radial_gradient(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let mut g = |i: usize| -> Result<f32, NativeError> {
        arg_to_f64(heap, args.get(i).copied().unwrap_or(Value::Undefined)).map(|n| n as f32)
    };
    let [x0, y0, r0, x1, y1, r1] = [g(0)?, g(1)?, g(2)?, g(3)?, g(4)?, g(5)?];
    let ctx = gradient_context_of(heap, this)?;
    let gradient = CanvasGradient::radial(x0, y0, r0, x1, y1, r1).map_err(|e| {
        err_type(format!(
            "createRadialGradient: {}: {}",
            e.exception_name(),
            e.message()
        ))
    })?;
    mint_wrapper(heap, this, ctx, gradient)
}

/// Insert `gradient` into `ctx`'s table and return its wrapper object,
/// cached on the calling context object under [`GRAD_CACHE_PREFIX`]
/// (read by the style getter, so a gradient still referenced by a style
/// stays reachable and identity-stable).
fn mint_wrapper(
    heap: &mut Heap,
    this: Value,
    ctx: u32,
    gradient: CanvasGradient,
) -> Result<Value, NativeError> {
    let handle = gradient_insert(ctx, gradient).map_err(|()| {
        err_type("createLinearGradient: too many pinned gradients in this context")
    })?;
    let wrapper = build_gradient_wrapper(heap, ctx, handle, true, None)?;
    // Cache the wrapper on the context object so a style-assigned gradient
    // survives wrapper GC: the getter reads this cache first.
    if let Value::Object(robj) = this {
        let mut key = String::new();
        gradient_cache_key(handle, &mut key);
        // Best-effort: an allocation failure here only costs the cache
        // slot; the wrapper itself is rooted by the caller's frame.
        let _ = heap.define_property_str(robj, &key, Property::data(wrapper));
    }
    Ok(wrapper)
}

/// The JS context id behind a drawing-context receiver: the
/// `CTX_KEY` integer this object carries (see
/// [`define_context_object`]). The gradient table is keyed by it, so
/// a wrapper brand is only resolvable inside its own realm.
fn gradient_context_of(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("gradient method called with invalid receiver"));
    };
    match heap.get_property(obj, Wtf8::from_str(crate::bindings::CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(i) => Ok(i as u32),
            _ => Err(err_type("gradient method called with invalid receiver")),
        },
        None => Err(err_type("gradient method called with invalid receiver")),
    }
}

/// `gradient.addColorStop(offset, color)`: validate the offset through
/// the paint module ([`CanvasGradient::add_color_stop`], which throws the
/// spec's `IndexSizeError` semantics), parse the colour string exactly
/// like the solid-style setter, and mutate the table entry. The stops
/// live Rust-side, so this is the one place a gradient changes after
/// creation.
fn n_add_color_stop(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = {
        let Some(brand) = gradient_brand(heap, this) else {
            return Err(err_type("addColorStop called with invalid receiver"));
        };
        brand
    };
    // `ToNumber` may run script: outside every thread-local borrow.
    let offset = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))? as f32;
    let color_str = arg_to_string(heap, args.get(1).copied().unwrap_or(Value::Undefined))?;
    let Some(color) = parse_css_color(&color_str) else {
        // The colour string is parsed exactly like the solid-style
        // path, but a failure here must throw (the spec's addColorStop
        // throws SyntaxError-ish), so this is the one colour path that
        // errors rather than ignoring.
        return Err(NativeError::SyntaxError(format!(
            "addColorStop: '{color_str}' is not a valid CSS colour"
        )));
    };
    GRADIENTS.with(|g| {
        let mut map = g.borrow_mut();
        let Some(table) = map.get_mut(&ctx) else {
            return Err(err_type("addColorStop: gradient context is gone"));
        };
        let Some(entry) = table.gradients.get_mut(&handle) else {
            return Err(err_type("addColorStop: gradient is gone"));
        };
        // `Rc::get_mut`: the strip expansion holds a clone only inside a
        // `record` call, never across an `addColorStop`, so this entry is
        // the unique owner here.
        match Rc::get_mut(&mut entry.gradient) {
            Some(g) => {
                g.add_color_stop(offset, color)
                    .map_err(|e| err_dom(e.exception_name(), e.message(), "addColorStop"))?;
            }
            None => {
                return Err(err_type(
                    "addColorStop: gradient is in use by a drawing operation",
                ));
            }
        }
        Ok(Value::Undefined)
    })
}

/// An engine `TypeError` carrying a DOM exception name (the
/// `createElementNS` convention; see the module docs).
fn err_dom(name: &str, message: &str, api: &str) -> NativeError {
    err_type(format!("{api}: {name}: {message}"))
}

// ---------------------------------------------------------------------------
// Gradient strip expansion
// ---------------------------------------------------------------------------

/// Upper bound on strips recorded for one gradient-covered draw call
/// (module docs). Chosen so a full-bitmap-width ramp is dense enough
/// that adjacent 8-bit colour steps differ by at most a couple of
/// quanta, while a pathological `fill()` of a huge polygon stays
/// bounded: 256 `FillPolygon` commands is the worst case per call.
const MAX_STRIPS: usize = 256;

/// An `(axis, min, max)` cut plan over device space: `axis` is the
/// device coordinate the gradient varies fastest along, and
/// `[min, max)` the strip range the drawing actually covers.
#[derive(Clone, Copy)]
struct StripPlan {
    /// `true`: strips slice the x axis (vertical strips), else y.
    along_x: bool,
    /// First strip's lower bound, in the strip-key coordinate.
    start: f32,
    /// Last strip's upper bound (exclusive): `end - start` is the
    /// drawn extent.
    end: f32,
    /// How many strips: `1..=MAX_STRIPS`.
    strips: usize,
}

/// Sample the device-space extent of `points` along `axis`, ignoring
/// non-finite coordinates (their colour is the first stop's, and a
/// strip whose sample is non-finite records nothing at the raster side
/// anyway; the colour path keeps the never-NaN contract).
#[inline]
fn device_extent(points: &[(f32, f32)], along_x: bool) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &(x, y) in points {
        let v = if along_x { x } else { y };
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
    }
    (min, max)
}

/// Choose the strip axis for `gradient`: the device-space direction
/// along which the gradient's colour changes fastest — for a linear
/// gradient the dominant component of its (transformed) axis vector;
/// for a radial gradient the direction from the centre outward, which
/// is the direction colour changes. `None` when the geometry gives no
/// direction (a degenerate linear axis samples one flat colour, so no
/// strips are needed at all).
fn strip_axis(gradient: &CanvasGradient, ctm: [f32; 6]) -> Option<bool> {
    match gradient_kind_of(gradient) {
        GradientKind::Linear { x0, y0, x1, y1 } => {
            let dx = x1 - x0;
            let dy = y1 - y0;
            if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
                // Degenerate axis: the spec paints the last stop; one
                // sample (the whole shape, one colour) is exact.
                return None;
            }
            let (ux, uy) = ctm_apply_dir(ctm, dx, dy);
            Some(ux.abs() >= uy.abs())
        }
        GradientKind::Radial { x0, y0, r0, r1, .. } => {
            // Colour changes radially from `(x0, y0)`: any direction
            // works, so use the dominant axis of the (transformed)
            // x-axis direction as tie-break; a point-gradient (r0 == r1 == 0)
            // still has a direction (outward), so never `None` here.
            let (ux, uy) = ctm_apply_dir(ctm, 1.0, 0.0);
            let _ = (x0, y0, r0, r1);
            Some(ux.abs() >= uy.abs())
        }
    }
}

/// Apply the CTM to a *direction* (translation-insensitive: the
/// affine half only, no `e`/`f`).
#[inline]
fn ctm_apply_dir(ctm: [f32; 6], x: f32, y: f32) -> (f32, f32) {
    let [a, b, c, d, _, _] = ctm;
    (a * x + c * y, b * x + d * y)
}

/// The paint-side geometry, via the public accessor.
fn gradient_kind_of(g: &CanvasGradient) -> GradientKind {
    g.kind()
}

/// Compute the cut plan for `points` (device space) against
/// `gradient` under `ctm`: which axis to slice, over what extent, and
/// how many strips. Always divides the *whole* extent evenly; strips
/// are a staircase approximation, so even coverage beats caching the
/// colour onto each individual slice.
fn strip_plan(
    points: &[(f32, f32)],
    gradient: &CanvasGradient,
    ctm: [f32; 6],
) -> Option<StripPlan> {
    let along_x = strip_axis(gradient, ctm)?;
    let (start, end) = device_extent(points, along_x);
    if !start.is_finite() || !end.is_finite() || end <= start {
        return None;
    }
    // One strip per pixel of extent, capped.
    let extent_px = end - start;
    let strips = ((extent_px).ceil() as usize).clamp(1, MAX_STRIPS);
    Some(StripPlan {
        along_x,
        start,
        end,
        strips,
    })
    .filter(|p| p.strips > 0)
}

/// The midpoint of the strip covering `[lo, hi)`, for sampling:
/// sampling at the centre of the strip's range keeps the ramp
/// consistent whether strips are 1px or many.
#[inline]
fn strip_mid(lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * 0.5
}

/// Map a device-space sample point back to the gradient's
/// user-space geometry coordinates (the CTM at record time), so
/// `CanvasGradient::sample` sees the coordinates the gradient was
/// defined in. `None` when the CTM is non-invertible (a truly squashed
/// transform): the spec draws nothing there, and this paints nothing.
fn device_to_gradient_space(ctm: [f32; 6], (px, py): (f32, f32)) -> Option<(f32, f32)> {
    let [a, b, c, d, e, f] = ctm;
    let det = a * d - b * c;
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let inv = 1.0 / det;
    let x = px - e;
    let y = py - f;
    Some((inv * (d * x - c * y), inv * (a * y - b * x)))
}

/// Sample `gradient` at the device-space point `(px, py)`, mapping
/// back through `ctm` first (see [`device_to_gradient_space`]).
#[inline]
fn sample_at_device(gradient: &CanvasGradient, ctm: [f32; 6], px: f32, py: f32) -> Option<Color> {
    let (gx, gy) = device_to_gradient_space(ctm, (px, py))?;
    Some(gradient.sample(gx, gy))
}

/// Record one command per strip for a gradient-covered draw.
/// `bounds` are the drawing's device-space corner points (the extent
/// the strips cover); `rect` is `Some` for a device-axis-aligned
/// rectangle to slice into `FillRect` strips (the `fillRect` fast
/// path), and `None` for a general polygon, which is clipped to each
/// strip's slab and recorded as per-strip `FillPolygon`s. Degenerate
/// plans (no strip axis, empty extent) record nothing.
fn record_gradient_strips(
    gradient: &CanvasGradient,
    ctm: [f32; 6],
    bounds: &[(f32, f32)],
    rect: Option<(f32, f32, f32, f32)>,
    record: &mut dyn FnMut(CanvasCommand),
) {
    let Some(plan) = strip_plan(bounds, gradient, ctm) else {
        return;
    };
    if let Some((x, y, w, h)) = rect {
        gradient_strips_into_rects(gradient, ctm, &plan, x, y, w, h, record);
    } else {
        gradient_strips_into_polygons(gradient, ctm, &plan, bounds, record);
    }
}

/// Slice `(x, y, w, h)` into `plan.strips` vertical (or horizontal)
/// strips and record one `FillRect` per strip, sampled at the strip's
/// slab midpoint and the rect's cross-axis midline (device space,
/// mapped back to gradient space for the sample).
#[allow(clippy::too_many_arguments)]
fn gradient_strips_into_rects(
    gradient: &CanvasGradient,
    ctm: [f32; 6],
    plan: &StripPlan,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    record: &mut dyn FnMut(CanvasCommand),
) {
    let step = (plan.end - plan.start) / plan.strips as f32;
    for i in 0..plan.strips {
        let lo = plan.start + step * i as f32;
        let hi = if i + 1 == plan.strips {
            plan.end
        } else {
            plan.start + step * (i + 1) as f32
        };
        // The strip's part of the rect: the slab intersected with the
        // rect's own range on the strip axis, full cross extent.
        let (sx, sy, sw, sh) = if plan.along_x {
            let x0 = x.max(lo);
            let x1 = (x + w).min(hi);
            if x1 <= x0 {
                continue;
            }
            (x0, y, x1 - x0, h)
        } else {
            let y0 = y.max(lo);
            let y1 = (y + h).min(hi);
            if y1 <= y0 {
                continue;
            }
            (x, y0, w, y1 - y0)
        };
        // Sample inside the strip: slab midpoint along the strip axis,
        // the rect's midline across it.
        let (px, py) = if plan.along_x {
            (strip_mid(sx, sx + sw), sy + sh * 0.5)
        } else {
            (sx + sw * 0.5, strip_mid(sy, sy + sh))
        };
        let Some(color) = sample_at_device(gradient, ctm, px, py) else {
            continue;
        };
        record(CanvasCommand::FillRect {
            x: sx,
            y: sy,
            w: sw,
            h: sh,
            color,
        });
    }
}

/// Clip `points` to the slab `[lo, hi)` along the plan axis and record
/// one `FillPolygon` per strip. Sutherland–Hodgman against the two
/// half-planes; a strip whose clipped polygon has fewer than 3 points
/// records nothing (it lies outside the drawing).
fn gradient_strips_into_polygons(
    gradient: &CanvasGradient,
    ctm: [f32; 6],
    plan: &StripPlan,
    points: &[(f32, f32)],
    record: &mut dyn FnMut(CanvasCommand),
) {
    let step = (plan.end - plan.start) / plan.strips as f32;
    for i in 0..plan.strips {
        let lo = plan.start + step * i as f32;
        let hi = if i + 1 == plan.strips {
            plan.end
        } else {
            plan.start + step * (i + 1) as f32
        };
        let clipped = clip_to_slab(points, plan.along_x, lo, hi);
        if clipped.len() < 3 {
            continue;
        }
        // Sample at the strip's slab midpoint, on the polygon's cross-axis
        // midline: the clipped polygon's own cross extent, so concave
        // shapes sample inside their covered area rather than off-shape.
        let (cmin, cmax) = device_extent(&clipped, !plan.along_x);
        if !cmin.is_finite() || !cmax.is_finite() || cmax <= cmin {
            continue;
        }
        let cmid = strip_mid(cmin, cmax);
        let (px, py) = if plan.along_x {
            (strip_mid(lo, hi), cmid)
        } else {
            (cmid, strip_mid(lo, hi))
        };
        let Some(color) = sample_at_device(gradient, ctm, px, py) else {
            continue;
        };
        record(CanvasCommand::FillPolygon {
            points: clipped,
            color,
        });
    }
}

/// Sutherland–Hodgman clip of a polygon against the axis-aligned slab
/// `lo <= v <= hi` (`v` is x or y per `along_x`): two half-plane passes.
fn clip_to_slab(points: &[(f32, f32)], along_x: bool, lo: f32, hi: f32) -> Vec<(f32, f32)> {
    let get = |p: (f32, f32)| -> f32 { if along_x { p.0 } else { p.1 } };
    // Two half-plane passes: `v >= lo`, then `v <= hi`.
    let poly = clip_halfplane(points, &get, lo, true);
    clip_halfplane(&poly, &get, hi, false)
}

/// One Sutherland–Hodgman half-plane pass: keep `v >= bound` when
/// `keep_ge` is true, else `v <= bound`.
fn clip_halfplane(
    points: &[(f32, f32)],
    get: &dyn Fn((f32, f32)) -> f32,
    bound: f32,
    keep_ge: bool,
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(points.len() + 2);
    let n = points.len();
    if n == 0 {
        return out;
    }
    for i in 0..n {
        let cur = points[i];
        let nxt = points[(i + 1) % n];
        let vc = get(cur);
        let vn = get(nxt);
        let (inc, inn) = if keep_ge {
            (vc >= bound, vn >= bound)
        } else {
            (vc <= bound, vn <= bound)
        };
        if inc {
            out.push(cur);
        }
        if inc != inn {
            let t = (bound - vc) / (vn - vc);
            let ix = cur.0 + t * (nxt.0 - cur.0);
            let iy = cur.1 + t * (nxt.1 - cur.1);
            out.push((ix, iy));
        }
    }
    out
}

/// Drop every canvas this JS context created: the state map entries,
/// the paint-side node bindings, the registry lists, and this realm's
/// gradient table. Called from
/// `remove_context` (the realm-teardown counterpart of storage's
/// `remove_storage_context`). Without it the registry — a
/// process-global — would keep every page's drawing alive forever
/// (AGENTS.md's no-unbounded-growth rule).
pub(crate) fn remove_canvas_context(ctx: crate::bindings::ContextId) {
    remove_gradients_context(ctx.0);
    let bindings: Vec<CanvasBinding> =
        CONTEXT_BINDINGS.with(|b| b.borrow_mut().remove(&ctx.0).unwrap_or_default());
    for binding in bindings {
        STATE.with(|s| {
            s.borrow_mut().remove(&binding.node);
        });
        bowser_paint::canvas::remove_node_canvas(binding.node);
        bowser_paint::canvas::registry_remove(binding.id);
    }
}

// ---------------------------------------------------------------------------
// Argument / identity helpers
// ---------------------------------------------------------------------------

/// WebIDL `unrestricted double` for coordinate arguments: `ToNumber`
/// with `ToPrimitive` (hint number) for objects. Non-finite results
/// pass through (commands with non-finite args draw nothing at the
/// raster side, per spec).
fn arg_to_f64(heap: &mut Heap, v: Value) -> Result<f64, NativeError> {
    match v {
        Value::Object(o) => {
            let prim = to_primitive_with_hint(heap, o, PrimitiveHint::Number)?;
            to_number(prim)
        }
        v => to_number(v),
    }
}

/// Resolve the context's canvas element node from its hidden
/// node-handle slot (see [`CTX_NODE_KEY`]).
fn ctx_node(heap: &Heap, this: Value, apis: &WebApis) -> Result<NodeId, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("canvas context called with invalid receiver"));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_NODE_KEY)) {
        Some(p) => match p.value {
            Value::Int(h) => apis
                .node_of_handle(h as u32)
                .ok_or_else(|| err_type("stale canvas node handle")),
            _ => Err(err_type("canvas context called with invalid receiver")),
        },
        None => Err(err_type("canvas context called with invalid receiver")),
    }
}

/// The cached context riding the element wrapper `this`, if a
/// previous `getContext` created one.
fn ctx_2d_of(heap: &Heap, this: Value) -> Option<Value> {
    let Value::Object(obj) = this else {
        return None;
    };
    heap.get_property(obj, Wtf8::from_str(CTX_2D_KEY))
        .map(|property| property.value)
}

/// Bind `node`'s state and `id`, then run `f` against it. Arguments
/// are already converted (script must not run while the state map is
/// borrowed — the thread-local discipline every binding follows).
fn with_ctx_state<T>(
    heap: &mut Heap,
    this: Value,
    f: impl FnOnce(&mut Ctx2dState, CanvasId) -> Result<T, NativeError>,
) -> Result<T, NativeError> {
    let rc = apis_rc(heap, this)?;
    let node = {
        let g = rc.borrow();
        ctx_node(heap, this, &g)?
    };
    let id = node_canvas(node).ok_or_else(|| err_type("canvas context is gone"))?;
    STATE.with(|s| {
        let mut map = s.borrow_mut();
        let st = map
            .get_mut(&node)
            .ok_or_else(|| err_type("canvas context is gone"))?;
        f(st, id)
    })
}

// ---------------------------------------------------------------------------
// getContext
// ---------------------------------------------------------------------------

/// Bitmap size cap, matching the paint side's bake bound
/// ([`bowser_paint::canvas::MAX_CANVAS_BAKE_DIM`]) so the recorded
/// list's `width`/`height` fields stay consistent with the bake.
const MAX_BITMAP_DIM: u32 = bowser_paint::canvas::MAX_CANVAS_BAKE_DIM;

/// HTML's "rules for parsing non-negative integers", simplified to
/// the canvas attribute contract: ASCII digits only, `u32` overflow
/// rejected. (Kept local: `bowser_layout`'s identical helper is
/// private, and this crate does not reach into layout internals.)
fn parse_non_negative_int(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<u32>().ok()
}

/// The canvas element's bitmap size from its `width`/`height`
/// attributes: HTML defaults 300x150 individually, invalid values
/// ignored per axis, capped at [`MAX_BITMAP_DIM`].
fn canvas_bitmap_size(apis: &WebApis, node: NodeId) -> (u32, u32) {
    let doc_rc = apis.live_document().expect("live document");
    let doc = doc_rc.borrow();
    let parse = |name: &str, default: u32| -> u32 {
        match doc.get_attribute(node, name).map(str::trim) {
            Some(v) => parse_non_negative_int(v)
                .map(|n| n.clamp(1, MAX_BITMAP_DIM))
                .unwrap_or(default),
            None => default,
        }
    };
    (parse("width", 300), parse("height", 150))
}

/// `HTMLCanvasElement.getContext(contextType)`: `"2d"` produces a 2D
/// context object; anything else returns `null` (spec: unknown context
/// types are null on a 2D-only element).
pub(crate) fn n_get_context(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let rc = apis_rc(heap, this)?;
    let node = {
        let g = rc.borrow();
        target_node(heap, this, &g)?
    };
    // `ToString` may run script: outside every borrow.
    let ctx_type = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if ctx_type != "2d" {
        return crate::bindings_webgl::try_get_context(heap, this, &ctx_type)
            .map(|ctx| ctx.unwrap_or(Value::Null));
    }
    // Gate to `<canvas>` elements: the shared element prototype carries
    // this native, so a call on a `<div>` resolves a node fine but is
    // not a canvas — `null` per spec.
    {
        let g = rc.borrow();
        let doc_rc = g.live_document()?;
        let doc = doc_rc.borrow();
        match doc.kind(node) {
            NodeKind::Element(el) if el.tag_name == "canvas" => {}
            _ => return Ok(Value::Null),
        }
    }
    let mut g = rc.borrow_mut();
    // Identity: the cached context rides the wrapper.
    if let Some(v) = ctx_2d_of(heap, this) {
        return Ok(v);
    }
    let (w, h) = canvas_bitmap_size(&g, node);
    let id = registry_alloc(w, h);
    set_node_canvas(node, id);
    // Remember the binding for context teardown (see
    // [`remove_canvas_context`]); Rust-heap-only inside the borrow.
    let ctx_id = g.context_id();
    CONTEXT_BINDINGS.with(|b| {
        b.borrow_mut()
            .entry(ctx_id.0)
            .or_default()
            .push(CanvasBinding { node, id });
    });
    // The hidden node slot: mint a fresh handle, exactly like the
    // element wrapper's (see `create_wrapper`). Held under the borrow
    // (Rust-heap-only: no GC allocation while it is held).
    let handle = g.register_node_handle(node);
    drop(g);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    // Build under a temp root: `def_native`/`alloc_str` allocate and
    // the object is unreachable from any root until cached below.
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        define_context_object(heap, obj, handle, ctx_id.0)?;
        Ok::<(), NativeError>(())
    })?;
    // Fresh state (styles/path at defaults), keyed by the node.
    STATE.with(|s| {
        s.borrow_mut().insert(node, Ctx2dState::new(w, h));
    });
    let ctx_obj = Value::Object(obj);
    // Cache on the wrapper (identity on later `getContext` calls).
    if let Value::Object(wrapper) = this {
        heap.define_property_str(wrapper, CTX_2D_KEY, Property::data(ctx_obj))
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    Ok(ctx_obj)
}

/// Wire every method and the style accessors onto a fresh context
/// object. Runs under the wrapper's temp root; `handle` is the node
/// slot minted by the caller, `ctx_id` the registry id every binding
/// on the object resolves `apis_rc` through.
fn define_context_object(
    heap: &mut Heap,
    obj: Gc<Object>,
    handle: u32,
    ctx_id: u32,
) -> Result<(), NativeError> {
    // The context tag: the drawing natives live on the context object
    // (not the element wrapper), so the context carries its own
    // `CTX_KEY` integer — the same slot, the same resolution path
    // every host object uses.
    heap.define_property_str(
        obj,
        crate::bindings::CTX_KEY,
        Property::data(Value::Int(ctx_id as i32)),
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    heap.define_property_str(obj, CTX_NODE_KEY, Property::data(Value::Int(handle as i32)))
        .map_err(|_| NativeError::OutOfMemory)?;
    def_native(heap, obj, "fillRect", n_fill_rect)?;
    def_native(heap, obj, "strokeRect", n_stroke_rect)?;
    def_native(heap, obj, "clearRect", n_clear_rect)?;
    def_native(heap, obj, "beginPath", n_begin_path)?;
    def_native(heap, obj, "moveTo", n_move_to)?;
    def_native(heap, obj, "lineTo", n_line_to)?;
    def_native(heap, obj, "closePath", n_close_path)?;
    def_native(heap, obj, "fill", n_fill)?;
    def_native(heap, obj, "save", n_save)?;
    def_native(heap, obj, "restore", n_restore)?;
    def_native(heap, obj, "translate", n_translate)?;
    def_native(heap, obj, "rotate", n_rotate)?;
    def_native(heap, obj, "scale", n_scale)?;
    def_native(heap, obj, "setTransform", n_set_transform)?;
    def_native(heap, obj, "createLinearGradient", n_create_linear_gradient)?;
    def_native(heap, obj, "createRadialGradient", n_create_radial_gradient)?;
    crate::bindings::def_accessor(heap, obj, "fillStyle", n_fill_style_get, n_fill_style_set)?;
    crate::bindings::def_accessor(
        heap,
        obj,
        "strokeStyle",
        n_stroke_style_get,
        n_stroke_style_set,
    )?;
    crate::bindings::def_accessor(heap, obj, "lineWidth", n_line_width_get, n_line_width_set)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Drawing natives
// ---------------------------------------------------------------------------

/// Convert 4 coordinate args to f32 once (the shared prologue of the
/// rect commands).
#[inline]
fn rect_args(heap: &mut Heap, args: &[Value]) -> Result<[f32; 4], NativeError> {
    let mut g = |i: usize| -> Result<f32, NativeError> {
        arg_to_f64(heap, args.get(i).copied().unwrap_or(Value::Undefined)).map(|n| n as f32)
    };
    Ok([g(0)?, g(1)?, g(2)?, g(3)?])
}

/// `fillRect(x, y, w, h)`: identity CTM records a plain
/// [`CanvasCommand::FillRect`]; a transformed CTM records the four
/// transformed corners as a polygon (rotation-safe). A gradient fill
/// style expands the rect into strips (module docs): the identity-CTM
/// fast path slices the rect itself into per-strip `FillRect`s, and
/// every other transform clips the corner polygon into per-strip
/// `FillPolygon`s.
fn n_fill_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let [x, y, w, h] = rect_args(heap, args)?;
    with_ctx_state(heap, this, |st, id| {
        if let Some(gradient) = active_gradient(&st.fill) {
            if st.ctm_is_identity() {
                let corners = rect_corners(st, x, y, w, h);
                record_gradient_strips(
                    &gradient,
                    st.ctm,
                    &corners,
                    Some((x, y, w, h)),
                    &mut |cmd| st.record(id, cmd),
                );
            } else {
                let pts = rect_corners(st, x, y, w, h);
                record_gradient_strips(&gradient, st.ctm, &pts, None, &mut |cmd| {
                    st.record(id, cmd)
                });
            }
            return Ok(Value::Undefined);
        }
        let color = st.fill.solid_color().unwrap_or(Color::TRANSPARENT);
        if st.ctm_is_identity() {
            st.record(id, CanvasCommand::FillRect { x, y, w, h, color });
        } else {
            let pts = rect_corners(st, x, y, w, h);
            st.record(id, CanvasCommand::FillPolygon { points: pts, color });
        }
        Ok(Value::Undefined)
    })
}

/// The four transformed corners of `(x, y, w, h)` under `st`'s CTM.
fn rect_corners(st: &Ctx2dState, x: f32, y: f32, w: f32, h: f32) -> Vec<(f32, f32)> {
    vec![
        st.transform_point(x, y),
        st.transform_point(x + w, y),
        st.transform_point(x + w, y + h),
        st.transform_point(x, y + h),
    ]
}

/// `strokeRect(x, y, w, h)`: axis-aligned command, corner-translated
/// under a non-identity CTM (documented divergence, module docs). A
/// gradient stroke records the band in ONE colour — sampled at the
/// rect's centre — because the band command carries exactly one
/// colour and v1 has no stroke-outline primitive to subdivide
/// (documented divergence).
fn n_stroke_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let [x, y, w, h] = rect_args(heap, args)?;
    with_ctx_state(heap, this, |st, id| {
        let (tx, ty) = st.transform_point(x, y);
        let color = match active_gradient(&st.stroke) {
            Some(gradient) => sample_at_device(&gradient, st.ctm, tx + w * 0.5, ty + h * 0.5)
                .unwrap_or(Color::TRANSPARENT),
            None => st.stroke.solid_color().unwrap_or(Color::TRANSPARENT),
        };
        st.record(
            id,
            CanvasCommand::StrokeRect {
                x: tx,
                y: ty,
                w,
                h,
                color,
                width: st.line_width,
            },
        );
        Ok(Value::Undefined)
    })
}

/// `clearRect(x, y, w, h)`: corner-translated like `strokeRect`.
fn n_clear_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let [x, y, w, h] = rect_args(heap, args)?;
    with_ctx_state(heap, this, |st, id| {
        let (tx, ty) = st.transform_point(x, y);
        st.record(id, CanvasCommand::ClearRect { x: tx, y: ty, w, h });
        Ok(Value::Undefined)
    })
}

/// `beginPath()`: empty the path.
fn n_begin_path(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    with_ctx_state(heap, this, |st, _id| {
        st.path.clear();
        Ok(Value::Undefined)
    })
}

/// `moveTo(x, y)`: append one transformed point. v1 keeps one point
/// list per `fill()` (the rasterizer fills one polygon), so `moveTo`
/// after a 3+ point contour starts a fresh list (documented
/// divergence: sub-contours are not modeled).
fn n_move_to(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let x = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))? as f32;
    let y = arg_to_f64(heap, args.get(1).copied().unwrap_or(Value::Undefined))? as f32;
    with_ctx_state(heap, this, |st, _id| {
        if st.path.len() >= 3 {
            st.path.clear();
        }
        st.path.push(st.transform_point(x, y));
        Ok(Value::Undefined)
    })
}

/// `lineTo(x, y)`: append a transformed point.
fn n_line_to(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let x = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))? as f32;
    let y = arg_to_f64(heap, args.get(1).copied().unwrap_or(Value::Undefined))? as f32;
    with_ctx_state(heap, this, |st, _id| {
        st.path.push(st.transform_point(x, y));
        Ok(Value::Undefined)
    })
}

/// `closePath()`: API presence only in v1 (the rasterizer fills one
/// polygon; see the divergence notes in the module docs).
fn n_close_path(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    with_ctx_state(heap, this, |_st, _id| Ok(Value::Undefined))
}

/// The gradient behind `style`, cloned out of the table — `None` when
/// the style is solid (the common case) or when the gradient's table
/// entry is gone (context teardown, or an evicted stale brand a page
/// kept around; the fill records nothing, matching the rasterizer's
/// "no geometry" answer for a missing colour).
fn active_gradient(style: &PaintStyle) -> Option<Rc<CanvasGradient>> {
    match style {
        PaintStyle::Solid { .. } => None,
        PaintStyle::Gradient { ctx, handle } => gradient_of(*ctx, *handle),
    }
}

/// `fill()`: record the open path as a polygon command (needs 3+
/// points; fewer draws nothing, per the rasterizer's minimum). A
/// gradient fill style expands the polygon into strips (module docs).
fn n_fill(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    with_ctx_state(heap, this, |st, id| {
        if st.path.len() >= 3 {
            let pts = st.path.clone();
            if let Some(gradient) = active_gradient(&st.fill) {
                record_gradient_strips(&gradient, st.ctm, &pts, None, &mut |cmd| {
                    st.record(id, cmd)
                });
            } else {
                let color = st.fill.solid_color().unwrap_or(Color::TRANSPARENT);
                st.record(id, CanvasCommand::FillPolygon { points: pts, color });
            }
        }
        Ok(Value::Undefined)
    })
}

/// `save()`: push the full drawing state (a gradient style in the
/// snapshot pins the gradient: a pinned gradient can never be evicted
/// out from under a `restore()`d style).
fn n_save(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    with_ctx_state(heap, this, |st, _id| {
        if let PaintStyle::Gradient { ctx, handle } = &st.fill {
            gradient_pin(*ctx, *handle, 1);
        }
        if let PaintStyle::Gradient { ctx, handle } = &st.stroke {
            gradient_pin(*ctx, *handle, 1);
        }
        st.stack.push(SaveSlot {
            ctm: st.ctm,
            fill: st.fill.clone(),
            stroke: st.stroke.clone(),
            line_width: st.line_width,
            path: st.path.clone(),
        });
        Ok(Value::Undefined)
    })
}

/// `restore()`: pop the state stack; a no-op when empty (spec).
fn n_restore(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    with_ctx_state(heap, this, |st, _id| {
        if let Some(slot) = st.stack.pop() {
            st.ctm = slot.ctm;
            st.fill = slot.fill;
            st.stroke = slot.stroke;
            st.line_width = slot.line_width;
            st.path = slot.path;
        }
        Ok(Value::Undefined)
    })
}

/// Translate-multiply `(x, y)` onto the CTM: canvas composes in draw
/// order (`CTM_new = CTM_old · T`, so the translation lands in canvas
/// space — `scale(2) then translate(100)` shifts by 200 on screen,
/// matching browsers).
fn ctm_translate(ctm: [f32; 6], x: f32, y: f32) -> [f32; 6] {
    let [a, b, c, d, e, f] = ctm;
    [a, b, c, d, a * x + c * y + e, b * x + d * y + f]
}

/// `translate(x, y)`.
fn n_translate(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let x = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))? as f32;
    let y = arg_to_f64(heap, args.get(1).copied().unwrap_or(Value::Undefined))? as f32;
    with_ctx_state(heap, this, |st, _id| {
        st.ctm = ctm_translate(st.ctm, x, y);
        Ok(Value::Undefined)
    })
}

/// `rotate(theta)`: pre-multiply the rotation matrix. Non-finite
/// angles are ignored (spec: non-finite transforms are ignored).
fn n_rotate(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let angle = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    with_ctx_state(heap, this, |st, _id| {
        if angle.is_finite() {
            let (s, c) = (angle as f32).sin_cos();
            let [a, b, c2, d, e, f] = st.ctm;
            st.ctm = [
                a * c + c2 * s,
                b * c + d * s,
                a * -s + c2 * c,
                b * -s + d * c,
                e,
                f,
            ];
        }
        Ok(Value::Undefined)
    })
}

/// `scale(x, y)`.
fn n_scale(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let x = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))? as f32;
    let y = arg_to_f64(heap, args.get(1).copied().unwrap_or(Value::Undefined))? as f32;
    with_ctx_state(heap, this, |st, _id| {
        let [a, b, c, d, e, f] = st.ctm;
        st.ctm = [a * x, b * x, c * y, d * y, e, f];
        Ok(Value::Undefined)
    })
}

/// `setTransform(a, b, c, d, e, f)`: replace the CTM. Non-finite
/// values are ignored (spec).
fn n_set_transform(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut g = |i: usize| -> Result<f32, NativeError> {
        arg_to_f64(heap, args.get(i).copied().unwrap_or(Value::Undefined)).map(|n| n as f32)
    };
    let m = [g(0)?, g(1)?, g(2)?, g(3)?, g(4)?, g(5)?];
    with_ctx_state(heap, this, |st, _id| {
        if m.iter().all(|v| v.is_finite()) {
            st.ctm = m;
        }
        Ok(Value::Undefined)
    })
}

// ---------------------------------------------------------------------------
// Style accessors
// ---------------------------------------------------------------------------

/// Which mutating accessor addresses Rust-side state.
#[derive(Clone, Copy)]
enum StyleSlot {
    Fill,
    Stroke,
}

impl StyleSlot {
    /// The slot's current style.
    fn style(self, st: &Ctx2dState) -> &PaintStyle {
        match self {
            StyleSlot::Fill => &st.fill,
            StyleSlot::Stroke => &st.stroke,
        }
    }

    /// The slot's style, mutably.
    fn style_mut(self, st: &mut Ctx2dState) -> &mut PaintStyle {
        match self {
            StyleSlot::Fill => &mut st.fill,
            StyleSlot::Stroke => &mut st.stroke,
        }
    }

    /// Replace the slot's style with `new`, fixing pin counts: the
    /// gradient being replaced (if any) loses one pin, the incoming
    /// one (if any) gains one. Called with no thread-local borrowed —
    /// `style_set` converts its arguments first.
    fn assign(self, st: &mut Ctx2dState, new: PaintStyle) {
        if let PaintStyle::Gradient { ctx, handle } = self.style(st) {
            gradient_pin(*ctx, *handle, -1);
        }
        if let PaintStyle::Gradient { ctx, handle } = &new {
            gradient_pin(*ctx, *handle, 1);
        }
        *self.style_mut(st) = new;
    }
}

/// `fillStyle` getter: the canonical string the setter stored, or the
/// `CanvasGradient` wrapper itself when the slot holds a gradient
/// (spec: the same object that was assigned; rebuilt from the cache
/// if the original was collected).
fn n_fill_style_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    style_get(heap, this, StyleSlot::Fill)
}

/// `strokeStyle` getter.
fn n_stroke_style_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    style_get(heap, this, StyleSlot::Stroke)
}

/// Shared getter for both style slots. A solid style is the canonical
/// string (default `"#000000"` for a fresh context); a gradient style
/// resolves the wrapper through the context object's hidden cache
/// ([`GRAD_CACHE_PREFIX`]), and rebuilds an inert one when the cached
/// wrapper is gone — documented divergence: after GC the read-back is a
/// *new* object without `addColorStop`, so `ctx.fillStyle === g` fails
/// even though drawing still uses the same gradient.
fn style_get(heap: &mut Heap, this: Value, slot: StyleSlot) -> Result<Value, NativeError> {
    // Which kind of value the slot holds, resolved outside every borrow
    // (the rebuild below allocates).
    enum StyleRead {
        Css(String),
        Gradient(u32, u32),
    }
    let read = with_ctx_state(heap, this, |st, _id| {
        Ok(match slot.style(st) {
            PaintStyle::Solid { css, .. } => StyleRead::Css(css.clone()),
            PaintStyle::Gradient { ctx, handle } => StyleRead::Gradient(*ctx, *handle),
        })
    })?;
    match read {
        StyleRead::Css(text) => {
            let s = heap
                .alloc_str(&text)
                .map(Value::Str)
                .map_err(|_| NativeError::OutOfMemory)?;
            Ok(s)
        }
        StyleRead::Gradient(ctx, handle) => gradient_wrapper_value(heap, this, ctx, handle),
    }
}

/// The wrapper object for gradient `(ctx, handle)`, for the style
/// getter: the context object's cache first, then a fresh inert
/// wrapper (no `addColorStop` — a collected gradient cannot be
/// re-stopped; drawing keeps working through the Rust-side table).
fn gradient_wrapper_value(
    heap: &mut Heap,
    ctx_obj: Value,
    ctx: u32,
    handle: u32,
) -> Result<Value, NativeError> {
    let mut key = String::new();
    gradient_cache_key(handle, &mut key);
    if let Value::Object(obj) = ctx_obj
        && let Some(p) = heap.get_property(obj, Wtf8::from_str(&key))
        && matches!(p.value, Value::Object(_))
    {
        return Ok(p.value);
    }
    build_gradient_wrapper(heap, ctx, handle, false, None)
}

/// Shared setter for both style slots: a `CanvasGradient` wrapper
/// (recognized by its brand pair) stores the gradient; anything else
/// is treated as a CSS colour string, and an unparsable value is
/// ignored silently (spec). The solid canonical string is the trimmed
/// input, so the getter reads back exactly what was assigned (browsers
/// serialize normalized forms; keeping the input verbatim is the
/// documented v1 divergence).
fn style_set(
    heap: &mut Heap,
    this: Value,
    slot: StyleSlot,
    v: Value,
) -> Result<Value, NativeError> {
    // A gradient wrapper: brand first (a page object that merely carries
    // the hidden keys but resolves to no table entry reads back as a
    // string and likely parses as nothing — but a *resolvable* brand is
    // authoritative, because handles are unguessable).
    if let Some((ctx, handle)) = gradient_brand(heap, v)
        && gradient_of(ctx, handle).is_some()
    {
        with_ctx_state(heap, this, move |st, _id| {
            slot.assign(st, PaintStyle::Gradient { ctx, handle });
            Ok(Value::Undefined)
        })?;
        return Ok(Value::Undefined);
    }
    let s = crate::bindings::arg_to_string(heap, v)?;
    let s = s.trim().to_string();
    let Some(color) = parse_css_color(&s) else {
        return Ok(Value::Undefined);
    };
    with_ctx_state(heap, this, move |st, _id| {
        slot.assign(st, PaintStyle::Solid { color, css: s });
        Ok(Value::Undefined)
    })
}

/// `fillStyle` setter.
fn n_fill_style_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    style_set(
        heap,
        this,
        StyleSlot::Fill,
        args.first().copied().unwrap_or(Value::Undefined),
    )
}

/// `strokeStyle` setter.
fn n_stroke_style_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    style_set(
        heap,
        this,
        StyleSlot::Stroke,
        args.first().copied().unwrap_or(Value::Undefined),
    )
}

/// `lineWidth` getter.
fn n_line_width_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let w = with_ctx_state(heap, this, |st, _id| Ok(st.line_width as f64))?;
    Ok(Value::Float(w))
}

/// `lineWidth` setter: finite positive only; anything else ignored
/// (spec).
fn n_line_width_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let n = arg_to_f64(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if n.is_finite() && n > 0.0 {
        with_ctx_state(heap, this, move |st, _id| {
            st.line_width = n as f32;
            Ok(Value::Undefined)
        })?;
    }
    Ok(Value::Undefined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{JsInvoker, install_web_apis, web_apis};
    use crate::event_loop::{Clock, EventLoop, FakeClock};
    use bowser_dom::Document;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A no-op invoker: the tests drive natives directly, so nothing
    /// needs real JS execution.
    #[derive(Default)]
    struct RecInvoker;

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            _func: Value,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, crate::bindings::InvokeError> {
            Ok(Value::Undefined)
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: crate::bindings::ContextId,
        doc: Rc<RefCell<Document>>,
    }

    fn setup(html: &str) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock as Rc<dyn Clock>));
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(RecInvoker));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop,
            invoker,
            "Test/1.0",
        )
        .unwrap();
        let apis = web_apis(ctx).expect("context registered");
        let _ = apis;
        Fx {
            heap,
            global,
            ctx,
            doc,
        }
    }

    fn num(v: Value, name: &str) -> f64 {
        match v {
            Value::Int(i) => f64::from(i),
            Value::Float(f) => f,
            v => panic!("{name} not a number: {v:?}"),
        }
    }

    fn str_of(v: Value, name: &str) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("{name} not a string: {v:?}"),
        }
    }

    fn canvas_node_of(fx: &mut Fx) -> NodeId {
        let doc = fx.doc.borrow();
        let root = doc.root();
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            if let NodeKind::Element(el) = doc.kind(n)
                && el.tag_name == "canvas"
            {
                return n;
            }
            stack.extend(doc.children(n));
        }
        panic!("no canvas element in the fixture document")
    }

    /// The element wrapper for `id`, built through
    /// `document.getElementById`'s native (the wrapper carries the
    /// context tag every binding resolves).
    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc_val = match fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document property")
            .value
        {
            Value::Object(o) => Value::Object(o),
            v => panic!("document not an object: {v:?}"),
        };
        let id_val = Value::Str(fx.heap.alloc_str(id).unwrap());
        let out = crate::bindings::n_get_element_by_id(&mut fx.heap, doc_val, &[id_val])
            .expect("getElementById");
        match out {
            Value::Object(_) => out,
            v => panic!("element {id} not an object: {v:?}"),
        }
    }

    fn ctx2d(fx: &mut Fx, id: &str) -> Value {
        let el = elem_by_id(fx, id);
        let t = Value::Str(fx.heap.alloc_str("2d").unwrap());
        n_get_context(&mut fx.heap, el, &[t]).expect("getContext('2d')")
    }

    fn native_on(heap: &Heap, this: Value, name: &str) -> crate::value::NativeFn {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        // Methods are data properties; the style slots are accessors —
        // `get_property` sees data only, so probe both slots.
        let v = heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .or_else(|| heap.get_accessor(obj, Wtf8::from_str(name)).map(|a| a.set))
            .expect("method present");
        match v {
            Value::Object(o) => match crate::gc::object_kind(o) {
                ObjectKind::NativeFunction(f) => f,
                v => panic!("{name} not a native: {v:?}"),
            },
            v => panic!("{name} not an object: {v:?}"),
        }
    }

    /// Read an accessor or data property by invoking its getter
    /// natively (test-side mirror of a JS property read).
    fn get_prop(fx: &mut Fx, this: Value, name: &str) -> Value {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        if let Some(p) = fx.heap.get_property(obj, Wtf8::from_str(name)) {
            return p.value;
        }
        let acc = fx
            .heap
            .get_accessor(obj, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("{name} absent"));
        let Value::Object(g) = acc.get else {
            panic!("{name} getter is not an object");
        };
        let f = match crate::gc::object_kind(g) {
            ObjectKind::NativeFunction(f) => f,
            v => panic!("{name} getter not a native: {v:?}"),
        };
        f(&mut fx.heap, this, &[]).unwrap_or_else(|e| panic!("{name} getter failed: {e:?}"))
    }

    /// Invoke a native method by name with numeric args.
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[f64]) -> Value {
        let f = native_on(&fx.heap, this, name);
        let vals: Vec<Value> = args.iter().map(|v| Value::Float(*v)).collect();
        f(&mut fx.heap, this, &vals).expect("call {name}")
    }

    fn set_style(fx: &mut Fx, this: Value, name: &str, color: &str) -> Value {
        let f = native_on(&fx.heap, this, name);
        let v = Value::Str(fx.heap.alloc_str(color).unwrap());
        f(&mut fx.heap, this, &[v]).expect("set {name}")
    }

    #[test]
    fn get_context_2d_creates_identity_and_records() {
        let mut fx =
            setup("<html><body><canvas id='c' width='10' height='20'></canvas></body></html>");
        let ctx = ctx2d(&mut fx, "c");
        assert!(matches!(ctx, Value::Object(_)), "2d context object");
        // Identity: the second getContext call returns the same object.
        let ctx2 = ctx2d(&mut fx, "c");
        assert!(ctx == ctx2, "getContext must be identity-stable");
        // Defaults.
        assert_eq!(
            str_of(get_prop(&mut fx, ctx, "fillStyle"), "fillStyle"),
            "#000000"
        );
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 1.0);
        // fillRect recorded into the registry with the attribute size.
        call(&mut fx, ctx, "fillRect", &[1.0, 2.0, 3.0, 4.0]);
        let node = canvas_node_of(&mut fx);
        let id = bowser_paint::canvas::node_canvas(node).expect("bound canvas id");
        let snapshot = bowser_paint::canvas::registry_get(id).expect("snapshot");
        assert_eq!((snapshot.width, snapshot.height), (10, 20));
        assert_eq!(snapshot.commands.len(), 1);
        assert!(matches!(
            snapshot.commands[0],
            CanvasCommand::FillRect { x, y, w, h, .. } if x == 1.0 && y == 2.0 && w == 3.0 && h == 4.0
        ));
    }

    #[test]
    fn non_canvas_and_unknown_types_return_null() {
        let mut fx = setup("<html><body><div id='d'></div><canvas id='c'></canvas></body></html>");
        let el_c = elem_by_id(&mut fx, "c");
        let div = elem_by_id(&mut fx, "d");
        let t2d = Value::Str(fx.heap.alloc_str("2d").unwrap());
        // A non-canvas element: null.
        assert!(matches!(
            n_get_context(&mut fx.heap, div, &[t2d]),
            Ok(Value::Null)
        ));
        // `"webgl"` is now served by the WebGL binding; an unrelated
        // context type still returns null (both go through
        // `try_get_context` for the non-2d arm).
        let webgl = Value::Str(fx.heap.alloc_str("webgl").unwrap());
        assert!(matches!(
            n_get_context(&mut fx.heap, el_c, &[webgl]),
            Ok(Value::Object(_))
        ));
        let bogus = Value::Str(fx.heap.alloc_str("bogus").unwrap());
        assert!(matches!(
            n_get_context(&mut fx.heap, el_c, &[bogus]),
            Ok(Value::Null)
        ));
        // Missing argument: null (ToString(undefined)).
        assert!(matches!(
            n_get_context(&mut fx.heap, el_c, &[Value::Undefined]),
            Ok(Value::Null)
        ));
    }

    #[test]
    fn styles_read_at_call_time_and_invalid_assignments_ignored() {
        let mut fx =
            setup("<html><body><canvas id='c' width='8' height='8'></canvas></body></html>");
        let ctx = ctx2d(&mut fx, "c");
        // Red fill, then one path fill.
        set_style(&mut fx, ctx, "fillStyle", "#ff0000");
        call(&mut fx, ctx, "beginPath", &[]);
        call(&mut fx, ctx, "moveTo", &[0.0, 0.0]);
        call(&mut fx, ctx, "lineTo", &[8.0, 0.0]);
        call(&mut fx, ctx, "lineTo", &[4.0, 8.0]);
        call(&mut fx, ctx, "fill", &[]);
        // Style changed after the fill: the recorded command keeps red.
        set_style(&mut fx, ctx, "fillStyle", "blue");
        call(&mut fx, ctx, "fillRect", &[0.0, 0.0, 2.0, 2.0]);
        let node = canvas_node_of(&mut fx);
        let id = bowser_paint::canvas::node_canvas(node).unwrap();
        let snapshot = bowser_paint::canvas::registry_get(id).unwrap();
        assert_eq!(snapshot.commands.len(), 2);
        match &snapshot.commands[0] {
            CanvasCommand::FillPolygon { color, .. } => {
                assert_eq!(color, &Color::rgba8(255, 0, 0, 255));
            }
            c => panic!("expected FillPolygon, got {c:?}"),
        }
        match &snapshot.commands[1] {
            CanvasCommand::FillRect { color, .. } => {
                assert_eq!(color, &Color::rgba8(0, 0, 255, 255));
            }
            c => panic!("expected FillRect, got {c:?}"),
        }
        // The getter reads back the string that was set.
        assert_eq!(
            str_of(get_prop(&mut fx, ctx, "fillStyle"), "fillStyle"),
            "blue"
        );
        // An invalid style is ignored silently (spec).
        set_style(&mut fx, ctx, "fillStyle", "not-a-color");
        assert_eq!(
            str_of(get_prop(&mut fx, ctx, "fillStyle"), "fillStyle"),
            "blue"
        );
    }

    #[test]
    fn line_width_validation_and_save_restore() {
        let mut fx =
            setup("<html><body><canvas id='c' width='8' height='8'></canvas></body></html>");
        let ctx = ctx2d(&mut fx, "c");
        call(&mut fx, ctx, "lineWidth", &[5.0]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 5.0);
        // Invalid values ignored (spec): non-positive, NaN.
        call(&mut fx, ctx, "lineWidth", &[-1.0]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 5.0);
        call(&mut fx, ctx, "lineWidth", &[f64::NAN]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 5.0);
        // save / mutate / restore.
        call(&mut fx, ctx, "save", &[]);
        call(&mut fx, ctx, "lineWidth", &[9.0]);
        call(&mut fx, ctx, "translate", &[10.0, 20.0]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 9.0);
        call(&mut fx, ctx, "restore", &[]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 5.0);
        // The CTM returned to identity: a fillRect records its args
        // verbatim.
        call(&mut fx, ctx, "fillRect", &[1.0, 1.0, 1.0, 1.0]);
        let node = canvas_node_of(&mut fx);
        let id = bowser_paint::canvas::node_canvas(node).unwrap();
        let snapshot = bowser_paint::canvas::registry_get(id).unwrap();
        match snapshot.commands.last().expect("recorded") {
            CanvasCommand::FillRect { x, y, .. } => assert_eq!((*x, *y), (1.0, 1.0)),
            c => panic!("expected FillRect, got {c:?}"),
        }
        // An empty restore() is a no-op (spec).
        call(&mut fx, ctx, "restore", &[]);
        assert_eq!(num(get_prop(&mut fx, ctx, "lineWidth"), "lineWidth"), 5.0);
    }

    #[test]
    fn rotate_records_transformed_polygon_for_fill_rect() {
        let mut fx =
            setup("<html><body><canvas id='c' width='16' height='16'></canvas></body></html>");
        let ctx = ctx2d(&mut fx, "c");
        // A +90° rotation turns fillRect's corners into a polygon; the
        // recorded xs are (0, 0, -2, -2) for a 4x2 rect.
        call(&mut fx, ctx, "rotate", &[std::f64::consts::FRAC_PI_2]);
        call(&mut fx, ctx, "fillRect", &[0.0, 0.0, 4.0, 2.0]);
        let node = canvas_node_of(&mut fx);
        let id = bowser_paint::canvas::node_canvas(node).unwrap();
        let snapshot = bowser_paint::canvas::registry_get(id).unwrap();
        match snapshot.commands.last().expect("recorded") {
            CanvasCommand::FillPolygon { points, .. } => {
                // sin(PI/2) is not exactly 1, so compare with tolerance
                // instead of byte equality.
                let close = |a: f32, b: f32| (a - b).abs() < 0.001;
                assert!(
                    points.iter().enumerate().all(|(i, (x, _))| {
                        let want = [0.0f32, 0.0, -2.0, -2.0][i];
                        close(*x, want)
                    }),
                    "rotated xs: {points:?}"
                );
            }
            c => panic!("expected FillPolygon under rotation, got {c:?}"),
        }
    }

    #[test]
    fn clear_rect_records_and_context_teardown_drops_everything() {
        let mut fx =
            setup("<html><body><canvas id='c' width='8' height='8'></canvas></body></html>");
        let ctx = ctx2d(&mut fx, "c");
        call(&mut fx, ctx, "clearRect", &[1.0, 1.0, 2.0, 2.0]);
        let node = canvas_node_of(&mut fx);
        let id = bowser_paint::canvas::node_canvas(node).expect("bound");
        assert!(bowser_paint::canvas::registry_get(id).is_some());
        // Teardown drops the state, the node binding, and the list.
        crate::bindings::remove_context(fx.ctx);
        assert!(bowser_paint::canvas::node_canvas(node).is_none());
        assert!(bowser_paint::canvas::registry_get(id).is_none());
        // A drawing call on the torn-down context errors (no state).
        let f = native_on(&fx.heap, ctx, "fillRect");
        let r = f(&mut fx.heap, ctx, &[Value::Float(0.0); 4]);
        assert!(r.is_err(), "torn-down context must reject drawing");
    }
}
