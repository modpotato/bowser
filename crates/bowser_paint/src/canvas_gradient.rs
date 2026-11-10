//! HTML Canvas 2D gradient backing: pure geometry and colour interpolation
//! for [`createLinearGradient`] and [`createRadialGradient`].
//!
//! [`createLinearGradient`]: https://html.spec.whatwg.org/multipage/canvas.html#dom-context-2d-createlineargradient
//! [`createRadialGradient`]: https://html.spec.whatwg.org/multipage/canvas.html#dom-context-2d-createradialgradient
//!
//! Canvas gradients are a **separate spec path** from CSS gradients
//! ([`crate::gradient`]): a CSS gradient is parsed from a
//! `linear-gradient(...)` string with CSS lengths/angles and painted by
//! the display-list rasterizer, while a canvas gradient is built
//! imperatively from `(x, y, r)` numbers in *bitmap* space and read back
//! per pixel through [`CanvasGradient::sample`]. They share no code and
//! this module deliberately does not import `crate::gradient`.
//!
//! # What this module owns
//!
//! Only the gradient *specification*: which geometry, and which colour
//! stops at which offsets. Rasterizing a gradient is someone else's job.
//!
//! # WIRING (next wave -- nothing here is called yet)
//!
//! `fillStyle = gradient` will be resolved by sampling at *record*
//! time, because [`crate::canvas::CanvasCommand`] carries a fully
//! resolved [`Color`] per drawing command (the spec reads `fillStyle` at
//! call time, so a later `fillStyle` assignment must not recolour an
//! already-recorded `fillRect`). Concretely:
//!
//! ```ignore
//! // bindings_canvas.rs: the context's fill style becomes
//! enum FillStyle { Solid(Color), Gradient(Arc<CanvasGradient>) }
//!
//! // at fillRect()/fill() record time, per covered pixel:
//! let color = gradient.sample(px as f32 + 0.5, py as f32 + 0.5);
//! ```
//!
//! The alternative -- a `CanvasCommand::FillGradient { kind, stops, .. }`
//! variant that the backends rasterize themselves -- keeps the
//! "fully resolved command stream" property that [`crate::canvas`]
//! documents, at the cost of one command per gradient fill instead of
//! per pixel. Either way this module is the only place the gradient
//! math lives, so the choice can be deferred.
//!
//! # Divergences from the Canvas 2D spec
//!
//! * **Straight (non-premultiplied) interpolation.** Stop colours are
//!   lerped per channel in straight RGBA, then packed to RGBA8. The
//!   spec permits either; browsers generally premultiply, which differs
//!   only for a stop pair whose alphas differ: premultiplied fades
//!   toward transparent-black, straight fades toward transparent
//!   *of-the-interpolated-hue*. Straight is chosen because [`Color`] is
//!   packed RGBA8 with no premultiplied representation.
//! * **Radial geometry is the inner-circle distance ratio**, i.e.
//!   `t = (dist((x,y), (x0,y0)) - r0) / (r1 - r0)`. This is exact for
//!   concentric circles. For *non*-concentric circles the HTML spec
//!   solves a cone (a quadratic in `t`); this module ignores the outer
//!   centre `(x1, y1)` and uses the simple ratio. Documented v1 limit;
//!   the common `createRadialGradient(x, y, 0, x, y, r)` form is exact.
//! * **Equal radii (`r0 == r1`)** degenerate to a hard two-colour edge:
//!   the last stop's colour inside the `r0` circle, the first stop's
//!   colour outside it. The spec's cone solution instead renders
//!   nothing (a zero-thickness cone), which would make
//!   `createRadialGradient(x, y, 10, x, y, 10)` draw nothing at all.
//! * **`r1 < r0`** uses the same formula with a negative denominator, so
//!   `t` runs backwards; the result is then clamped to `0..=1`. The
//!   spec's "outside the larger circle" outcome matches, but the
//!   ordering inside the annulus is reversed relative to the spec's
//!   cone. Documented v1 limit.
//! * **Offsets are validated eagerly.** The spec's `addColorStop`
//!   throws `IndexSizeError`; this module returns [`AddStopError`]
//!   carrying the same name so the JS binding can build the
//!   DOMException.
//!
//! # Cost
//!
//! Sampling is allocation-free: stops are kept sorted as they are
//! inserted (stably, so equal offsets keep insertion order), and
//! [`CanvasGradient::sample`] is a binary search plus one lerp. Sampling
//! happens once per painted pixel, so this matters.

use std::fmt;

pub use crate::display_list::Color;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why [`CanvasGradient::radial`] rejected its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateGradientError {
    message: String,
}

impl CreateGradientError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable reason for the rejection.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The DOM exception name the JS binding should throw.
    pub fn exception_name(&self) -> &'static str {
        "IndexSizeError"
    }
}

impl fmt::Display for CreateGradientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid canvas gradient: {}", self.message)
    }
}

impl std::error::Error for CreateGradientError {}

/// Why [`CanvasGradient::add_color_stop`] rejected its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddStopError {
    message: String,
}

impl AddStopError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable reason for the rejection.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The DOM exception name the JS binding should throw.
    pub fn exception_name(&self) -> &'static str {
        "IndexSizeError"
    }
}

impl fmt::Display for AddStopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid canvas gradient colour stop: {}", self.message)
    }
}

impl std::error::Error for AddStopError {}

// ---------------------------------------------------------------------------
// Geometry and stops
// ---------------------------------------------------------------------------

/// The geometry a [`CanvasGradient`] interpolates along, in canvas
/// *bitmap* space (origin top-left, one unit per bitmap pixel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GradientKind {
    /// `createLinearGradient(x0, y0, x1, y1)`: interpolate along the
    /// axis through `(x0, y0)` and `(x1, y1)`.
    Linear { x0: f32, y0: f32, x1: f32, y1: f32 },
    /// `createRadialGradient(x0, y0, r0, x1, y1, r1)`: interpolate
    /// between a start circle and an end circle.
    Radial {
        x0: f32,
        y0: f32,
        r0: f32,
        x1: f32,
        y1: f32,
        r1: f32,
    },
}

/// One colour stop: `color` applies at `offset` along the gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientStop {
    /// Position along the gradient, `0.0..=1.0` inclusive.
    pub offset: f32,
    /// Colour at that position.
    pub color: Color,
}

// ---------------------------------------------------------------------------
// Gradient
// ---------------------------------------------------------------------------

/// A canvas 2D gradient, ready to sample per pixel.
///
/// Stops are held sorted by offset (stably: equal offsets keep insertion
/// order) so [`sample`](Self::sample) never allocates.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasGradient {
    kind: GradientKind,
    /// Sorted by offset; stable for equal offsets.
    stops: Vec<GradientStop>,
}

impl CanvasGradient {
    /// `createLinearGradient(x0, y0, x1, y1)`.
    ///
    /// All coordinates are accepted; a degenerate axis (`x0 == x1 &&
    /// y0 == y1`) is legal and paints the last stop's colour, per the
    /// spec's explicit clause for that case.
    pub fn linear(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            kind: GradientKind::Linear { x0, y0, x1, y1 },
            stops: Vec::new(),
        }
    }

    /// `createRadialGradient(x0, y0, r0, x1, y1, r1)`.
    ///
    /// # Errors
    ///
    /// A negative `r0` or `r1` is rejected: the spec throws
    /// `IndexSizeError` here rather than at fill time. `NaN` radii are
    /// accepted (the spec's `double` arguments are only sign-checked)
    /// and make [`sample`](Self::sample) return the first stop's colour.
    pub fn radial(
        x0: f32,
        y0: f32,
        r0: f32,
        x1: f32,
        y1: f32,
        r1: f32,
    ) -> Result<Self, CreateGradientError> {
        if r0 < 0.0 || r1 < 0.0 {
            return Err(CreateGradientError::new("radii must be non-negative"));
        }
        Ok(Self {
            kind: GradientKind::Radial {
                x0,
                y0,
                r0,
                x1,
                y1,
                r1,
            },
            stops: Vec::new(),
        })
    }

    /// `addColorStop(offset, color)`.
    ///
    /// # Errors
    ///
    /// `offset` must be a finite number in `0.0..=1.0`; anything else
    /// (`NaN`, either infinity, out of range) is an `IndexSizeError` in
    /// the spec and is an [`AddStopError`] here. Duplicate offsets are
    /// allowed -- see [`sample`](Self::sample) for how ties resolve.
    pub fn add_color_stop(&mut self, offset: f32, color: Color) -> Result<(), AddStopError> {
        if !offset.is_finite() || !(0.0..=1.0).contains(&offset) {
            return Err(AddStopError::new("offset must be a finite number in 0..=1"));
        }
        // Insert *after* every existing stop with an offset <= this one:
        // exactly a stable sort by offset, done incrementally so sample()
        // stays allocation-free. Equal offsets therefore keep insertion
        // order.
        let at = self.stops.partition_point(|s| s.offset <= offset);
        self.stops.insert(at, GradientStop { offset, color });
        Ok(())
    }

    /// The gradient's geometry.
    pub fn kind(&self) -> GradientKind {
        self.kind
    }

    /// The colour stops, sorted by offset (stable).
    pub fn stops(&self) -> &[GradientStop] {
        &self.stops
    }

    /// Evaluate the gradient at bitmap-space point `(x, y)`.
    ///
    /// Before the first stop the first colour is painted, after the last
    /// stop the last colour. Between two stops the four channels are
    /// lerped independently in straight (non-premultiplied) RGBA -- see
    /// the module's `# Divergences`.
    ///
    /// A gradient with no stops paints [`Color::TRANSPARENT`]; one with a
    /// single stop paints that colour everywhere.
    ///
    /// `NaN` anywhere in the input or geometry yields the first stop's
    /// colour, so a caller never has to sanitize its pixels.
    pub fn sample(&self, x: f32, y: f32) -> Color {
        let Some(first) = self.stops.first() else {
            return Color::TRANSPARENT;
        };

        let t = match self.kind {
            GradientKind::Linear { x0, y0, x1, y1 } => linear_t(x0, y0, x1, y1, x, y),
            GradientKind::Radial { x0, y0, r0, r1, .. } => radial_t(x0, y0, r0, r1, x, y),
        };

        // NaN t carries NaN geometry or NaN input coordinates; never let
        // it reach a lerp.
        if t.is_nan() {
            return first.color;
        }

        sample_stops(&self.stops, t.clamp(0.0, 1.0))
    }
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Projection parameter of `(px, py)` onto the axis `p0 -> p1`.
///
/// Returns `+INFINITY` for a degenerate axis, which the caller clamps to
/// `1.0` -- i.e. the last stop's colour, per the spec's rule for
/// `x0 == x1 && y0 == y1`.
fn linear_t(p0x: f32, p0y: f32, p1x: f32, p1y: f32, px: f32, py: f32) -> f32 {
    let dx = p1x - p0x;
    let dy = p1y - p0y;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return f32::INFINITY;
    }
    ((px - p0x) * dx + (py - p0y) * dy) / len_sq
}

/// Distance-ratio parameter from the inner circle to the outer one.
///
/// `t = (dist((px,py), (x0,y0)) - r0) / (r1 - r0)`. The outer centre
/// `(x1, y1)` is unused: this is the documented concentric-only
/// approximation (see the module's `# Divergences`).
fn radial_t(x0: f32, y0: f32, r0: f32, r1: f32, px: f32, py: f32) -> f32 {
    let dx = px - x0;
    let dy = py - y0;
    let dist = (dx * dx + dy * dy).sqrt();

    if r0 == r1 {
        // Zero-width cone. The spec renders nothing; we paint a hard
        // edge: last stop inside the circle, first stop outside.
        return if dist < r0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
    }

    (dist - r0) / (r1 - r0)
}

// ---------------------------------------------------------------------------
// Colour helpers (local: display_list's Color is owned by its worker)
// ---------------------------------------------------------------------------

/// Straight-alpha per-channel lerp between two packed colours.
fn lerp_color(from: Color, to: Color, t: f32) -> Color {
    #[inline]
    fn chan(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
    Color::from_f32(
        chan(from.r(), to.r(), t),
        chan(from.g(), to.g(), t),
        chan(from.b(), to.b(), t),
        chan(from.a(), to.a(), t),
    )
}

/// Sample an offset-sorted, non-empty stop list at clamped `t`.
///
/// Ties (`t` exactly on a duplicated offset) resolve to the **first**
/// stop at that offset, i.e. the colour approached from below.
fn sample_stops(stops: &[GradientStop], t: f32) -> Color {
    debug_assert!(!stops.is_empty());

    let last = stops[stops.len() - 1];
    if t <= stops[0].offset {
        return stops[0].color;
    }
    if t >= last.offset {
        return last.color;
    }

    // First index whose offset is >= t. Since t > stops[0].offset and
    // t < last.offset, that index exists and is >= 1.
    let mut lo = 0usize;
    let mut hi = stops.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if stops[mid].offset >= t {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    let right = stops[lo];
    if right.offset == t {
        return right.color;
    }
    // `left.offset < t < right.offset`, so the span is strictly positive
    // -- no division by zero on duplicated offsets.
    let left = stops[lo - 1];
    let local_t = (t - left.offset) / (right.offset - left.offset);
    lerp_color(left.color, right.color, local_t)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Channel tolerance: one 8-bit quantisation step (the crate's ~1e-3
    /// style). Interpolation is compared in 8-bit channel space, so a
    /// match means "differs by at most one step".
    const TOL: f32 = 1.0 / 255.0;

    fn red() -> Color {
        Color::rgba8(255, 0, 0, 255)
    }
    fn lime() -> Color {
        Color::rgba8(0, 255, 0, 255)
    }
    fn blue() -> Color {
        Color::rgba8(0, 0, 255, 255)
    }
    fn white() -> Color {
        Color::rgba8(255, 255, 255, 255)
    }
    fn black() -> Color {
        Color::rgba8(0, 0, 0, 255)
    }

    /// Assert two colours match within `TOL` per channel, with a label.
    #[track_caller]
    fn assert_color(actual: Color, expected: Color, what: &str) {
        let close = (actual.r() - expected.r()).abs() <= TOL
            && (actual.g() - expected.g()).abs() <= TOL
            && (actual.b() - expected.b()).abs() <= TOL
            && (actual.a() - expected.a()).abs() <= TOL;
        assert!(
            close,
            "{what}: expected rgba({}, {}, {}, {}), got rgba({}, {}, {}, {})",
            expected.r8(),
            expected.g8(),
            expected.b8(),
            expected.a8(),
            actual.r8(),
            actual.g8(),
            actual.b8(),
            actual.a8(),
        );
    }

    /// Red at 0.0 -> blue at 1.0 along a 100px horizontal axis.
    fn horizontal_red_blue() -> CanvasGradient {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        g
    }

    // -- constructors -------------------------------------------------------

    #[test]
    fn linear_constructor_keeps_geometry() {
        let g = CanvasGradient::linear(10.0, 20.0, 30.0, 40.0);
        assert_eq!(
            g.kind(),
            GradientKind::Linear {
                x0: 10.0,
                y0: 20.0,
                x1: 30.0,
                y1: 40.0
            }
        );
        assert!(g.stops().is_empty());
    }

    #[test]
    fn radial_rejects_negative_radii() {
        assert!(CanvasGradient::radial(0.0, 0.0, -1.0, 0.0, 0.0, 100.0).is_err());
        assert!(CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, -5.0).is_err());
        assert!(CanvasGradient::radial(0.0, 0.0, -0.1, 0.0, 0.0, -0.2).is_err());
    }

    #[test]
    fn radial_accepts_zero_radius() {
        let g = CanvasGradient::radial(0.0, 0.0, 0.0, 100.0, 100.0, 50.0).unwrap();
        assert!(matches!(g.kind(), GradientKind::Radial { r0: 0.0, .. }));
    }

    #[test]
    fn error_names_are_index_size() {
        let e = CanvasGradient::radial(0.0, 0.0, -1.0, 0.0, 0.0, 1.0).unwrap_err();
        assert_eq!(e.exception_name(), "IndexSizeError");
        assert!(!e.message().is_empty());
        assert!(e.to_string().contains("non-negative"));

        let mut g = CanvasGradient::linear(0.0, 0.0, 1.0, 0.0);
        let e = g.add_color_stop(f32::NAN, red()).unwrap_err();
        assert_eq!(e.exception_name(), "IndexSizeError");
        assert!(!e.message().is_empty());
        assert!(e.to_string().contains("offset"));
    }

    // -- add_color_stop bounds ---------------------------------------------

    #[test]
    fn add_color_stop_accepts_endpoints() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        assert!(g.add_color_stop(0.0, red()).is_ok());
        assert!(g.add_color_stop(0.5, lime()).is_ok());
        assert!(g.add_color_stop(1.0, blue()).is_ok());
        assert_eq!(g.stops().len(), 3);
    }

    #[test]
    fn add_color_stop_rejects_out_of_range() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 1.0, 0.0);
        assert!(g.add_color_stop(-0.01, red()).is_err());
        assert!(g.add_color_stop(1.01, red()).is_err());
        assert!(g.add_color_stop(-1.0, red()).is_err());
        assert!(g.add_color_stop(2.0, red()).is_err());
        // Nothing was recorded by the rejected calls.
        assert!(g.stops().is_empty());
    }

    #[test]
    fn add_color_stop_rejects_nan_and_infinities() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 1.0, 0.0);
        assert!(g.add_color_stop(f32::NAN, red()).is_err());
        assert!(g.add_color_stop(f32::INFINITY, red()).is_err());
        assert!(g.add_color_stop(f32::NEG_INFINITY, red()).is_err());
        assert!(g.stops().is_empty());
    }

    // -- linear sampling ----------------------------------------------------

    #[test]
    fn linear_samples_two_stop_horizontal_axis() {
        let g = horizontal_red_blue();
        assert_color(g.sample(0.0, 0.0), red(), "t=0");
        assert_color(g.sample(25.0, 0.0), Color::rgba8(191, 0, 64, 255), "t=0.25");
        assert_color(g.sample(50.0, 0.0), Color::rgba8(128, 0, 128, 255), "t=0.5");
        assert_color(g.sample(75.0, 0.0), Color::rgba8(64, 0, 191, 255), "t=0.75");
        assert_color(g.sample(100.0, 0.0), blue(), "t=1");
    }

    #[test]
    fn linear_eight_even_samples_across_the_axis() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.0, black()).unwrap();
        g.add_color_stop(1.0, white()).unwrap();
        // Eight samples at 0.125 steps (x = 0, 12.5, ..., 87.5).
        for i in 0..8u8 {
            let x = f32::from(i) * 12.5;
            let v = (255.0 * (f32::from(i) / 8.0)).round() as u8;
            let expected = Color::rgba8(v, v, v, 255);
            assert_color(g.sample(x, 0.0), expected, "grey ramp");
        }
        assert_color(g.sample(100.0, 0.0), white(), "t=1");
    }

    #[test]
    fn linear_clamps_before_first_and_after_last() {
        let g = horizontal_red_blue();
        assert_color(g.sample(-50.0, 0.0), red(), "before start");
        assert_color(g.sample(-0.001, 0.0), red(), "just before start");
        assert_color(g.sample(200.0, 0.0), blue(), "after end");
        assert_color(g.sample(100.001, 0.0), blue(), "just after end");
    }

    #[test]
    fn linear_ignores_off_axis_coordinate() {
        let g = horizontal_red_blue();
        // Every sample on a given x gives the same colour regardless of y.
        assert_color(g.sample(50.0, -10_000.0), g.sample(50.0, 0.0), "y ignored");
        assert_color(g.sample(25.0, 999.0), g.sample(25.0, 0.0), "y ignored");
    }

    #[test]
    fn linear_diagonal_projects_onto_the_axis() {
        // Axis from (0,0) to (100,100): t is the projection onto (1,1)/sqrt2.
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 100.0);
        g.add_color_stop(0.0, black()).unwrap();
        g.add_color_stop(1.0, white()).unwrap();
        // (50,50) projects to t=0.5.
        assert_color(
            g.sample(50.0, 50.0),
            Color::rgba8(128, 128, 128, 255),
            "mid",
        );
        // (25,25) projects to t = (25*100 + 25*100) / 20000 = 0.25.
        assert_color(
            g.sample(25.0, 25.0),
            Color::rgba8(64, 64, 64, 255),
            "quarter",
        );
        // (100,0) projects to t = (100*100 + 0*100) / 20000 = 0.5 -- the
        // projection, not the distance: off-axis points land on the axis.
        assert_color(
            g.sample(100.0, 0.0),
            Color::rgba8(128, 128, 128, 255),
            "off-axis",
        );
    }

    #[test]
    fn linear_degenerate_axis_paints_last_stop() {
        // Spec: if x0==x1 && y0==y1, paint with the last stop's colour.
        let mut g = CanvasGradient::linear(50.0, 50.0, 50.0, 50.0);
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, lime()).unwrap();
        assert_color(g.sample(0.0, 0.0), lime(), "far from point");
        assert_color(g.sample(50.0, 50.0), lime(), "at point");
        assert_color(g.sample(100.0, 100.0), lime(), "other side");
    }

    #[test]
    fn linear_reversed_axis_reverses_gradient() {
        // Axis points right-to-left: x=0 must land on the last stop.
        let mut g = CanvasGradient::linear(100.0, 0.0, 0.0, 0.0);
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        assert_color(g.sample(100.0, 0.0), red(), "start");
        assert_color(g.sample(0.0, 0.0), blue(), "end");
        assert_color(g.sample(50.0, 0.0), Color::rgba8(128, 0, 128, 255), "mid");
    }

    // -- stop ordering ------------------------------------------------------

    #[test]
    fn stops_inserted_out_of_order_sample_correctly() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.5, red()).unwrap();
        g.add_color_stop(0.0, blue()).unwrap();
        // Sorted: blue@0.0, red@0.5. At t=0.25: halfway from blue to red.
        assert_color(
            g.sample(25.0, 0.0),
            Color::rgba8(128, 0, 128, 255),
            "t=0.25",
        );
        assert_color(g.sample(0.0, 0.0), blue(), "t=0");
        assert_color(g.sample(50.0, 0.0), red(), "t=0.5");
        // Past the last stop (0.5) -> red everywhere.
        assert_color(g.sample(90.0, 0.0), red(), "after last");
    }

    #[test]
    fn stops_are_reported_sorted() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(1.0, red()).unwrap();
        g.add_color_stop(0.0, blue()).unwrap();
        g.add_color_stop(0.5, lime()).unwrap();
        let offsets: Vec<f32> = g.stops().iter().map(|s| s.offset).collect();
        assert_eq!(offsets, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn equal_offsets_keep_insertion_order() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.5, red()).unwrap();
        g.add_color_stop(0.5, lime()).unwrap();
        let colors: Vec<Color> = g.stops().iter().map(|s| s.color).collect();
        assert_eq!(colors, vec![red(), lime()], "insertion order preserved");
        // Sampling exactly on the tie takes the first-inserted colour; the
        // second stop never shows because the pair is zero-width.
        assert_color(g.sample(50.0, 0.0), red(), "tie");
        assert_color(g.sample(0.0, 0.0), red(), "tie via clamp");
    }

    #[test]
    fn equal_offsets_between_neighbours_do_not_divide_by_zero() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.0, black()).unwrap();
        g.add_color_stop(0.5, red()).unwrap();
        g.add_color_stop(0.5, lime()).unwrap();
        g.add_color_stop(1.0, white()).unwrap();
        // Just above the duplicated offset must interpolate from the LAST
        // of the two equal-offset stops (lime) toward white, never NaN.
        let c = g.sample(50.001, 0.0);
        assert!(c == c, "no NaN");
        assert!(c.r() < 0.5 && c.g() > 0.4, "from lime toward white: {c:?}");
    }

    // -- radial geometry ----------------------------------------------------

    /// Concentric circles at the origin: white at r=0, black at r=50.
    fn concentric_white_black() -> CanvasGradient {
        let mut g = CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, 50.0).unwrap();
        g.add_color_stop(0.0, white()).unwrap();
        g.add_color_stop(1.0, black()).unwrap();
        g
    }

    #[test]
    fn radial_samples_between_concentric_circles() {
        let g = concentric_white_black();
        assert_color(g.sample(0.0, 0.0), white(), "centre r=0 -> t=0");
        assert_color(
            g.sample(25.0, 0.0),
            Color::rgba8(128, 128, 128, 255),
            "r=25 -> t=0.5",
        );
        assert_color(
            g.sample(0.0, 25.0),
            Color::rgba8(128, 128, 128, 255),
            "same on y axis",
        );
        assert_color(
            g.sample(12.5, 0.0),
            Color::rgba8(191, 191, 191, 255),
            "t=0.25",
        );
        assert_color(g.sample(50.0, 0.0), black(), "r=50 -> t=1");
    }

    #[test]
    fn radial_inside_inner_circle_paints_first_stop() {
        // Inner circle r0=20, outer r1=40: dist < 20 is before the ramp.
        let mut g = CanvasGradient::radial(0.0, 0.0, 20.0, 0.0, 0.0, 40.0).unwrap();
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        assert_color(g.sample(0.0, 0.0), red(), "centre");
        assert_color(g.sample(19.9, 0.0), red(), "just inside inner");
        assert_color(
            g.sample(30.0, 0.0),
            Color::rgba8(128, 0, 128, 255),
            "mid annulus",
        );
        assert_color(g.sample(60.0, 0.0), blue(), "beyond outer");
    }

    #[test]
    fn radial_equal_radius_paints_hard_edge() {
        // Documented divergence: zero-width cone -> last inside, first outside.
        let mut g = CanvasGradient::radial(0.0, 0.0, 30.0, 0.0, 0.0, 30.0).unwrap();
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        assert_color(g.sample(10.0, 0.0), blue(), "inside -> last stop");
        assert_color(g.sample(0.0, 0.0), blue(), "centre -> last stop");
        assert_color(g.sample(50.0, 0.0), red(), "outside -> first stop");
        assert_color(g.sample(30.0, 0.0), red(), "on the circle -> first stop");
    }

    #[test]
    fn radial_outer_smaller_than_inner_reverses_then_clamps() {
        // Documented divergence: t = (d - r0) / (r1 - r0) with r1 < r0.
        let mut g = CanvasGradient::radial(0.0, 0.0, 50.0, 0.0, 0.0, 25.0).unwrap();
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        // d=0: (0-50)/(25-50) = 2.0 -> clamp 1.0 -> last stop.
        assert_color(g.sample(0.0, 0.0), blue(), "centre clamps to last");
        // d=37.5: (37.5-50)/(-25) = 0.5 -> midpoint.
        assert_color(g.sample(37.5, 0.0), Color::rgba8(128, 0, 128, 255), "t=0.5");
        // d=100: (100-50)/(-25) = -2.0 -> clamp 0.0 -> first stop.
        assert_color(g.sample(100.0, 0.0), red(), "far clamps to first");
    }

    #[test]
    fn radial_offset_centre_uses_inner_centre_distance() {
        // Documented divergence: the outer centre (x1,y1) is unused.
        let mut a = CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, 100.0).unwrap();
        a.add_color_stop(0.0, black()).unwrap();
        a.add_color_stop(1.0, white()).unwrap();
        let mut b = CanvasGradient::radial(0.0, 0.0, 0.0, 500.0, 500.0, 100.0).unwrap();
        b.add_color_stop(0.0, black()).unwrap();
        b.add_color_stop(1.0, white()).unwrap();
        for (x, y) in [(0.0, 0.0), (25.0, 0.0), (0.0, 80.0), (60.0, 60.0)] {
            assert_color(b.sample(x, y), a.sample(x, y), "outer centre ignored");
        }
    }

    #[test]
    fn radial_negative_radius_rejected_at_construction() {
        let err = CanvasGradient::radial(0.0, 0.0, -0.5, 10.0, 10.0, 20.0).unwrap_err();
        assert_eq!(err.exception_name(), "IndexSizeError");
    }

    #[test]
    fn radial_accepts_nan_radii_and_samples_first_stop() {
        // Documented rule on `radial`: radii are only sign-checked, so a
        // NaN radius is accepted and `sample` then returns the first
        // stop's colour instead of leaking NaN into a lerp.
        let mut g = CanvasGradient::radial(0.0, 0.0, f32::NAN, 0.0, 0.0, 50.0).unwrap();
        g.add_color_stop(0.0, red()).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        for (x, y) in [(0.0, 0.0), (25.0, 0.0), (1.0e6, -1.0e6)] {
            assert_color(g.sample(x, y), red(), "NaN r0");
        }

        // Same for a NaN *outer* radius, and for both.
        let mut h = CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, f32::NAN).unwrap();
        h.add_color_stop(0.0, lime()).unwrap();
        h.add_color_stop(1.0, blue()).unwrap();
        assert_color(h.sample(25.0, 0.0), lime(), "NaN r1");

        let mut both = CanvasGradient::radial(0.0, 0.0, f32::NAN, 0.0, 0.0, f32::NAN).unwrap();
        both.add_color_stop(0.0, white()).unwrap();
        both.add_color_stop(1.0, black()).unwrap();
        assert_color(both.sample(25.0, 0.0), white(), "both NaN");
    }

    // -- alpha and colour space --------------------------------------------

    #[test]
    fn alpha_midpoint_lerps_exactly() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.0, Color::rgba8(255, 0, 0, 255)).unwrap();
        g.add_color_stop(1.0, Color::rgba8(0, 255, 0, 0)).unwrap();
        // Straight alpha: r 255->0, g 0->255, a 255->0, all at 0.5.
        assert_color(
            g.sample(50.0, 0.0),
            Color::rgba8(128, 128, 0, 128),
            "straight-alpha midpoint",
        );
    }

    #[test]
    fn alpha_is_interpolated_independently_of_rgb() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 10.0, 0.0);
        g.add_color_stop(0.0, Color::rgba8(0, 0, 0, 255)).unwrap();
        g.add_color_stop(1.0, Color::rgba8(0, 0, 0, 0)).unwrap();
        let c = g.sample(5.0, 0.0);
        assert_eq!((c.r8(), c.g8(), c.b8()), (0, 0, 0), "rgb untouched");
        assert!((c.a() - 0.5).abs() <= TOL, "alpha midpoint, got {}", c.a8());
    }

    // -- degenerate inputs --------------------------------------------------

    #[test]
    fn no_stops_paints_transparent() {
        let g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        assert_eq!(g.sample(50.0, 0.0), Color::TRANSPARENT);
        let g = CanvasGradient::radial(0.0, 0.0, 1.0, 0.0, 0.0, 2.0).unwrap();
        assert_eq!(g.sample(1.0, 0.0), Color::TRANSPARENT);
    }

    #[test]
    fn single_stop_paints_everywhere() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.5, Color::rgba8(100, 150, 200, 128))
            .unwrap();
        for x in [-1.0e6, 0.0, 50.0, 100.0, 1.0e6] {
            assert_eq!(
                g.sample(x, 0.0),
                Color::rgba8(100, 150, 200, 128),
                "single stop at x={x}"
            );
        }
        let mut r = CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, 10.0).unwrap();
        r.add_color_stop(0.9, lime()).unwrap();
        assert_eq!(r.sample(1.0, 1.0), lime());
    }

    #[test]
    fn nan_sample_coordinates_use_first_stop() {
        let mut g = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        g.add_color_stop(0.0, Color::rgba8(10, 20, 30, 255))
            .unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        assert_color(
            g.sample(f32::NAN, 0.0),
            Color::rgba8(10, 20, 30, 255),
            "x NaN",
        );
        assert_color(
            g.sample(0.0, f32::NAN),
            Color::rgba8(10, 20, 30, 255),
            "y NaN",
        );
        assert_color(
            g.sample(f32::NAN, f32::NAN),
            Color::rgba8(10, 20, 30, 255),
            "both NaN",
        );
        // A real coordinate still interpolates normally.
        assert_color(g.sample(100.0, 0.0), blue(), "sanity");
    }

    #[test]
    fn nan_geometry_uses_first_stop() {
        let mut g = CanvasGradient::radial(0.0, 0.0, 0.0, f32::NAN, f32::NAN, 50.0).unwrap();
        g.add_color_stop(0.0, Color::rgba8(1, 2, 3, 255)).unwrap();
        g.add_color_stop(1.0, blue()).unwrap();
        // r0=0, r1=50 is well-formed, so this still samples normally...
        assert_color(g.sample(0.0, 0.0), Color::rgba8(1, 2, 3, 255), "centre");
        // ...but a linear gradient with NaN geometry never leaks NaN.
        let mut l = CanvasGradient::linear(f32::NAN, 0.0, 100.0, 0.0);
        l.add_color_stop(0.0, Color::rgba8(1, 2, 3, 255)).unwrap();
        l.add_color_stop(1.0, blue()).unwrap();
        let c = l.sample(50.0, 0.0);
        assert!(c == c, "no NaN colour");
        assert_color(c, Color::rgba8(1, 2, 3, 255), "NaN geometry");
    }

    #[test]
    fn zero_radius_radial_matches_linear_from_centre() {
        let mut r = CanvasGradient::radial(0.0, 0.0, 0.0, 0.0, 0.0, 100.0).unwrap();
        r.add_color_stop(0.0, red()).unwrap();
        r.add_color_stop(1.0, blue()).unwrap();
        let mut l = CanvasGradient::linear(0.0, 0.0, 100.0, 0.0);
        l.add_color_stop(0.0, red()).unwrap();
        l.add_color_stop(1.0, blue()).unwrap();
        for x in [0.0, 10.0, 33.0, 50.0, 75.0, 100.0] {
            assert_color(r.sample(x, 0.0), l.sample(x, 0.0), "radial vs linear");
        }
    }

    #[test]
    fn sample_is_pure_and_repeatable() {
        let g = concentric_white_black();
        let a = g.sample(12.5, 7.0);
        let b = g.sample(12.5, 7.0);
        assert_eq!(a, b, "same input, same output");
        assert_eq!(g.stops().len(), 2, "sampling does not mutate stops");
    }

    /// The module's `# Cost` claim: `sample` is a binary search plus one
    /// lerp and allocates nothing. It runs once per painted pixel, so an
    /// accidental `Vec`/`String` in this path would be per-pixel churn.
    /// Measured with the crate's shared per-thread counting allocator
    /// ([`crate::images::test_alloc::ALLOCATED_BYTES`]).
    #[test]
    fn sample_allocates_nothing() {
        use crate::images::test_alloc::ALLOCATED_BYTES;

        // A stop list long enough that the search loop actually runs, on
        // both geometry kinds.
        let mut linear = CanvasGradient::linear(0.0, 0.0, 100.0, 100.0);
        let mut radial = CanvasGradient::radial(0.0, 0.0, 5.0, 0.0, 0.0, 95.0).unwrap();
        for i in 0..32u8 {
            let offset = f32::from(i) / 31.0;
            let color = Color::rgba8(i * 8, 255 - i * 8, i * 3, 200);
            linear.add_color_stop(offset, color).unwrap();
            radial.add_color_stop(offset, color).unwrap();
        }

        // Warm: the first call touches no lazy state today, but keep the
        // measurement honest if that ever changes.
        let _ = linear.sample(1.0, 1.0);
        let _ = radial.sample(1.0, 1.0);

        let before = ALLOCATED_BYTES.with(|c| c.get());
        let mut acc = 0u32;
        for i in 0..256u32 {
            let x = (i % 16) as f32 * 6.25;
            let y = (i / 16) as f32 * 6.25;
            acc = acc.wrapping_add(u32::from(linear.sample(x, y).r8()));
            acc = acc.wrapping_add(u32::from(radial.sample(x, y).g8()));
        }
        let after = ALLOCATED_BYTES.with(|c| c.get());

        // Keep the samples observable so the loop is not optimized away.
        assert!(acc > 0, "samples were computed");
        assert_eq!(
            after,
            before,
            "sample allocated {} bytes over 512 calls",
            after.saturating_sub(before)
        );
    }
}
