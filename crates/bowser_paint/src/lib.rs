//! Display lists and WebGPU renderer.

pub mod render;

mod borders;

pub mod images;

/// SVG intrinsic dimensions (metadata only; see [`svg::svg_intrinsics`]).
pub mod svg;

mod clip;

mod cpu;

mod text;

mod wgpu_be;

pub use wgpu_be::{WgpuBackend, shutdown_headless_backend};

pub mod display_list;
pub mod filter;
pub mod fonts;
pub mod gradient;

/// HTML5 `<canvas>` 2D shared state: the command list registry JS
/// records into and paint rasterizes from.
pub mod canvas;
/// `CanvasGradient` object representation shared between the JS
/// binding (a page holds the gradient object alive) and recording of
/// fills/strokes that sample it pixel by pixel at record time.
pub mod canvas_gradient;
