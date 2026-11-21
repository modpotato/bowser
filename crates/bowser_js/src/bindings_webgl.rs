//! A deliberately minimal, **non-rendering** `WebGLRenderingContext`.
//!
//! `HTMLCanvasElement.getContext("webgl")` returns `null` in this engine
//! today: `bindings_canvas::n_get_context` only understands `"2d"`. A
//! page that feature-probes WebGL therefore has no way to tell "this
//! build has no GPU backend" from "this build has no WebGL *surface* at
//! all", and libraries that branch on `gl` do not even get far enough to
//! report that gracefully.
//!
//! This module adds the **surface**, not the renderer. It installs:
//!
//! * a global `WebGLRenderingContext` constructor (`length` 0, illegal
//!   to construct — WebGL §2.1), its prototype, and the
//!   `Symbol.toStringTag`, so `Object.prototype.toString.call(gl)` is
//!   `"[object WebGLRenderingContext]"` exactly like the platform's;
//! * the standard constant table on **both** the constructor and the
//!   prototype (non-writable, enumerable, non-configurable — Chrome
//!   verified; `for (const k in gl)` is how shims sniff the table);
//! * `getParameter`, answering a small documented set of defaults and
//!   `null` for everything else;
//! * `getExtension` (always `null`), `getSupportedExtensions` (always an
//!   empty array), `isContextLost` (`false`), `getError` (a drainable
//!   error latch), `getContextAttributes`;
//! * no-op `clear` / `enable` / `disable` / `viewport` / `drawArrays` /
//!   `drawElements` / `clearColor` / `clearDepth` / `scissor` /
//!   `lineWidth` / `depthFunc` / `blendFunc` / `activeTexture`, which
//!   **record** their arguments (so the matching `getParameter` query
//!   answers what the page asked for) and paint nothing.
//!
//! # This is not a renderer, and it does not pretend to be
//!
//! **Nothing drawn through this context reaches the canvas.** There is no
//! GPU backend, no shader compiler, no buffer store, no texture store: a
//! page that calls `clear` then reads the pixels back gets exactly what
//! it had before (whatever the 2D path or the page background painted).
//! The module says so in its own docs, in every relevant method's docs,
//! and in the divergences list below; there is no emulation layer, no
//! "software rasterizer" stub, and no silent success on an operation that
//! cannot be honoured. The point is *honest feature detection*: script
//! can see a WebGL surface exists, read its advertised limits, and then
//! discover on the first real draw that this build is a no-op — rather
//! than crashing on `null`.
//!
//! Feature-detection shims (`WebGL.isWebGLAvailable()`, three.js'
//! `WebGLRenderer` capability probe, `gl.getParameter(gl.VERSION)`) all
//! take this path: they inspect the context object, not the pixels.
//!
//! ## Surface (v1)
//!
//! | Member | Behaviour |
//! | --- | --- |
//! | `getParameter(pname)` | documented defaults for ~20 pnames, `null` otherwise |
//! | `getExtension(name)` | `null`, always |
//! | `getSupportedExtensions()` | `[]`, always |
//! | `isContextLost()` | `false` |
//! | `getError()` | drains the per-context error latch (`NO_ERROR` when empty) |
//! | `getContextAttributes()` | the WebGL default attribute dictionary |
//! | `clear`/`drawArrays`/`drawElements`/… | record arguments, draw nothing |
//! | everything else | **absent** (`typeof gl.createBuffer === "undefined"`) |
//!
//! ## Divergences from the web platform
//!
//! * **No rendering at all.** `clear`, `drawArrays`, `drawElements`,
//!   and the whole pipeline are argument-validating no-ops. Documented
//!   here, in each method, and in [`ContextState`].
//! * **`getParameter` returns plain arrays**, where Chrome returns
//!   `Float32Array`/`Int32Array`/`Uint32Array` views. A plain dense array
//!   supports `length`/indexing/`Array.from` — everything feature probes
//!   do — but `instanceof Float32Array` is `false`. Building real typed
//!   arrays is possible (the engine has them) and is left to a later
//!   pass; a plain array is the honest minimum, not a lie about a GPU.
//! * **Advertised limits are constants, not device queries.** Chrome
//!   reports `MAX_TEXTURE_SIZE` from the driver (8192 on the probe box);
//!   here it is the small [`MAX_TEXTURE_SIZE`] stub value. A page that
//!   trusts it allocates for a card it does not have — but it also never
//!   draws, so nothing overflows.
//! * **State queries report recorded requests, not rasterizer state.**
//!   `getParameter(VIEWPORT)` answers the last `viewport()` call, not
//!   what a GPU would say. That is the only coherent answer for a
//!   context with no GPU; it is also what the arguments mean.
//! * **`getExtension` never returns an object**, including for
//!   `WEBGL_debug_renderer_info` (Chrome returns one). No extension is
//!   implemented, so claiming one exists would be a lie with teeth.
//! * **No `WebGL2RenderingContext`.** `getContext("webgl2")` still
//!   returns `null`.
//! * **The per-context cap throws.** After [`MAX_CONTEXTS`] live WebGL
//!   contexts have been minted, `getContext("webgl")` throws a
//!   `TypeError`; HTML would return `null` when a context cannot be
//!   created. The throw is pinned by a test and keeps a leaking page
//!   from silently accumulating unbounded context state.
//! * **Illegal enums latch an error instead of throwing.** Chrome's
//!   WebGL entry points follow the spec's "generate a WebGL error"
//!   model: `gl.enable(0x9999)` returns normally and the next
//!   `getError()` reports `INVALID_ENUM`. Pinned, since it is the
//!   opposite of the DOM's throwing convention.
//! * **Missing arguments throw a `TypeError`** exactly like WebIDL
//!   ("3 arguments required, but only 2 present"), because that is a
//!   programming error, not a GPU one.
//! * **Forged hidden slots reach only their own context.** The brand is
//!   two hidden NUL-prefixed slots plus a host-table lookup (the
//!   engine-wide convention — page script cannot *see* the keys, and the
//!   values it could forge by hand resolve to whatever context id it
//!   names). The engine has no unforgeable `ObjectKind` tag for this
//!   module to use; every other island carries the same caveat.
//!
//! ## Storage model
//!
//! Per-context state lives in [`HOSTS`] (a thread-local keyed by
//! [`ContextId`]), holding the realm's prototype and one
//! [`ContextState`] per minted context object. `ContextState` is plain
//! old data — a `NodeId`, a handful of numbers, a bitset of enabled
//! capabilities, and the error latch — and **holds no `Gc` handles**:
//! the context object roots itself through the page (the canvas
//! wrapper's hidden cache and the page's own references), exactly like
//! the 2D context object does. A collection can therefore never leave a
//! dangling handle in the table.
//!
//! ## Wiring
//!
//! [`try_get_context`] is the seam used by
//! `bindings_canvas::n_get_context`, which owns the `getContext` method
//! on the shared element prototype and must not be edited from here.
//! Replace its `if ctx_type != "2d" { return Ok(Value::Null); }` arm with
//!
//! ```text
//! return crate::bindings_webgl::try_get_context(heap, this, &ctx_type)
//!     .map(|ctx| ctx.unwrap_or(Value::Null));
//! ```
//!
//! and install this module from `install_web_apis_inner` next to the
//! other islands, plus `remove_webgl_context(id)` in `remove_context`.
//! Until then the surface exists (constructible only by this module's
//! own tests) but no canvas hands one out.
//!
//! The `dead_code` allow below covers exactly that gap: the installer,
//! the seam, and the accessors are all reachable from this module's
//! tests but not yet from `bindings.rs`, so a lib-only build would warn
//! on each of them. Drop the allow in the same commit that lands the
//! wiring (`bindings_canvas`'s `getContext` arm +
//! `install_web_apis_inner`'s install call).

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_dom::NodeId;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, apis_rc, arg_to_string, def_accessor, err_type, target_node,
    with_temp_root,
};
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::js_num;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// The owning [`ContextId`] stamped on a context object: one half of the
/// brand (the other is [`WEBGL_HANDLE_KEY`]). Same `\0`-prefixed shape as
/// `crate::bindings::CTX_KEY`, deliberately a *different* key so a WebGL
/// context cannot be passed to `apis_rc` and resolved as a page wrapper.
const WEBGL_CTX_KEY: &str = "\u{0}bowser:webgl-ctx";

/// The context object's handle inside its [`WebglHost`]: the unforgeable
/// half of the brand (the host table is the only thing that can mint one).
const WEBGL_HANDLE_KEY: &str = "\u{0}bowser:webgl-handle";

/// Hidden cache on the **canvas element wrapper** holding the context
/// object, so repeated `getContext("webgl")` calls are identity-stable
/// (HTML §4.12.5: one context per canvas per type). Mirrors
/// `bindings_canvas`'s `CTX_2D_KEY`.
pub(crate) const WEBGL_CACHE_KEY: &str = "\u{0}bowser:webgl-context";

/// The context types this module answers. Case-**sensitive** — Chrome
/// returns `null` for `"WEBGL"`/`"WebGl"`, pinned in
/// `context_type_is_case_sensitive`.
const CONTEXT_TYPES: [&str; 2] = ["webgl", "experimental-webgl"];

// ---------------------------------------------------------------------------
// Advertised limits (constants, not device queries)
// ---------------------------------------------------------------------------

/// Advertised `MAX_TEXTURE_SIZE`. Chrome reports the driver's value
/// (8192 on the probe box); this is a fixed, modest stub.
const MAX_TEXTURE_SIZE: i32 = 4096;

/// Advertised `MAX_CUBE_MAP_TEXTURE_SIZE`.
const MAX_CUBE_MAP_TEXTURE_SIZE: i32 = 4096;

/// Advertised `MAX_RENDERBUFFER_SIZE`.
const MAX_RENDERBUFFER_SIZE: i32 = 4096;

/// Advertised `MAX_VIEWPORT_DIMS` (both axes).
const MAX_VIEWPORT_DIM: i32 = 4096;

/// Advertised `MAX_VERTEX_ATTRIBS`.
const MAX_VERTEX_ATTRIBS: i32 = 16;

/// Advertised `MAX_TEXTURE_IMAGE_UNITS`.
const MAX_TEXTURE_IMAGE_UNITS: i32 = 8;

/// Advertised `MAX_VERTEX_TEXTURE_IMAGE_UNITS` — `0`, the honest number
/// for a build with no vertex texture fetch, and the value a page's
/// capability fallback path already handles.
const MAX_VERTEX_TEXTURE_IMAGE_UNITS: i32 = 0;

/// Advertised `MAX_COMBINED_TEXTURE_IMAGE_UNITS`.
const MAX_COMBINED_TEXTURE_IMAGE_UNITS: i32 = 8;

/// Advertised `MAX_VERTEX_UNIFORM_VECTORS`.
const MAX_VERTEX_UNIFORM_VECTORS: i32 = 128;

/// Advertised `MAX_VARYING_VECTORS`.
const MAX_VARYING_VECTORS: i32 = 8;

/// Advertised `MAX_FRAGMENT_UNIFORM_VECTORS`.
const MAX_FRAGMENT_UNIFORM_VECTORS: i32 = 64;

/// `VERSION` string. Chrome: `"WebGL 1.0 (OpenGL ES 2.0 Chromium)"`. The
/// suffix names this engine instead of claiming a driver it does not use.
const VERSION_STRING: &str = "WebGL 1.0 (Bowser software stub)";

/// `SHADING_LANGUAGE_VERSION` string. No compiler exists, so nothing in
/// the string promises shaders will build.
const GLSL_VERSION_STRING: &str = "WebGL GLSL ES 1.0 (Bowser software stub)";

/// `VENDOR` string.
const VENDOR_STRING: &str = "Bowser";

/// `RENDERER` string. Deliberately self-describing: a page that logs its
/// renderer gets told this is a stub, not a GPU.
const RENDERER_STRING: &str = "Bowser WebGL stub (no rendering)";

// ---------------------------------------------------------------------------
// Constant table
// ---------------------------------------------------------------------------

/// `(name, value)` for every constant this module publishes, in
/// registration order. Chrome's `WebGLRenderingContext` exposes 300+;
/// this is the subset a capability probe or a simple draw loop touches,
/// with the platform's exact numbering (probed on Chromium 141 — a
/// wrong number is worse than a missing one, so each entry was read off
/// the real object rather than recalled).
pub(crate) const CONSTANTS: &[(&str, i32)] = &[
    // Clearing buffers.
    ("DEPTH_BUFFER_BIT", 0x0000_0100),
    ("STENCIL_BUFFER_BIT", 0x0000_0400),
    ("COLOR_BUFFER_BIT", 0x0000_4000),
    // Drawing primitives.
    ("POINTS", 0x0000),
    ("LINES", 0x0001),
    ("LINE_LOOP", 0x0002),
    ("LINE_STRIP", 0x0003),
    ("TRIANGLES", 0x0004),
    ("TRIANGLE_STRIP", 0x0005),
    ("TRIANGLE_FAN", 0x0006),
    // Blending factors.
    ("ZERO", 0),
    ("ONE", 1),
    ("SRC_COLOR", 0x0300),
    ("ONE_MINUS_SRC_COLOR", 0x0301),
    ("SRC_ALPHA", 0x0302),
    ("ONE_MINUS_SRC_ALPHA", 0x0303),
    ("DST_ALPHA", 0x0304),
    ("ONE_MINUS_DST_ALPHA", 0x0305),
    ("DST_COLOR", 0x0306),
    ("ONE_MINUS_DST_COLOR", 0x0307),
    ("SRC_ALPHA_SATURATE", 0x0308),
    ("CONSTANT_COLOR", 0x8001),
    ("ONE_MINUS_CONSTANT_COLOR", 0x8002),
    ("CONSTANT_ALPHA", 0x8003),
    ("ONE_MINUS_CONSTANT_ALPHA", 0x8004),
    ("BLEND", 0x0BE2),
    ("BLEND_COLOR", 0x8005),
    ("FUNC_ADD", 0x8006),
    ("FUNC_SUBTRACT", 0x800A),
    ("FUNC_REVERSE_SUBTRACT", 0x800B),
    ("BLEND_EQUATION", 0x8009),
    ("BLEND_EQUATION_RGB", 0x8009),
    ("BLEND_EQUATION_ALPHA", 0x883D),
    ("BLEND_DST_RGB", 0x80C8),
    ("BLEND_SRC_RGB", 0x80C9),
    ("BLEND_DST_ALPHA", 0x80CA),
    ("BLEND_SRC_ALPHA", 0x80CB),
    // Buffers.
    ("ARRAY_BUFFER", 0x8892),
    ("ELEMENT_ARRAY_BUFFER", 0x8893),
    ("ARRAY_BUFFER_BINDING", 0x8894),
    ("ELEMENT_ARRAY_BUFFER_BINDING", 0x8895),
    ("STREAM_DRAW", 0x88E0),
    ("STATIC_DRAW", 0x88E4),
    ("DYNAMIC_DRAW", 0x88E8),
    ("BUFFER_SIZE", 0x8764),
    ("BUFFER_USAGE", 0x8765),
    ("CURRENT_VERTEX_ATTRIB", 0x8626),
    // Culling / faces.
    ("CULL_FACE", 0x0B44),
    ("FRONT", 0x0404),
    ("BACK", 0x0405),
    ("FRONT_AND_BACK", 0x0408),
    ("CW", 0x0900),
    ("CCW", 0x0901),
    ("CULL_FACE_MODE", 0x0B45),
    ("FRONT_FACE", 0x0B46),
    // Depth.
    ("DEPTH_RANGE", 0x0B70),
    ("DEPTH_BITS", 0x0D56),
    ("DEPTH_CLEAR_VALUE", 0x0B73),
    ("DEPTH_FUNC", 0x0B74),
    ("DEPTH_TEST", 0x0B71),
    ("DEPTH_WRITEMASK", 0x0B72),
    ("POLYGON_OFFSET_FILL", 0x8037),
    ("POLYGON_OFFSET_FACTOR", 0x8038),
    ("POLYGON_OFFSET_UNITS", 0x2A00),
    // Stencil.
    ("STENCIL_TEST", 0x0B90),
    ("STENCIL_BITS", 0x0D57),
    ("STENCIL_CLEAR_VALUE", 0x0B91),
    ("STENCIL_FUNC", 0x0B92),
    ("STENCIL_FAIL", 0x0B94),
    ("STENCIL_PASS_DEPTH_FAIL", 0x0B95),
    ("STENCIL_PASS_DEPTH_PASS", 0x0B96),
    ("STENCIL_REF", 0x0B97),
    ("STENCIL_VALUE_MASK", 0x0B93),
    ("STENCIL_WRITEMASK", 0x0B98),
    ("STENCIL_BACK_FUNC", 0x8800),
    ("STENCIL_BACK_FAIL", 0x8801),
    ("STENCIL_BACK_PASS_DEPTH_FAIL", 0x8802),
    ("STENCIL_BACK_PASS_DEPTH_PASS", 0x8803),
    ("STENCIL_BACK_REF", 0x8CA3),
    ("STENCIL_BACK_VALUE_MASK", 0x8CA4),
    ("STENCIL_BACK_WRITEMASK", 0x8CA5),
    // Viewport / scissor / colour mask.
    ("VIEWPORT", 0x0BA2),
    ("SCISSOR_BOX", 0x0C10),
    ("SCISSOR_TEST", 0x0C11),
    ("COLOR_CLEAR_VALUE", 0x0C22),
    ("COLOR_WRITEMASK", 0x0C23),
    // Packing.
    ("UNPACK_ALIGNMENT", 0x0CF5),
    ("PACK_ALIGNMENT", 0x0D05),
    // Limits (the pnames `getParameter` knows about).
    ("MAX_TEXTURE_SIZE", 0x0D33),
    ("MAX_VIEWPORT_DIMS", 0x0D3A),
    ("SUBPIXEL_BITS", 0x0D50),
    ("RED_BITS", 0x0D52),
    ("GREEN_BITS", 0x0D53),
    ("BLUE_BITS", 0x0D54),
    ("ALPHA_BITS", 0x0D55),
    ("SAMPLES", 0x80A9),
    ("SAMPLE_BUFFERS", 0x80A8),
    ("MAX_RENDERBUFFER_SIZE", 0x84E8),
    ("MAX_VERTEX_ATTRIBS", 0x8869),
    ("MAX_VERTEX_UNIFORM_VECTORS", 0x8DFB),
    ("MAX_VARYING_VECTORS", 0x8DFC),
    ("MAX_COMBINED_TEXTURE_IMAGE_UNITS", 0x8B4D),
    ("MAX_VERTEX_TEXTURE_IMAGE_UNITS", 0x8B4C),
    ("MAX_TEXTURE_IMAGE_UNITS", 0x8872),
    ("MAX_FRAGMENT_UNIFORM_VECTORS", 0x8DFD),
    ("MAX_CUBE_MAP_TEXTURE_SIZE", 0x851C),
    // Hints and multisample state.
    ("SAMPLE_ALPHA_TO_COVERAGE", 0x809E),
    ("SAMPLE_COVERAGE", 0x80A0),
    ("SAMPLE_COVERAGE_VALUE", 0x80AA),
    ("SAMPLE_COVERAGE_INVERT", 0x80AB),
    ("DITHER", 0x0BD0),
    ("GENERATE_MIPMAP_HINT", 0x8192),
    ("DONT_CARE", 0x1100),
    ("FASTEST", 0x1101),
    ("NICEST", 0x1102),
    // Comparison functions.
    ("NEVER", 0x0200),
    ("LESS", 0x0201),
    ("EQUAL", 0x0202),
    ("LEQUAL", 0x0203),
    ("GREATER", 0x0204),
    ("NOTEQUAL", 0x0205),
    ("GEQUAL", 0x0206),
    ("ALWAYS", 0x0207),
    // Stencil ops.
    ("KEEP", 0x1E00),
    ("REPLACE", 0x1E01),
    ("INCR", 0x1E02),
    ("DECR", 0x1E03),
    ("INVERT", 0x150A),
    ("INCR_WRAP", 0x8507),
    ("DECR_WRAP", 0x8508),
    ("LINE_WIDTH", 0x0B21),
    ("ALIASED_POINT_SIZE_RANGE", 0x846D),
    ("ALIASED_LINE_WIDTH_RANGE", 0x846E),
    // Strings and errors.
    ("VENDOR", 0x1F00),
    ("RENDERER", 0x1F01),
    ("VERSION", 0x1F02),
    ("NO_ERROR", 0),
    ("INVALID_ENUM", 0x0500),
    ("INVALID_VALUE", 0x0501),
    ("INVALID_OPERATION", 0x0502),
    ("OUT_OF_MEMORY", 0x0505),
    ("INVALID_FRAMEBUFFER_OPERATION", 0x0506),
    ("CONTEXT_LOST_WEBGL", 0x9242),
    // Textures.
    ("TEXTURE_2D", 0x0DE1),
    ("TEXTURE", 0x1702),
    ("TEXTURE_CUBE_MAP", 0x8513),
    ("TEXTURE_BINDING_2D", 0x8069),
    ("TEXTURE_BINDING_CUBE_MAP", 0x8514),
    ("ACTIVE_TEXTURE", 0x84E0),
    ("TEXTURE_CUBE_MAP_POSITIVE_X", 0x8515),
    ("TEXTURE_CUBE_MAP_NEGATIVE_X", 0x8516),
    ("TEXTURE_CUBE_MAP_POSITIVE_Y", 0x8517),
    ("TEXTURE_CUBE_MAP_NEGATIVE_Y", 0x8518),
    ("TEXTURE_CUBE_MAP_POSITIVE_Z", 0x8519),
    ("TEXTURE_CUBE_MAP_NEGATIVE_Z", 0x851A),
    // Texture filtering / wrapping.
    ("NEAREST", 0x2600),
    ("LINEAR", 0x2601),
    ("NEAREST_MIPMAP_NEAREST", 0x2700),
    ("LINEAR_MIPMAP_NEAREST", 0x2701),
    ("NEAREST_MIPMAP_LINEAR", 0x2702),
    ("LINEAR_MIPMAP_LINEAR", 0x2703),
    ("CLAMP_TO_EDGE", 0x812F),
    ("MIRRORED_REPEAT", 0x8370),
    ("REPEAT", 0x2901),
    ("TEXTURE_MAG_FILTER", 0x2800),
    ("TEXTURE_MIN_FILTER", 0x2801),
    ("TEXTURE_WRAP_S", 0x2802),
    ("TEXTURE_WRAP_T", 0x2803),
    // Pixel formats and types.
    ("DEPTH_COMPONENT", 0x1902),
    ("ALPHA", 0x1906),
    ("RGB", 0x1907),
    ("RGBA", 0x1908),
    ("LUMINANCE", 0x1909),
    ("LUMINANCE_ALPHA", 0x190A),
    ("UNSIGNED_BYTE", 0x1401),
    ("UNSIGNED_SHORT_4_4_4_4", 0x8033),
    ("UNSIGNED_SHORT_5_5_5_1", 0x8034),
    ("UNSIGNED_SHORT_5_6_5", 0x8363),
    ("BYTE", 0x1400),
    ("SHORT", 0x1402),
    ("UNSIGNED_SHORT", 0x1403),
    ("INT", 0x1404),
    ("UNSIGNED_INT", 0x1405),
    ("FLOAT", 0x1406),
    // Shaders and programs.
    ("FRAGMENT_SHADER", 0x8B30),
    ("VERTEX_SHADER", 0x8B31),
    ("DELETE_STATUS", 0x8B80),
    ("COMPILE_STATUS", 0x8B81),
    ("LINK_STATUS", 0x8B82),
    ("VALIDATE_STATUS", 0x8B83),
    ("ATTACHED_SHADERS", 0x8B85),
    ("ACTIVE_UNIFORMS", 0x8B86),
    ("ACTIVE_ATTRIBUTES", 0x8B89),
    ("SHADING_LANGUAGE_VERSION", 0x8B8C),
    ("CURRENT_PROGRAM", 0x8B8D),
    // Precision.
    ("LOW_FLOAT", 0x8DF0),
    ("MEDIUM_FLOAT", 0x8DF1),
    ("HIGH_FLOAT", 0x8DF2),
    ("LOW_INT", 0x8DF3),
    ("MEDIUM_INT", 0x8DF4),
    ("HIGH_INT", 0x8DF5),
    // Framebuffers and renderbuffers.
    ("FRAMEBUFFER", 0x8D40),
    ("RENDERBUFFER", 0x8D41),
    ("COLOR_ATTACHMENT0", 0x8CE0),
    ("DEPTH_ATTACHMENT", 0x8D00),
    ("STENCIL_ATTACHMENT", 0x8D20),
    ("DEPTH_STENCIL_ATTACHMENT", 0x821A),
    ("DEPTH_COMPONENT16", 0x81A5),
    ("RGBA4", 0x8056),
    ("RGB5_A1", 0x8057),
    ("RGB565", 0x8D62),
    ("DEPTH_STENCIL", 0x84F9),
    ("STENCIL_INDEX8", 0x8D48),
    ("FRAMEBUFFER_COMPLETE", 0x8CD5),
    ("FRAMEBUFFER_INCOMPLETE_ATTACHMENT", 0x8CD6),
    ("FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT", 0x8CD7),
    ("FRAMEBUFFER_INCOMPLETE_DIMENSIONS", 0x8CD9),
    ("FRAMEBUFFER_UNSUPPORTED", 0x8CDD),
    ("FRAMEBUFFER_BINDING", 0x8CA6),
    ("RENDERBUFFER_BINDING", 0x8CA7),
    ("FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE", 0x8CD0),
    ("FRAMEBUFFER_ATTACHMENT_OBJECT_NAME", 0x8CD1),
    ("FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL", 0x8CD2),
    ("FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE", 0x8CD3),
    // Misc / WebGL-specific.
    ("NONE", 0),
    ("UNPACK_FLIP_Y_WEBGL", 0x9240),
    ("UNPACK_PREMULTIPLY_ALPHA_WEBGL", 0x9241),
    ("UNPACK_COLORSPACE_CONVERSION_WEBGL", 0x9243),
    ("BROWSER_DEFAULT_WEBGL", 0x9244),
    ("IMPLEMENTATION_COLOR_READ_FORMAT", 0x8B9B),
    ("IMPLEMENTATION_COLOR_READ_TYPE", 0x8B9A),
];
// ---------------------------------------------------------------------------
// Per-context state (plain data: no `Gc` handles)
// ---------------------------------------------------------------------------

/// Cap on live context objects per page. A page that mints a thousand
/// contexts is either probing (one is enough) or leaking; the cap keeps
/// the host table bounded, the same discipline every island follows
/// (`bindings_blob`'s `MAX_BLOBS`, `bindings_web_locks`'s request cap).
const MAX_CONTEXTS: usize = 64;

/// Everything a `WebGLRenderingContext` knows about itself.
///
/// Plain data only. `node` is a [`NodeId`] (an arena index, not a
/// handle), and there is no `Gc` anywhere — the JS object is rooted by
/// the page, and this record is just the state hanging off it.
#[derive(Clone)]
struct ContextState {
    /// The canvas whose `getContext` minted this context, or `None` when
    /// the context was created directly by a test (there is then no
    /// `canvas` to report and `drawingBufferWidth`/`Height` are `0`).
    node: Option<NodeId>,
    /// The last `viewport(x, y, w, h)` request (WebGL defaults: the
    /// drawing-buffer size, which this module approximates as `0x0`
    /// until a page sets one).
    viewport: [i32; 4],
    /// The last `clearColor(r, g, b, a)` request (WebGL default: all
    /// zero).
    clear_color: [f32; 4],
    /// The last `clearDepth(depth)` request (WebGL default: `1`).
    clear_depth: f64,
    /// The last `lineWidth(w)` request (WebGL default: `1`).
    line_width: f64,
    /// The latched WebGL error, drained by `getError` (`NO_ERROR` when
    /// clean). WebGL's error model is a single sticky slot, not a queue.
    error: u32,
    /// Capabilities turned on with `enable`, as a bitset over the
    /// `(pname, bit)` table [`CAPABILITIES`].
    enabled: u32,
    /// `pixelStorei`'s unpack/pack alignment (WebGL default: `4`).
    unpack_alignment: i32,
    pack_alignment: i32,
}

impl ContextState {
    fn new(node: Option<NodeId>) -> Self {
        ContextState {
            node,
            viewport: [0, 0, 0, 0],
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            line_width: 1.0,
            error: NO_ERROR,
            enabled: 1 << 2, // DITHER, on by default in WebGL
            unpack_alignment: 4,
            pack_alignment: 4,
        }
    }
}

/// The `enable`/`disable` capability table: `(pname, bit)` for every
/// capability this stub tracks. Anything outside it is an illegal enum
/// (spec: `INVALID_ENUM`, see [`record_error`]).
const CAPABILITIES: &[(i32, u32)] = &[
    (0x0B44, 1 << 0), // CULL_FACE
    (0x0B71, 1 << 1), // DEPTH_TEST
    (0x0BD0, 1 << 2), // DITHER
    (0x0B90, 1 << 3), // STENCIL_TEST
    (0x0C11, 1 << 4), // SCISSOR_TEST
    (0x0BE2, 1 << 5), // BLEND
    (0x8037, 1 << 6), // POLYGON_OFFSET_FILL
    (0x809E, 1 << 7), // SAMPLE_ALPHA_TO_COVERAGE
    (0x80A0, 1 << 8), // SAMPLE_COVERAGE
];

/// Per-page WebGL state, keyed by [`ContextId`].
struct WebglHost {
    /// The realm's `WebGLRenderingContext.prototype`, kept so a context
    /// object can be proto-linked without re-deriving it off the global
    /// (the `bindings_abort` / `bindings_blob` arrangement). Rooted
    /// through `global.WebGLRenderingContext.prototype`.
    proto: Gc<Object>,
    /// The global the class was installed on, so `try_get_context` can
    /// resolve `document`/wrapper identity through the page when it
    /// needs to (and so a context's `canvas` accessor has somewhere to
    /// start). Rooted by the engine for the page's lifetime.
    #[allow(dead_code)]
    global: Gc<Object>,
    next_handle: u32,
    /// Minted contexts by handle. `ContextState` holds no `Gc`, so
    /// entries never dangle; they are dropped when the context object
    /// dies with the heap or when [`remove_webgl_context`] runs.
    contexts: HashMap<u32, ContextState>,
}

impl WebglHost {
    fn next_handle(&mut self) -> u32 {
        let h = self.next_handle;
        self.next_handle = if h == u32::MAX { 1 } else { h + 1 };
        h
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, WebglHost>> = RefCell::new(HashMap::new());
}

fn host_of(ctx: u32) -> Option<Gc<Object>> {
    HOSTS.with(|h| h.borrow().get(&ctx).map(|h| h.proto))
}

// ---------------------------------------------------------------------------
// Error constants
// ---------------------------------------------------------------------------

const NO_ERROR: u32 = 0;
const INVALID_ENUM: u32 = 0x0500;
const INVALID_VALUE: u32 = 0x0501;

// ---------------------------------------------------------------------------
// Receiver resolution
// ---------------------------------------------------------------------------

/// Resolve the receiver to `(context id, handle, host proto)`.
///
/// The brand is the **pair** of hidden slots plus a host lookup: a plain
/// object with neither slot, an object carrying a stale handle, and an
/// object naming a context id that was torn down all fail closed with
/// the platform's `Illegal invocation` message.
fn context_of(heap: &Heap, this: Value) -> Result<(u32, u32), NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(illegal_invocation()));
    };
    let ctx = match heap
        .get_property(obj, Wtf8::from_str(WEBGL_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(err_type(illegal_invocation())),
    };
    let handle = match heap
        .get_property(obj, Wtf8::from_str(WEBGL_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(h)) if h > 0 => h as u32,
        _ => return Err(err_type(illegal_invocation())),
    };
    let live = HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        hosts
            .get(&ctx)
            .is_some_and(|h| h.contexts.contains_key(&handle))
    });
    if !live {
        return Err(err_type(illegal_invocation()));
    }
    Ok((ctx, handle))
}

/// Chrome's text for a branded method on the wrong receiver. The engine
/// has no `DOMException` plumbing at these call sites, so it travels in a
/// `TypeError`'s message (the crate-wide convention).
fn illegal_invocation() -> &'static str {
    "Illegal invocation"
}

/// WebIDL's minimum-arity error, worded like Chrome's
/// (`"3 arguments required, but only 2 present"`).
fn arity_error(what: &str, required: usize, present: usize) -> NativeError {
    err_type(format!(
        "Failed to execute '{what}' on 'WebGLRenderingContext': {required} argument{} required, \
         but only {present} present.",
        if required == 1 { "" } else { "s" }
    ))
}

/// Enforce a minimum argument count without converting anything.
fn require_args(what: &str, required: usize, args: &[Value]) -> Result<(), NativeError> {
    if args.len() < required {
        return Err(arity_error(what, required, args.len()));
    }
    Ok(())
}

/// WebIDL `GLenum` — an unsigned 32-bit coercion, no range check (any
/// value is a legal enum at the IDL layer; the *semantic* check is the
/// spec's `INVALID_ENUM` latch).
fn arg_enum(heap: &mut Heap, v: Value) -> Result<i32, NativeError> {
    let n = arg_f64(heap, v)?;
    Ok(to_gl_enum(n))
}

/// The GLenum half of `to_gl_enum`, split out so tests can pin the
/// conversion without a heap.
fn to_gl_enum(n: f64) -> i32 {
    (to_uint32(n)) as i32
}

/// WebIDL `GLint`/`GLsizei` (signed 32-bit).
fn to_gl_int(n: f64) -> i32 {
    if !n.is_finite() {
        return 0;
    }
    // ECMA-262 ToInt32.
    let m = (n.trunc() % 4_294_967_296.0) as i64;
    let m = if m < 0 { m + 4_294_967_296 } else { m };
    if m >= 2_147_483_648 {
        (m - 4_294_967_296) as i32
    } else {
        m as i32
    }
}

/// WebIDL `GLuint` (unsigned 32-bit).
fn to_uint32(n: f64) -> u32 {
    if !n.is_finite() {
        return 0;
    }
    let m = (n.trunc() % 4_294_967_296.0) as i64;
    let m = if m < 0 { m + 4_294_967_296 } else { m };
    m as u32
}

/// WebIDL `GLfloat` — the f32 the value becomes once stored in a
/// uniform/colour slot (hence the `0.1f32` rounding a real context shows
/// through `getParameter(COLOR_CLEAR_VALUE)`).
fn to_gl_float(n: f64) -> f32 {
    n as f32
}

/// `ToNumber` with `ToPrimitive(number)` for objects, matching
/// `bindings_canvas`'s `arg_to_f64`.
fn arg_f64(heap: &mut Heap, v: Value) -> Result<f64, NativeError> {
    match v {
        Value::Object(o) => {
            let prim = crate::builtin_object_array::to_primitive_with_hint(
                heap,
                o,
                crate::builtin_object_array::PrimitiveHint::Number,
            )?;
            to_number(prim)
        }
        v => to_number(v),
    }
}

fn arg_int(heap: &mut Heap, v: Value) -> Result<i32, NativeError> {
    Ok(to_gl_int(arg_f64(heap, v)?))
}

// ---------------------------------------------------------------------------
// Install / teardown
// ---------------------------------------------------------------------------

/// Install `WebGLRenderingContext` on the page's global.
///
/// `ctx` keys the host table: one prototype and one context map per
/// page. `Result<(), ApiError>` reports OOM only.
// WIRING: called from `install_web_apis_inner` in `bindings.rs`, next to
// the other interface installs; `remove_webgl_context(id)` joins
// `remove_context`'s teardown list.
pub fn install_webgl(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    let ctor = new_native_function(heap, "WebGLRenderingContext", n_webgl_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    heap.mark_native_constructor(n_webgl_ctor);
    // Unreachable from any root until it lands on `global`; hold it (and
    // the prototype below) across every allocation.
    let base = heap.protect(Value::Object(ctor));
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary));
    let built = proto.and_then(|proto| build_class(heap, global, ctx, ctor, proto));
    heap.release_temp(base);
    built.map_err(ApiError::from)
}

/// The prototype half of the install plus the global binding, split out
/// so the caller's temporary root covers the constructor across all of
/// it.
fn build_class(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    ctor: Gc<Object>,
    proto: Gc<Object>,
) -> Result<(), AllocError> {
    let base = heap.protect(Value::Object(proto));
    let built = build_proto(heap, global, ctx, ctor, proto);
    heap.release_temp(base);
    built
}

fn build_proto(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    ctor: Gc<Object>,
    proto: Gc<Object>,
) -> Result<(), AllocError> {
    if let Some(op) = heap.object_prototype {
        heap.set_prototype(proto, Value::Object(op));
    }
    heap.define_property_str(
        proto,
        "constructor",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    define_constants(heap, proto)?;
    define_constants(heap, ctor)?;

    // Methods. WebGL entry points are plain writable methods on the
    // prototype (Chrome: `writable`/`enumerable`/`configurable` all true
    // — pinned in `methods_have_webidl_arity_and_are_writable_prototype_members`).
    // Built with `new_native_function` so `name` and `length` are the
    // WebIDL values a feature probe reads (`gl.viewport.length === 4`)
    // rather than whatever the bare `native_val` trampoline leaves.
    for &(name, f, len) in METHODS {
        let func = new_native_function(heap, name, f, len).map_err(|_| AllocError)?;
        heap.define_property_str(proto, name, Property::data(Value::Object(func)))?;
    }

    def_accessor(heap, proto, "canvas", n_canvas_get, n_readonly_set)?;
    def_accessor(
        heap,
        proto,
        "drawingBufferWidth",
        n_drawing_buffer_width_get,
        n_readonly_set,
    )?;
    def_accessor(
        heap,
        proto,
        "drawingBufferHeight",
        n_drawing_buffer_height_get,
        n_readonly_set,
    )?;

    define_tag(heap, proto)?;
    heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
    // The global binding: writable, non-enumerable, configurable (WebIDL
    // §3.6 interface objects; Chrome-verified).
    heap.define_property_str(
        global,
        "WebGLRenderingContext",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;

    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        hosts.retain(|&id, _| id != ctx.0);
        hosts.insert(
            ctx.0,
            WebglHost {
                proto,
                global,
                next_handle: 1,
                contexts: HashMap::new(),
            },
        );
    });
    Ok(())
}

/// `proto[Symbol.toStringTag] = "WebGLRenderingContext"`: non-writable,
/// non-enumerable, configurable (Chrome-verified).
fn define_tag(heap: &mut Heap, proto: Gc<Object>) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag = heap.alloc_str("WebGLRenderingContext")?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// The whole constant table on `target`: non-writable, **enumerable**,
/// non-configurable — the platform's shape, which is what makes
/// `for (const k in gl)` enumerate the table (shims sniff it that way).
fn define_constants(heap: &mut Heap, target: Gc<Object>) -> Result<(), AllocError> {
    for &(name, value) in CONSTANTS {
        define_const(heap, target, name, value)?;
    }
    // `TEXTURE0` … `TEXTURE31` are a contiguous run in the platform table
    // (`TEXTURE0 = 33984`), so they are generated rather than listed.
    for i in 0..32 {
        define_const(heap, target, &format!("TEXTURE{i}"), 33_984 + i)?;
    }
    Ok(())
}

fn define_const(
    heap: &mut Heap,
    target: Gc<Object>,
    name: &str,
    value: i32,
) -> Result<(), AllocError> {
    heap.define_property_str(
        target,
        name,
        Property {
            value: js_num(f64::from(value)),
            writable: false,
            enumerable: true,
            configurable: false,
        },
    )
}

/// Tear down a page's WebGL state: forget the prototype and every
/// context. Context objects already handed to script keep working until
/// their heap dies — but their brand no longer resolves, so every method
/// fails closed with `Illegal invocation` rather than touching a
/// half-dead table (the `bindings_canvas::remove_canvas_context`
/// contract). Safe for an unknown id and idempotent.
pub fn remove_webgl_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}
// ---------------------------------------------------------------------------
// State access
// ---------------------------------------------------------------------------

/// Run `f` against this receiver's [`ContextState`] for a **mutation**.
///
/// The state is deliberately not borrowed across argument conversion or
/// script: every caller converts first, then takes the lock (the
/// `bindings_canvas::with_ctx_state` discipline). `f` must not allocate
/// on the GC heap — use [`snapshot_state`] for reads that build a value.
fn with_state<T>(
    heap: &Heap,
    this: Value,
    f: impl FnOnce(&mut ContextState) -> T,
) -> Result<T, NativeError> {
    let (ctx, handle) = context_of(heap, this)?;
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts
            .get_mut(&ctx)
            .ok_or_else(|| err_type(illegal_invocation()))?;
        let state = host
            .contexts
            .get_mut(&handle)
            .ok_or_else(|| err_type(illegal_invocation()))?;
        Ok(f(state))
    })
}

/// A copy of this receiver's state, taken under a short borrow so the
/// caller can allocate while it reads. `ContextState` is plain data, so
/// the copy is cheap and cannot dangle.
fn snapshot_state(heap: &Heap, this: Value) -> Result<ContextState, NativeError> {
    let (ctx, handle) = context_of(heap, this)?;
    HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        hosts
            .get(&ctx)
            .and_then(|h| h.contexts.get(&handle))
            .cloned()
            .ok_or_else(|| err_type(illegal_invocation()))
    })
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// `new WebGLRenderingContext()` — illegal, per WebGL §2.1. A WebGL
/// context is minted by `HTMLCanvasElement.getContext`, never by script.
fn n_webgl_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type(
        "Failed to construct 'WebGLRenderingContext': Illegal constructor",
    ))
}

// ---------------------------------------------------------------------------
// The method table
// ---------------------------------------------------------------------------

/// Every method installed on the prototype, with its WebIDL arity
/// (`gl.method.length`, which feature probes and testharness' own
/// `idlharness` read). `hint` is the WebGL name of
/// [`n_mipmap_hint_stub`]. Keys are the visible names; the natives
/// enforce the arity themselves, and the installer writes `length` from
/// the third field.
const METHODS: &[(&str, crate::value::NativeFn, u32)] = &[
    ("getParameter", n_get_parameter, 1),
    ("getExtension", n_get_extension, 1),
    ("getSupportedExtensions", n_get_supported_extensions, 0),
    ("isContextLost", n_is_context_lost, 0),
    ("getError", n_get_error, 0),
    ("getContextAttributes", n_get_context_attributes, 0),
    ("clear", n_clear, 1),
    ("clearColor", n_clear_color, 4),
    ("clearDepth", n_clear_depth, 1),
    ("enable", n_enable, 1),
    ("disable", n_disable, 1),
    ("isEnabled", n_is_enabled, 1),
    ("viewport", n_viewport, 4),
    ("scissor", n_scissor, 4),
    ("drawArrays", n_draw_arrays, 3),
    ("drawElements", n_draw_elements, 4),
    ("lineWidth", n_line_width, 1),
    ("depthFunc", n_depth_func, 1),
    ("blendFunc", n_blend_func, 2),
    ("activeTexture", n_active_texture, 1),
    ("pixelStorei", n_pixel_storei, 2),
    ("depthMask", n_depth_mask, 1),
    ("colorMask", n_color_mask, 4),
    ("finish", n_finish, 0),
    ("flush", n_flush, 0),
    ("frontFace", n_front_face, 1),
    ("cullFace", n_cull_face, 1),
    ("depthRange", n_depth_range, 2),
    ("blendColor", n_blend_color, 4),
    ("hint", n_hint, 2),
];

// ---------------------------------------------------------------------------
// Query entry points
// ---------------------------------------------------------------------------

/// `getParameter(pname)`.
///
/// Answers the documented defaults in [`parameter_value`] and `null` for
/// every other pname — Chrome returns `null` for an unknown pname rather
/// than throwing, pinned in `unknown_parameter_reports_null`.
fn n_get_parameter(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("getParameter", 1, args)?;
    let pname = arg_enum(heap, args[0])?;
    let state = snapshot_state(heap, this)?;
    parameter_value(heap, &state, pname)
}

fn n_get_extension(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("getExtension", 1, args)?;
    // `ToString` may run script; do it before touching state.
    let _name = arg_to_string(heap, args[0])?;
    context_of(heap, this)?;
    // No extension is implemented, so every name answers `null` —
    // including `WEBGL_debug_renderer_info`, where Chrome returns an
    // object (documented divergence).
    Ok(Value::Null)
}

fn n_get_supported_extensions(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    context_of(heap, this)?;
    // Honest and empty: an array of names would promise support.
    Ok(Value::Object(heap.new_dense_array()?))
}

fn n_is_context_lost(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    context_of(heap, this)?;
    // The context is never lost, because it never held a device.
    Ok(Value::Bool(false))
}

/// `getError()`: drain the per-context latch, exactly like the GL one.
fn n_get_error(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let err = with_state(heap, this, |s| std::mem::replace(&mut s.error, NO_ERROR))?;
    Ok(js_num(f64::from(err)))
}

/// `getContextAttributes()`: the WebGL 1.0 default attribute dictionary
/// (WebGL §5.2.1).
fn n_get_context_attributes(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    context_of(heap, this)?;
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let default = heap.alloc_str("default")?;
        let fields: [(&str, Value); 10] = [
            ("alpha", Value::Bool(true)),
            ("antialias", Value::Bool(true)),
            ("depth", Value::Bool(true)),
            ("desynchronized", Value::Bool(false)),
            ("failIfMajorPerformanceCaveat", Value::Bool(false)),
            ("powerPreference", Value::Str(default)),
            ("premultipliedAlpha", Value::Bool(true)),
            ("preserveDrawingBuffer", Value::Bool(false)),
            ("stencil", Value::Bool(false)),
            ("xrCompatible", Value::Bool(false)),
        ];
        for (name, value) in fields {
            heap.define_property_str(obj, name, Property::data(value))?;
        }
        Ok::<(), AllocError>(())
    })?;
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// Drawing entry points: validate, record, draw NOTHING
// ---------------------------------------------------------------------------

/// `clear(mask)`. Validates the mask bits and paints **nothing** — this
/// build has no framebuffer to clear (module docs).
fn n_clear(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("clear", 1, args)?;
    context_of(heap, this)?;
    let mask = arg_enum(heap, args[0])?;
    let known = 0x0000_0100 | 0x0000_0400 | 0x0000_4000; // DEPTH | STENCIL | COLOR
    if mask & !known != 0 {
        record_error(heap, this, INVALID_VALUE);
    }
    Ok(Value::Undefined)
}

fn n_clear_color(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("clearColor", 4, args)?;
    let mut c = [0.0f32; 4];
    for (slot, arg) in c.iter_mut().zip(args.iter().take(4)) {
        *slot = to_gl_float(arg_f64(heap, *arg)?);
    }
    with_state(heap, this, |s| s.clear_color = c)?;
    Ok(Value::Undefined)
}

fn n_clear_depth(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("clearDepth", 1, args)?;
    let d = arg_f64(heap, args[0])?;
    with_state(heap, this, |s| s.clear_depth = d)?;
    Ok(Value::Undefined)
}

fn n_enable(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("enable", 1, args)?;
    let cap = arg_enum(heap, args[0])?;
    match CAPABILITIES.iter().find(|(pname, _)| *pname == cap) {
        Some(&(_, bit)) => {
            with_state(heap, this, |s| s.enabled |= bit)?;
        }
        None => record_error(heap, this, INVALID_ENUM),
    }
    Ok(Value::Undefined)
}

fn n_disable(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("disable", 1, args)?;
    let cap = arg_enum(heap, args[0])?;
    match CAPABILITIES.iter().find(|(pname, _)| *pname == cap) {
        Some(&(_, bit)) => {
            with_state(heap, this, |s| s.enabled &= !bit)?;
        }
        None => record_error(heap, this, INVALID_ENUM),
    }
    Ok(Value::Undefined)
}

fn n_is_enabled(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("isEnabled", 1, args)?;
    let cap = arg_enum(heap, args[0])?;
    let Some(&(_, bit)) = CAPABILITIES.iter().find(|(pname, _)| *pname == cap) else {
        // Chrome answers `false` for an illegal enum rather than latching
        // an error (pinned in `is_enabled_on_illegal_enum_is_false`).
        return Ok(Value::Bool(false));
    };
    let on = with_state(heap, this, |s| s.enabled & bit != 0)?;
    Ok(Value::Bool(on))
}

fn n_viewport(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("viewport", 4, args)?;
    let x = arg_int(heap, args[0])?;
    let y = arg_int(heap, args[1])?;
    let w = arg_int(heap, args[2])?;
    let h = arg_int(heap, args[3])?;
    if w < 0 || h < 0 {
        // Chrome: a negative size latches `INVALID_VALUE` and the old
        // viewport survives (pinned in `negative_viewport_size_is_rejected`).
        record_error(heap, this, INVALID_VALUE);
        return Ok(Value::Undefined);
    }
    with_state(heap, this, |s| s.viewport = [x, y, w, h])?;
    Ok(Value::Undefined)
}

fn n_scissor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("scissor", 4, args)?;
    for arg in args.iter().take(4) {
        let _ = arg_int(heap, *arg)?;
    }
    context_of(heap, this)?;
    Ok(Value::Undefined)
}

/// `drawArrays(mode, first, count)`. Validates mode and offsets, then
/// draws **nothing** (no vertex pipeline exists).
fn n_draw_arrays(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("drawArrays", 3, args)?;
    let mode = arg_enum(heap, args[0])?;
    let first = arg_int(heap, args[1])?;
    let count = arg_int(heap, args[2])?;
    context_of(heap, this)?;
    if !(0..=6).contains(&mode) {
        record_error(heap, this, INVALID_ENUM);
    } else if first < 0 || count < 0 {
        record_error(heap, this, INVALID_VALUE);
    }
    Ok(Value::Undefined)
}

/// `drawElements(mode, count, type, offset)`. Same story: validated,
/// never executed.
fn n_draw_elements(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("drawElements", 4, args)?;
    let mode = arg_enum(heap, args[0])?;
    let count = arg_int(heap, args[1])?;
    let ty = arg_enum(heap, args[2])?;
    let _offset = arg_int(heap, args[3])?;
    context_of(heap, this)?;
    if !(0..=6).contains(&mode) {
        record_error(heap, this, INVALID_ENUM);
    } else if count < 0 || !matches!(ty, 0x1401 | 0x1403 | 0x1405) {
        record_error(heap, this, INVALID_VALUE);
    }
    Ok(Value::Undefined)
}

fn n_line_width(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("lineWidth", 1, args)?;
    let w = arg_f64(heap, args[0])?;
    if !(w.is_finite() && w > 0.0) {
        // Chrome latches INVALID_VALUE for 0 and INVALID_ENUM for a
        // negative value (pinned in `line_width_rejects_non_positive`).
        let e = if w >= 0.0 || !w.is_finite() {
            INVALID_VALUE
        } else {
            INVALID_ENUM
        };
        record_error(heap, this, e);
        return Ok(Value::Undefined);
    }
    with_state(heap, this, |s| s.line_width = w)?;
    Ok(Value::Undefined)
}

fn n_depth_func(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("depthFunc", 1, args)?;
    let func = arg_enum(heap, args[0])?;
    context_of(heap, this)?;
    if !(0x0200..=0x0207).contains(&func) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

fn n_blend_func(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("blendFunc", 2, args)?;
    let (src, dst) = (arg_enum(heap, args[0])?, arg_enum(heap, args[1])?);
    context_of(heap, this)?;
    let legal = |f: i32| matches!(f, 0 | 1 | 0x0300..=0x0308 | 0x8001..=0x8004);
    if !legal(src) || !legal(dst) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

fn n_active_texture(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("activeTexture", 1, args)?;
    let unit = arg_enum(heap, args[0])?;
    context_of(heap, this)?;
    // WebGL's legal range is `TEXTURE0 … TEXTURE0 + MAX - 1`; with no
    // texture store the advertised maximum is the whole story.
    if !(33_984..33_984 + MAX_TEXTURE_IMAGE_UNITS).contains(&unit) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

fn n_pixel_storei(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("pixelStorei", 2, args)?;
    let pname = arg_enum(heap, args[0])?;
    let param = arg_int(heap, args[1])?;
    context_of(heap, this)?;
    match pname {
        0x0CF5 => with_state(heap, this, |s| s.unpack_alignment = param)?, // UNPACK_ALIGNMENT
        0x0D05 => with_state(heap, this, |s| s.pack_alignment = param)?,   // PACK_ALIGNMENT
        // UNPACK_FLIP_Y_WEBGL / UNPACK_PREMULTIPLY_ALPHA_WEBGL /
        // UNPACK_COLORSPACE_CONVERSION_WEBGL: stored nowhere, since no
        // upload could consult them.
        0x9240 | 0x9241 | 0x9243 => {}
        _ => record_error(heap, this, INVALID_ENUM),
    }
    Ok(Value::Undefined)
}

fn n_depth_mask(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("depthMask", 1, args)?;
    let _flag = args[0].is_truthy();
    context_of(heap, this)?;
    Ok(Value::Undefined)
}

fn n_color_mask(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("colorMask", 4, args)?;
    for arg in args.iter().take(4) {
        let _ = arg.is_truthy();
    }
    context_of(heap, this)?;
    Ok(Value::Undefined)
}

fn n_finish(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    context_of(heap, this)?;
    // Nothing was ever queued, so there is nothing to wait for.
    Ok(Value::Undefined)
}

fn n_flush(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    context_of(heap, this)?;
    Ok(Value::Undefined)
}

fn n_front_face(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("frontFace", 1, args)?;
    let mode = arg_enum(heap, args[0])?;
    context_of(heap, this)?;
    if !matches!(mode, 0x0900 | 0x0901) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

fn n_cull_face(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("cullFace", 1, args)?;
    let mode = arg_enum(heap, args[0])?;
    context_of(heap, this)?;
    if !matches!(mode, 0x0404 | 0x0405 | 0x0408) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

fn n_depth_range(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("depthRange", 2, args)?;
    let (near, far) = (arg_f64(heap, args[0])?, arg_f64(heap, args[1])?);
    context_of(heap, this)?;
    let _ = (near, far);
    Ok(Value::Undefined)
}

fn n_blend_color(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("blendColor", 4, args)?;
    for arg in args.iter().take(4) {
        let _ = to_gl_float(arg_f64(heap, *arg)?);
    }
    context_of(heap, this)?;
    Ok(Value::Undefined)
}

/// `hint(target, mode)`. Installed as `hint` (see [`METHODS`]).
fn n_hint(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    require_args("hint", 2, args)?;
    let (target, mode) = (arg_enum(heap, args[0])?, arg_enum(heap, args[1])?);
    context_of(heap, this)?;
    if target != 0x8192 || !matches!(mode, 0x1100..=0x1102) {
        record_error(heap, this, INVALID_ENUM);
    }
    Ok(Value::Undefined)
}

/// Latch a WebGL error, keeping the first one (the GL rule: the latch
/// holds until `getError` drains it; later errors do not overwrite an
/// earlier one).
fn record_error(heap: &Heap, this: Value, error: u32) {
    let _ = with_state(heap, this, |s| {
        if s.error == NO_ERROR {
            s.error = error;
        }
    });
}
// ---------------------------------------------------------------------------
// `getParameter` answer table
// ---------------------------------------------------------------------------

/// The `getParameter` answer table: a [`ContextState`] and a pname in, a
/// JS value out.
///
/// Everything here is either a recorded request (viewport, clear colour,
/// enable flags, alignments), a constant from the table above (limits,
/// error codes), or one of the four identifying strings. Nothing is
/// queried from hardware, because there is none — see the module docs.
fn parameter_value(
    heap: &mut Heap,
    state: &ContextState,
    pname: i32,
) -> Result<Value, NativeError> {
    // Constant integer answers first (they need no allocation).
    let int = match pname {
        0x0D33 => Some(MAX_TEXTURE_SIZE),               // MAX_TEXTURE_SIZE
        0x851C => Some(MAX_CUBE_MAP_TEXTURE_SIZE),      // MAX_CUBE_MAP_TEXTURE_SIZE
        0x84E8 => Some(MAX_RENDERBUFFER_SIZE),          // MAX_RENDERBUFFER_SIZE
        0x8869 => Some(MAX_VERTEX_ATTRIBS),             // MAX_VERTEX_ATTRIBS
        0x8872 => Some(MAX_TEXTURE_IMAGE_UNITS),        // MAX_TEXTURE_IMAGE_UNITS
        0x8B4C => Some(MAX_VERTEX_TEXTURE_IMAGE_UNITS), // MAX_VERTEX_TEXTURE_IMAGE_UNITS
        0x8B4D => Some(MAX_COMBINED_TEXTURE_IMAGE_UNITS), // MAX_COMBINED_TEXTURE_IMAGE_UNITS
        0x8DFB => Some(MAX_VERTEX_UNIFORM_VECTORS),     // MAX_VERTEX_UNIFORM_VECTORS
        0x8DFC => Some(MAX_VARYING_VECTORS),            // MAX_VARYING_VECTORS
        0x8DFD => Some(MAX_FRAGMENT_UNIFORM_VECTORS),   // MAX_FRAGMENT_UNIFORM_VECTORS
        0x0D52 => Some(8),                              // RED_BITS
        0x0D53 => Some(8),                              // GREEN_BITS
        0x0D54 => Some(8),                              // BLUE_BITS
        0x0D55 => Some(8),                              // ALPHA_BITS
        0x0D56 => Some(24),                             // DEPTH_BITS
        0x0D57 => Some(0),                              // STENCIL_BITS
        0x80A9 => Some(0),                              // SAMPLES
        0x80A8 => Some(0),                              // SAMPLE_BUFFERS
        0x0D50 => Some(4),                              // SUBPIXEL_BITS
        0x0CF5 => Some(state.unpack_alignment),         // UNPACK_ALIGNMENT
        0x0D05 => Some(state.pack_alignment),           // PACK_ALIGNMENT
        0x1F00 | 0x1F01 | 0x1F02 | 0x8B8C => None,      // the four strings
        _ => None,
    };
    if let Some(n) = int {
        return Ok(js_num(f64::from(n)));
    }
    // Strings.
    let s = match pname {
        0x1F00 => Some(VENDOR_STRING),       // VENDOR
        0x1F01 => Some(RENDERER_STRING),     // RENDERER
        0x1F02 => Some(VERSION_STRING),      // VERSION
        0x8B8C => Some(GLSL_VERSION_STRING), // SHADING_LANGUAGE_VERSION
        _ => None,
    };
    if let Some(s) = s {
        return Ok(Value::Str(heap.alloc_str(s)?));
    }
    // Capability booleans.
    if let Some(&(_, bit)) = CAPABILITIES.iter().find(|(p, _)| *p == pname) {
        return Ok(Value::Bool(state.enabled & bit != 0));
    }
    // Recorded arrays, plus the two "bound object" pnames that are always
    // null (nothing is ever bound: there is no object store).
    match pname {
        0x0D3A => {
            // MAX_VIEWPORT_DIMS
            let dims = [MAX_VIEWPORT_DIM, MAX_VIEWPORT_DIM];
            array_of_ints(heap, &dims)
        }
        0x0BA2 => array_of_ints(heap, &state.viewport), // VIEWPORT
        0x0C10 => array_of_ints(heap, &[0, 0, 0, 0]),   // SCISSOR_BOX (never set)
        0x0C22 => array_of_floats(heap, &state.clear_color), // COLOR_CLEAR_VALUE
        0x0C23 => {
            // COLOR_WRITEMASK
            let mask: [i32; 4] = [1, 1, 1, 1];
            array_of_ints(heap, &mask)
        }
        0x846D => {
            // ALIASED_POINT_SIZE_RANGE
            let range = [1.0f32, 1.0];
            array_of_floats(heap, &range)
        }
        0x846E => {
            // ALIASED_LINE_WIDTH_RANGE
            let range = [1.0f32, 1.0];
            array_of_floats(heap, &range)
        }
        0x0B21 => Ok(js_num(state.line_width)),  // LINE_WIDTH
        0x0B73 => Ok(js_num(state.clear_depth)), // DEPTH_CLEAR_VALUE
        0x8B8D => Ok(Value::Null),               // CURRENT_PROGRAM
        0x8894 | 0x8895 | 0x8CA6 | 0x8CA7 | 0x84E0 => {
            // buffer/framebuffer/unit bindings
            // ACTIVE_TEXTURE is an enum, not an object: report TEXTURE0.
            if pname == 0x84E0 {
                Ok(js_num(33_984.0))
            } else {
                Ok(Value::Null)
            }
        }
        // Everything else: `null`, like Chrome (see module docs).
        _ => Ok(Value::Null),
    }
}

/// A plain dense array over `values` (Chrome returns a typed-array view;
/// see the module docs' divergences).
fn array_of_ints(heap: &mut Heap, values: &[i32]) -> Result<Value, NativeError> {
    let arr = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for v in values {
            heap.dense_push(arr, js_num(f64::from(*v)))?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

/// A plain dense array over `values`, keeping the `f32` rounding a real
/// colour slot would apply (`0.1` reads back as `0.10000000149…`).
fn array_of_floats(heap: &mut Heap, values: &[f32]) -> Result<Value, NativeError> {
    let arr = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for v in values {
            heap.dense_push(arr, js_num(f64::from(*v)))?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `gl.canvas`: the canvas element wrapper whose `getContext` minted this
/// context (HTML §4.12.5), or `null` for a test-minted context.
fn n_canvas_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = context_of(heap, this)?;
    let node = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .and_then(|h| h.contexts.get(&handle))
            .and_then(|s| s.node)
    });
    let Some(node) = node else {
        return Ok(Value::Null);
    };
    let rc = apis_rc(heap, this)?;
    let mut g = rc.borrow_mut();
    crate::bindings::wrap_node(heap, &mut g, node).map_err(NativeError::from)
}

/// `gl.drawingBufferWidth`: the canvas's `width` attribute, live (a page
/// resizing the canvas sees the new number, like Chrome's).
fn n_drawing_buffer_width_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    drawing_buffer_dim(heap, this, true)
}

/// `gl.drawingBufferHeight`.
fn n_drawing_buffer_height_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    drawing_buffer_dim(heap, this, false)
}

/// Shared body of the two drawing-buffer accessors: read the canvas'
/// `width`/`height` content attribute off the live document (HTML's
/// defaults 300x150, invalid values ignored per axis, capped at the paint
/// side's bake bound — the same rules `bindings_canvas` applies).
fn drawing_buffer_dim(heap: &mut Heap, this: Value, width: bool) -> Result<Value, NativeError> {
    let (ctx, handle) = context_of(heap, this)?;
    let node = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .and_then(|h| h.contexts.get(&handle))
            .and_then(|s| s.node)
    });
    let Some(node) = node else {
        // No canvas: nothing has been sized. Chrome cannot reach this
        // state (a context always has a canvas); a test-minted one can.
        return Ok(Value::Int(0));
    };
    let rc = apis_rc(heap, this)?;
    let doc_rc = rc.borrow().live_document()?;
    let parsed = {
        let doc = doc_rc.borrow();
        // No `Document::owns` here (private): the node came from
        // `target_node` on this same document, and `get_attribute`
        // answers `None` for an id it does not know, which lands on
        // HTML's default rather than on a panic.
        let (name, default) = if width {
            ("width", 300u32)
        } else {
            ("height", 150u32)
        };
        doc.get_attribute(node, name)
            .map(str::trim)
            .and_then(|v| {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    None
                } else {
                    v.parse::<u32>().ok()
                }
            })
            .map(|n| n.clamp(1, bowser_paint::canvas::MAX_CANVAS_BAKE_DIM))
            .unwrap_or(default)
    };
    Ok(Value::Int(parsed as i32))
}
// ---------------------------------------------------------------------------
// getContext seam
// ---------------------------------------------------------------------------

/// Mint (or return) the WebGL context for the canvas element `this`.
///
/// Returns `Ok(None)` when `context_type` is not one this module answers
/// — the caller (`bindings_canvas::n_get_context`) maps that to `null`,
/// per HTML §4.12.5.
///
/// Identity: the context object is cached on the element wrapper under
/// [`WEBGL_CACHE_KEY`], so repeated `getContext("webgl")` calls — and a
/// mixed `"webgl"` / `"experimental-webgl"` pair, which HTML treats as
/// the same context type — return the same object.
///
/// # Wiring
///
/// `bindings_canvas` owns `getContext` and is not editable from here, so
/// this function is the seam. Replace its
/// `if ctx_type != "2d" { return Ok(Value::Null); }` early return with
/// a call to this function:
///
/// ```text
/// return crate::bindings_webgl::try_get_context(heap, this, &ctx_type)
///     .map(|ctx| ctx.unwrap_or(Value::Null));
/// ```
///
/// Until that lands, no canvas hands out a WebGL context: the surface is
/// installed but reachable only from tests (`getContext("webgl")` still
/// answers `null` — the safe direction, since a page that feature-probes
/// stays on whatever path it took before).
pub(crate) fn try_get_context(
    heap: &mut Heap,
    this: Value,
    ctx_type: &str,
) -> Result<Option<Value>, NativeError> {
    if !CONTEXT_TYPES.contains(&ctx_type) {
        return Ok(None);
    }
    let rc = apis_rc(heap, this)?;
    // The receiver must be a `<canvas>`: the shared element prototype
    // carries `getContext`, so a `<div>` resolves a node fine but is not
    // a canvas (HTML: `null`).
    let node = {
        let g = rc.borrow();
        target_node(heap, this, &g)?
    };
    {
        let g = rc.borrow();
        let doc_rc = g.live_document()?;
        let doc = doc_rc.borrow();
        match doc.kind(node) {
            bowser_dom::NodeKind::Element(el)
                if el.tag_name == "canvas" && el.namespace == bowser_dom::Namespace::Html => {}
            _ => return Ok(None),
        }
    }
    // Identity: the cached context rides the element wrapper.
    if let Value::Object(wrapper) = this
        && let Some(Property {
            value: Value::Object(existing),
            ..
        }) = heap.get_property(wrapper, Wtf8::from_str(WEBGL_CACHE_KEY))
        && context_is_live(heap, existing)
    {
        return Ok(Some(Value::Object(existing)));
    }
    let ctx_id = rc.borrow().context_id().0;
    // No install for this context means no prototype to link: the honest
    // answer is `null` (nothing can be minted).
    let Some(proto) = host_of(ctx_id) else {
        return Ok(None);
    };
    // Cap the table: a page that mints contexts in a loop is leaking
    // (HTML allows one context per canvas per type).
    let full = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx_id)
            .is_some_and(|h| h.contexts.len() >= MAX_CONTEXTS)
    });
    if full {
        return Err(err_type("WebGL: too many live contexts"));
    }
    let handle = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx_id)?;
        let handle = host.next_handle();
        host.contexts.insert(handle, ContextState::new(Some(node)));
        Some(handle)
    });
    let Some(handle) = handle else {
        return Ok(None);
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // The object is unreachable until the wrapper caches it below; every
    // `define_property_str` here can collect.
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.set_prototype(obj, Value::Object(proto));
        // Two hidden slots are the brand: the page's context id (also the
        // key `apis_rc` resolves, so the `canvas`/drawing-buffer accessors
        // can reach the document) and this module's own handle.
        heap.define_property_str(
            obj,
            WEBGL_CTX_KEY,
            Property::data(Value::Int(ctx_id as i32)),
        )?;
        heap.define_property_str(
            obj,
            WEBGL_HANDLE_KEY,
            Property::data(Value::Int(handle as i32)),
        )?;
        heap.define_property_str(obj, CTX_KEY, Property::data(Value::Int(ctx_id as i32)))?;
        Ok::<(), AllocError>(())
    })?;
    let ctx_obj = Value::Object(obj);
    if let Value::Object(wrapper) = this {
        heap.define_property_str(wrapper, WEBGL_CACHE_KEY, Property::data(ctx_obj))?;
    }
    Ok(Some(ctx_obj))
}

/// Whether `obj` is a context object this module still knows about: both
/// hidden slots present and the host table holding the handle. A cached
/// object that fails this (its page was torn down) is dropped and rebuilt
/// instead of handed out.
fn context_is_live(heap: &Heap, obj: Gc<Object>) -> bool {
    let (Some(Value::Int(ctx)), Some(Value::Int(handle))) = (
        heap.get_property(obj, Wtf8::from_str(WEBGL_CTX_KEY))
            .map(|p| p.value),
        heap.get_property(obj, Wtf8::from_str(WEBGL_HANDLE_KEY))
            .map(|p| p.value),
    ) else {
        return false;
    };
    if ctx < 0 || handle <= 0 {
        return false;
    }
    let (ctx, handle) = (ctx as u32, handle as u32);
    HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .is_some_and(|h| h.contexts.contains_key(&handle))
    })
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vm;

    /// A page-VM fixture: the full page web-API install (so canvas
    /// wrappers, the live document, and `apis_rc` all resolve) plus this
    /// module's install.
    ///
    /// The document `Rc` must stay alive — `WebApis` holds only a `Weak`.
    struct Fx {
        vm: Vm,
        ctx: ContextId,
        global: Gc<Object>,
        #[allow(dead_code)]
        doc: std::rc::Rc<RefCell<bowser_dom::Document>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_webgl_context(self.ctx);
        }
    }

    fn setup(html: &str) -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(html.as_bytes());
        let doc = std::rc::Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install page web apis"),
        );
        let global = match vm.eval("globalThis").expect("globalThis") {
            Value::Object(g) => g,
            other => panic!("globalThis is not an object: {other:?}"),
        };
        install_webgl(vm.heap_mut(), global, ctx).expect("install WebGL");
        Fx {
            vm,
            ctx,
            global,
            doc,
        }
    }

    fn eval(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src) {
            Ok(Value::Str(s)) => s.as_wtf8().to_string(),
            Ok(Value::Int(n)) => n.to_string(),
            Ok(Value::Float(n)) => crate::builtin_object_array::js_number_to_string(n),
            Ok(Value::Bool(b)) => b.to_string(),
            Ok(Value::Undefined) => "undefined".to_string(),
            Ok(Value::Null) => "null".to_string(),
            Ok(other) => panic!("expected string-like result, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    fn eval_err(fx: &mut Fx, src: &str) -> String {
        fx.vm
            .eval(src)
            .expect_err(&format!("{src} must throw"))
            .to_string()
    }

    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc_val = match fx.global_prop("document") {
            Value::Object(o) => Value::Object(o),
            v => panic!("document not an object: {v:?}"),
        };
        let id_val = Value::Str(fx.vm.heap_mut().alloc_str(id).unwrap());
        let out = crate::bindings::n_get_element_by_id(fx.vm.heap_mut(), doc_val, &[id_val])
            .expect("getElementById");
        match out {
            Value::Object(_) => out,
            v => panic!("element {id} not an object: {v:?}"),
        }
    }

    impl Fx {
        fn global_prop(&self, name: &str) -> Value {
            self.vm
                .heap()
                .get_property(self.global, Wtf8::from_str(name))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined)
        }

        /// Mint a WebGL context for the canvas with the given id, through
        /// [`try_get_context`] — the seam `bindings_canvas` will call —
        /// and publish it as the page's `gl` binding (production drains
        /// the same object out of `getContext`; the surface is installed
        /// but the `getContext` arm is the orchestrator's wiring step, so
        /// the tests drive the seam directly).
        fn webgl(&mut self, id: &str) -> Value {
            let el = elem_by_id(self, id);
            let ctx = try_get_context(self.vm.heap_mut(), el, "webgl")
                .expect("try_get_context")
                .expect("webgl must be a known context type");
            let global = self.global;
            self.vm
                .heap_mut()
                .define_property_str(global, "gl", Property::data(ctx))
                .expect("publish gl");
            ctx
        }
    }

    fn canvas_html() -> &'static str {
        "<html><body><canvas id='c' width='40' height='30'></canvas>\
         <canvas id='d' width='7' height='abc'></canvas>\
         <div id='div'></div></body></html>"
    }

    fn err_of(heap: &mut Heap, f: crate::value::NativeFn, this: Value, args: &[Value]) -> String {
        match f(heap, this, args) {
            Err(e) => format!("{e:?}"),
            Ok(v) => panic!("expected a throw, got {v:?}"),
        }
    }

    #[test]
    fn surface_is_installed_with_platform_shape() {
        let mut fx = setup(canvas_html());
        // Constructor and prototype shape, measured against the Chrome
        // probe recorded in the module docs.
        assert_eq!(
            eval(
                &mut fx,
                "[typeof WebGLRenderingContext, WebGLRenderingContext.length, \
                  WebGLRenderingContext.name, \
                  typeof WebGLRenderingContext.prototype.clear, \
                  WebGLRenderingContext.prototype.constructor === WebGLRenderingContext, \
                  Object.getPrototypeOf(WebGLRenderingContext.prototype) === Object.prototype]\
                  .join(',');"
            ),
            "function,0,WebGLRenderingContext,function,true,true"
        );
        // The global binding is writable / non-enumerable / configurable.
        assert_eq!(
            eval(
                &mut fx,
                "var d = Object.getOwnPropertyDescriptor(globalThis, 'WebGLRenderingContext'); \
                 [d.writable, d.enumerable, d.configurable].join(',');"
            ),
            "true,false,true"
        );
        // Illegal constructor, both call forms (WebGL §2.1).
        assert!(
            eval_err(&mut fx, "new WebGLRenderingContext();").contains("Illegal constructor"),
            "new must throw"
        );
        assert!(
            eval_err(&mut fx, "WebGLRenderingContext();").contains("Illegal constructor"),
            "plain call must throw"
        );
    }

    #[test]
    fn constants_carry_platform_numbers_and_attributes() {
        let mut fx = setup(canvas_html());
        // A sample across the table, with Chrome's exact numbering.
        // (`globalThis.DEPTH_TEST` does NOT exist on the platform — the
        // constants live on the constructor and the prototype only, which
        // is why the source below goes through `WebGLRenderingContext`.)
        assert_eq!(
            eval(
                &mut fx,
                "var C = WebGLRenderingContext; \
                 [C.DEPTH_TEST, C.BLEND, C.COLOR_BUFFER_BIT, C.DEPTH_BUFFER_BIT, \
                  C.STENCIL_BUFFER_BIT, C.TRIANGLES, C.LINES, C.POINTS, C.ARRAY_BUFFER, \
                  C.ELEMENT_ARRAY_BUFFER, C.TEXTURE_2D, C.FLOAT, C.UNSIGNED_BYTE, \
                  C.MAX_TEXTURE_SIZE, C.VERSION, C.VENDOR, C.TEXTURE0, C.TEXTURE31, \
                  C.INVALID_ENUM, C.NO_ERROR, C.NONE].join(',');"
            ),
            "2929,3042,16384,256,1024,4,1,0,34962,34963,3553,5126,5121,3379,7938,7936,\
             33984,34015,1280,0,0"
        );
        // The same table on the prototype (an instance sees it through the
        // chain), and the global scope does NOT get a copy.
        assert_eq!(
            eval(
                &mut fx,
                "[WebGLRenderingContext.DEPTH_TEST, \
                  WebGLRenderingContext.prototype.COLOR_BUFFER_BIT, \
                  typeof globalThis.DEPTH_TEST].join(',');"
            ),
            "2929,16384,undefined"
        );
        // Attribute shape: non-writable, enumerable, non-configurable.
        assert_eq!(
            eval(
                &mut fx,
                "var d = Object.getOwnPropertyDescriptor(WebGLRenderingContext.prototype, 'DEPTH_TEST'); \
                 [d.writable, d.enumerable, d.configurable, d.value].join(',');"
            ),
            "false,true,false,2929"
        );
    }

    #[test]
    fn methods_have_webidl_arity_and_are_writable_prototype_members() {
        let mut fx = setup(canvas_html());
        assert_eq!(
            eval(
                &mut fx,
                "var P = WebGLRenderingContext.prototype; \
                 [P.clear.length, P.enable.length, P.disable.length, P.viewport.length, \
                  P.drawArrays.length, P.drawElements.length, P.getParameter.length, \
                  P.getExtension.length, P.clearColor.length, P.clear.name].join(',');"
            ),
            "1,1,1,4,3,4,1,1,4,clear"
        );
        // Chrome: writable / enumerable / configurable data property.
        assert_eq!(
            eval(
                &mut fx,
                "var d = Object.getOwnPropertyDescriptor(WebGLRenderingContext.prototype, 'clear'); \
                 [d.writable, d.enumerable, d.configurable, typeof d.value].join(',');"
            ),
            "true,true,true,function"
        );
    }

    #[test]
    fn get_context_seam_mints_an_identity_stable_branded_context() {
        let mut fx = setup(canvas_html());
        let gl = fx.webgl("c");
        let Value::Object(obj) = gl else {
            panic!("webgl context must be an object, got {gl:?}");
        };
        // Prototype chain and toString tag.
        assert_eq!(
            eval(
                &mut fx,
                "[Object.getPrototypeOf(gl) === WebGLRenderingContext.prototype, \
                  gl instanceof WebGLRenderingContext, \
                  Object.prototype.toString.call(gl)].join(',');"
            ),
            "true,true,[object WebGLRenderingContext]"
        );
        // Identity across repeated seam calls AND across the
        // `experimental-webgl` alias (HTML treats them as one context
        // type).
        let el = elem_by_id(&mut fx, "c");
        let first = try_get_context(fx.vm.heap_mut(), el, "webgl")
            .expect("seam")
            .expect("known type");
        let alias = try_get_context(fx.vm.heap_mut(), el, "experimental-webgl")
            .expect("seam")
            .expect("known alias");
        assert!(first == gl, "repeated getContext must be identity-stable");
        assert!(alias == gl, "experimental-webgl must alias webgl");
        // The brand is live, and survives a collection: the host table
        // holds no `Gc`, so nothing can dangle.
        assert!(context_is_live(fx.vm.heap(), obj));
        fx.vm.heap_mut().collect();
        assert!(context_is_live(fx.vm.heap(), obj));
        assert_eq!(eval(&mut fx, "typeof gl.getParameter"), "function");
    }

    #[test]
    fn context_type_is_case_sensitive_and_non_canvas_is_refused() {
        let mut fx = setup(canvas_html());
        // Chrome: 'WEBGL'/'WebGl' answer null, as do unknown types. The
        // page's `getContext` is still `bindings_canvas`'s 2D-only
        // native (the seam is not wired yet), so all of these answer null
        // today — the safe direction.
        assert_eq!(
            eval(
                &mut fx,
                "var c = document.getElementById('c'); \
                 [String(c.getContext('WEBGL')), String(c.getContext('WebGl')), \
                  String(c.getContext('webgl2'))].join(',');"
            ),
            "null,null,null"
        );
        // The seam itself refuses a non-canvas receiver, an unknown type,
        // and a canvas in a foreign namespace.
        let div = elem_by_id(&mut fx, "div");
        assert!(
            try_get_context(fx.vm.heap_mut(), div, "webgl")
                .expect("non-canvas")
                .is_none()
        );
        assert!(
            try_get_context(fx.vm.heap_mut(), div, "webgl2")
                .expect("unknown type")
                .is_none()
        );
        let canvas = elem_by_id(&mut fx, "c");
        assert!(
            try_get_context(fx.vm.heap_mut(), canvas, "2d")
                .expect("2d is not ours")
                .is_none()
        );
    }

    #[test]
    fn get_parameter_reports_the_documented_table() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        assert_eq!(
            eval(
                &mut fx,
                "[gl.getParameter(gl.VERSION), gl.getParameter(gl.VENDOR), \
                  gl.getParameter(gl.RENDERER), gl.getParameter(gl.MAX_TEXTURE_SIZE), \
                  gl.getParameter(gl.MAX_VERTEX_ATTRIBS), gl.getParameter(gl.DEPTH_TEST), \
                  gl.getParameter(gl.SCISSOR_TEST), gl.getParameter(gl.DITHER), \
                  gl.getParameter(gl.UNPACK_ALIGNMENT), gl.getParameter(gl.PACK_ALIGNMENT), \
                  String(gl.getParameter(gl.CURRENT_PROGRAM)), \
                  String(gl.getParameter(gl.ARRAY_BUFFER_BINDING)), \
                  String(gl.getParameter(gl.STENCIL_BITS))].join('|');"
            ),
            // The strings name this engine, not a driver it does not use.
            format!(
                "{}|{}|{}|4096|16|false|false|true|4|4|null|null|0",
                VERSION_STRING, VENDOR_STRING, RENDERER_STRING
            )
        );
        // Unknown pnames answer null (Chrome), not a throw.
        assert_eq!(eval(&mut fx, "String(gl.getParameter(0x9999));"), "null");
        // Array-shaped answers.
        assert_eq!(
            eval(
                &mut fx,
                "[gl.getParameter(gl.MAX_VIEWPORT_DIMS).join('x'), \
                  gl.getParameter(gl.VIEWPORT).join('x'), \
                  gl.getParameter(gl.ALIASED_LINE_WIDTH_RANGE).join('x'), \
                  gl.getParameter(gl.COLOR_CLEAR_VALUE).join('x'), \
                  gl.getParameter(gl.COLOR_WRITEMASK).join(''), \
                  gl.getParameter(gl.DEPTH_CLEAR_VALUE), \
                  gl.getParameter(gl.ACTIVE_TEXTURE)].join('|');"
            ),
            "4096x4096|0x0x0x0|1x1|0x0x0x0|1111|1|33984"
        );
        // Missing argument is a WebIDL TypeError, worded like Chrome's.
        let this = fx.webgl("c");
        let heap = fx.vm.heap_mut();
        let msg = err_of(heap, n_get_parameter, this, &[]);
        assert!(
            msg.contains("1 argument required, but only 0 present"),
            "unexpected arity message: {msg}"
        );
    }

    #[test]
    fn state_is_recorded_by_the_no_op_drawing_calls() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        // viewport / clearColor / lineWidth / enable are recorded so the
        // matching getParameter answers what the page asked for; nothing
        // is drawn (this build has no framebuffer).
        assert_eq!(
            eval(
                &mut fx,
                "gl.viewport(1, 2, 3, 4); \
                 gl.clearColor(0.1, 0.2, 0.3, 0.4); \
                 gl.lineWidth(2); \
                 gl.enable(gl.DEPTH_TEST); \
                 [gl.getParameter(gl.VIEWPORT).join(','), \
                  gl.getParameter(gl.COLOR_CLEAR_VALUE).join(','), \
                  gl.getParameter(gl.LINE_WIDTH), \
                  gl.getParameter(gl.DEPTH_TEST), \
                  gl.isEnabled(gl.DEPTH_TEST)].join('|');"
            ),
            // 0.1f32 rounds exactly like a real colour slot.
            "1,2,3,4|0.10000000149011612,0.20000000298023224,\
             0.30000001192092896,0.4000000059604645|2|true|true"
        );
        // disable clears it again.
        assert_eq!(
            eval(
                &mut fx,
                "gl.disable(gl.DEPTH_TEST); \
                 [gl.isEnabled(gl.DEPTH_TEST), gl.getParameter(gl.DEPTH_TEST)].join(',');"
            ),
            "false,false"
        );
        // `clear` / `drawArrays` / `drawElements` return undefined and do
        // NOT change any recorded state — the module's honesty contract.
        assert_eq!(
            eval(
                &mut fx,
                "var before = gl.getParameter(gl.VIEWPORT).join(','); \
                 var r1 = gl.clear(gl.COLOR_BUFFER_BIT); \
                 var r2 = gl.drawArrays(gl.TRIANGLES, 0, 3); \
                 var r3 = gl.drawElements(gl.TRIANGLES, 3, gl.UNSIGNED_SHORT, 0); \
                 [String(r1), String(r2), String(r3), \
                  gl.getParameter(gl.VIEWPORT).join(',') === before, \
                  gl.getError()].join(',');"
            ),
            ",,,true,0"
        );
    }

    #[test]
    fn webgl_errors_latch_instead_of_throwing() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        // The spec's error model: the call returns normally and the next
        // getError reports the code.
        assert_eq!(
            eval(
                &mut fx,
                "gl.enable(0x9999); var first = gl.getError(); \
                 gl.disable(0x8888); var second = gl.getError(); \
                 [first, second, gl.getError()].join(',');"
            ),
            "1280,1280,0"
        );
        // First error wins until it is drained.
        assert_eq!(
            eval(
                &mut fx,
                "gl.enable(0x9999); gl.lineWidth(0); \
                 var a = gl.getError(); var b = gl.getError(); [a, b].join(',');"
            ),
            "1280,0"
        );
        // An illegal enum on `isEnabled` answers false without latching.
        assert_eq!(
            eval(
                &mut fx,
                "var v = gl.isEnabled(0x9999); [v, gl.getError()].join(',');"
            ),
            "false,0"
        );
        // A negative viewport size latches INVALID_VALUE and leaves the
        // previous viewport intact (Chrome-verified).
        assert_eq!(
            eval(
                &mut fx,
                "gl.viewport(0, 0, 5, 5); gl.viewport(0, 0, -1, -1); \
                 [gl.getError(), gl.getParameter(gl.VIEWPORT).join(',')].join('|');"
            ),
            "1281|0,0,5,5"
        );
    }

    #[test]
    fn extensions_are_always_absent() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        // No extension is implemented, so every name answers null —
        // including WEBGL_debug_renderer_info, where Chrome returns an
        // object (documented divergence) — and the supported list is
        // empty rather than promising anything.
        assert_eq!(
            eval(
                &mut fx,
                "[String(gl.getExtension('WEBGL_debug_renderer_info')), \
                  String(gl.getExtension('OES_texture_float')), \
                  String(gl.getExtension('bogus')), String(gl.getExtension('')), \
                  gl.getSupportedExtensions().length].join(',');"
            ),
            "null,null,null,null,0"
        );
        // Missing argument is a TypeError (WebIDL).
        let this = fx.webgl("c");
        let heap = fx.vm.heap_mut();
        let msg = err_of(heap, n_get_extension, this, &[]);
        assert!(msg.contains("1 argument required"), "unexpected: {msg}");
    }

    #[test]
    fn canvas_and_drawing_buffer_accessors_track_the_element() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        assert_eq!(
            eval(
                &mut fx,
                "[gl.canvas === document.getElementById('c'), \
                  gl.drawingBufferWidth, gl.drawingBufferHeight, \
                  gl.isContextLost()].join(',');"
            ),
            "true,40,30,false"
        );
        // Live: setting the attribute changes the reported buffer size.
        assert_eq!(
            eval(
                &mut fx,
                "document.getElementById('c').setAttribute('width', '7'); \
                 gl.drawingBufferWidth;"
            ),
            "7"
        );
        // `height="abc"` is not a non-negative integer: HTML's 150.
        let d = fx.webgl("d");
        assert!(matches!(d, Value::Object(_)));
        assert_eq!(
            eval(
                &mut fx,
                "[gl.drawingBufferWidth, gl.drawingBufferHeight].join(',');"
            ),
            "7,150"
        );
    }

    #[test]
    fn foreign_receivers_fail_closed() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        // A plain object, the prototype (no instance slots), null,
        // undefined, and a primitive all fail closed.
        assert_eq!(
            eval(
                &mut fx,
                "var m = WebGLRenderingContext.prototype.clear; \
                 var out = []; \
                 [ {}, WebGLRenderingContext.prototype, null, undefined, 42 ].forEach(function (r) { \
                     try { m.call(r, 0); out.push('no-throw'); } \
                     catch (e) { out.push(e instanceof TypeError ? 'TypeError' : 'other'); } \
                 }); \
                 out.join(',');"
            ),
            "TypeError,TypeError,TypeError,TypeError,TypeError"
        );
        // After teardown the brand no longer resolves: every method fails
        // closed rather than touching a half-dead table.
        let this = fx.webgl("c");
        remove_webgl_context(fx.ctx);
        let heap = fx.vm.heap_mut();
        let msg = err_of(heap, n_is_context_lost, this, &[]);
        assert!(msg.contains("Illegal invocation"), "unexpected: {msg}");
        assert!(!context_is_live(
            heap,
            match this {
                Value::Object(o) => o,
                v => panic!("context not an object: {v:?}"),
            }
        ));
    }

    #[test]
    fn get_context_attributes_reports_webgl_defaults() {
        let mut fx = setup(canvas_html());
        fx.webgl("c");
        assert_eq!(
            eval(
                &mut fx,
                "var a = gl.getContextAttributes(); \
                 [a.alpha, a.depth, a.stencil, a.antialias, a.premultipliedAlpha, \
                  a.preserveDrawingBuffer, a.powerPreference].join(',');"
            ),
            "true,true,false,true,true,false,default"
        );
        // A fresh object each call (the spec allows a static one; a fresh
        // one cannot be mutated into a lie about the next read).
        assert_eq!(
            eval(
                &mut fx,
                "gl.getContextAttributes() === gl.getContextAttributes() ? 'same' : 'fresh';"
            ),
            "fresh"
        );
    }

    #[test]
    fn context_cap_refuses_runaway_context_minting() {
        let mut fx = setup(canvas_html());
        // Fill the table by hand (one canvas cannot mint many contexts).
        let ctx_id = fx.ctx.0;
        HOSTS.with(|hosts| {
            let mut hosts = hosts.borrow_mut();
            let host = hosts.get_mut(&ctx_id).expect("host installed");
            for _ in 0..MAX_CONTEXTS {
                let h = host.next_handle();
                host.contexts.insert(h, ContextState::new(None));
            }
        });
        let el = elem_by_id(&mut fx, "c");
        let err = try_get_context(fx.vm.heap_mut(), el, "webgl").expect_err("cap must refuse");
        assert!(
            format!("{err:?}").contains("too many live contexts"),
            "unexpected: {err:?}"
        );
    }

    #[test]
    fn webidl_numeric_coercions_match_platform() {
        // Pure pins on the conversions (no heap needed).
        assert_eq!(to_gl_int(3.9), 3);
        assert_eq!(to_gl_int(-3.9), -3);
        assert_eq!(to_gl_int(f64::NAN), 0);
        assert_eq!(to_gl_int(4_294_967_296.0), 0);
        assert_eq!(to_gl_int(-2_147_483_648.0), -2_147_483_648);
        assert_eq!(to_uint32(-1.0), u32::MAX);
        assert_eq!(to_uint32(f64::INFINITY), 0);
        assert_eq!(to_gl_enum(29_292.0), 29_292); // truncated float enum
        assert_eq!(to_gl_float(0.1), 0.1f32);
    }

    #[test]
    fn bare_heap_install_builds_a_usable_surface() {
        // No `Vm`, no page: the install must still work on a bare heap (the
        // `bindings_navigator_details` / `bindings_dom_exception` fixture).
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(9_001);
        install_webgl(&mut heap, global, ctx).expect("install on a bare heap");
        assert!(
            heap.get_property(global, Wtf8::from_str("WebGLRenderingContext"))
                .is_some()
        );
        // Without a page there is no wrapper to cache on and no document
        // to answer from, but a test-minted context still resolves its
        // brand: it is the table that authorizes, not the DOM.
        let (handle, proto) = HOSTS.with(|hosts| {
            let mut hosts = hosts.borrow_mut();
            let host = hosts.get_mut(&ctx.0).expect("host");
            let handle = host.next_handle();
            host.contexts.insert(handle, ContextState::new(None));
            (handle, host.proto)
        });
        let obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.set_prototype(obj, Value::Object(proto));
        heap.define_property_str(obj, WEBGL_CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        heap.define_property_str(
            obj,
            WEBGL_HANDLE_KEY,
            Property::data(Value::Int(handle as i32)),
        )
        .unwrap();
        let this = Value::Object(obj);
        assert!(matches!(
            n_is_context_lost(&mut heap, this, &[]),
            Ok(Value::Bool(false))
        ));
        // No canvas behind it: `canvas` is null and both buffer dims are 0.
        assert!(matches!(
            n_canvas_get(&mut heap, this, &[]),
            Ok(Value::Null)
        ));
        assert!(matches!(
            n_drawing_buffer_width_get(&mut heap, this, &[]),
            Ok(Value::Int(0))
        ));
        remove_webgl_context(ctx);
        assert!(host_of(ctx.0).is_none());
    }
}
