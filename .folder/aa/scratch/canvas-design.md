# Canvas 2D slice (s1+s2 merged) — DIRECT WORK, turn 5

Status: HEAD 32aa2b8 has canvas.rs registry ONLY (command list + hash + registry). Missing: DisplayItem::Canvas, CPU raster, JS bindings, node→id linkage, app wiring.

## Verified facts
- crates/bowser_paint/src/canvas.rs: `CanvasId(u32)`, `CanvasCommand::{FillRect,StrokeRect,ClearRect,FillPolygon}` fields {x,y,w,h,color,width} / points Vec<(f32,f32)>; `CanvasCommandList{commands,width,height}`; content_hash() FNV; `registry_alloc(w,h)->CanvasId`; `registry_store(id, Arc)`; `registry_get(id)->Option<Arc>`; CanvasSnapshot = Arc<CanvasCommandList>.
- bowser_js Cargo.toml DEPENDS on bowser_paint → JS can call bowser_paint::canvas::{registry_alloc,...} directly. NO cycle.
- bowser_paint Cargo.toml: deps layout, css, dom + wgpu/swash/read-fonts. No dep on js. ✓
- DisplayItem enum at display_list.rs L500; DisplayList fields: items, images: HashMap<ImageId, DecodedImage>, image_hashes. `DisplayList::add_image`, `image(id)`, `image_content_hash`.
- Display item emission for img: display_list.rs ~L4930 `el.tag_name == "img"` → image_resolver(src) → b.register_image + b.push_image(box_.rect, id); image_resolver: `&mut dyn FnMut(&str) -> Option<(ImageId, DecodedImage)>`.
- build_display_list* variants at display_list.rs L3874 (plain), 3897 reused, 3935 backdrop styles (+ reused variant in window.rs import list).
- CPU backend: CpuBackend::render_to_rgba_full at cpu.rs; item dispatch ~L2550 (`DisplayItem::Image` → self.draw_image(list,*image,*rect)); Pixmap helpers in render.rs (fill_*, stroke?); paint_quad/Quad used by decoration; ImageCache {by_id HashMap<ImageId,CpuImageEntry>, shared?}; evict_referenced HashSet<ImageId> scratch at frame start; MAX_CACHED_CPU_IMAGES 512 (test const).
- wgpu backend: `ensure_image` at wgpu_be.rs L5852, gradient_cache HashMap<u64,GradientEntry> keyed by content hash mixed w/h (gradient_bake_key); DisplayItem dispatch ~L4742; 4515-4517 collect referenced image ids (eviction).
- JS bindings conventions (from n_attach_shadow at bindings.rs L13098): `apis_rc(heap, this)?`, `target_node(heap, this, &g)?`, `g.live_document()?`, `doc.attach_shadow_root`, `after_dom_mutation(heap, &mut g, &[host])?`, `wrap_node(heap, &mut g, fragment)`, `dict_get(heap, obj, "mode")?`, `arg_to_string`, `err_type(...)`, def_native(heap, element_proto, name, native_fn). Hidden keys `\0bowser:` prefix used on window/global.
- NodeId is tagged with doc identity (docs L8-16, L120-140) → process-global map keyed by NodeId is safe across documents.
- bowser_dom: attach_shadow_root(host, mode), shadow_root(host) API pattern.
- COMPILE CHECK FAST PATH: `cargo check -p bowser_paint` (~20s), then `--lib` tests serial.

## Design (as landed in canvas.rs docs — follow it)
1. bowser_paint/src/canvas.rs: ADD `set_node_canvas(node: NodeId, id: CanvasId)` + `node_canvas(node) -> Option<CanvasId>` global map (Mutex<HashMap<NodeId, CanvasId>>). JS registers node→id at getContext time; paint resolves at build time via doc+node.
   Rationale: paint thread reads it during build_display_list; doc tag in NodeId prevents cross-doc aliasing; frees JS of GC-root bookkeeping.
2. display_list.rs: add `DisplayItem::Canvas { rect: Rect, id: CanvasId, hash: u64 }` variant. Builder push_canvas. Builder emits it for `el.tag_name == "canvas"` when node has canvas id: resolve snapshot, push item with rect=box_.rect, id, hash=content_hash.
   Bitmap scaling: rect is page-css rect; snapshot has width/height bitmap dims; CPU raster maps bitmap→rect (stretch).
3. cpu.rs: `DisplayItem::Canvas` → rasterize via painter: loop commands, map bitmap coords→page rect coords (bilinear not needed; nearest or with subpixel fill rule), painting fill_quad/polygon/rect primitives into a temp pixmap bounded by rect, then composite onto frame through the item upstream clip state.
   Simplest correct v1: bake canvas to its own Pixmap (width x height bitmap size — but cap device dims like gradients 4096), keep a bake cache HashMap<(CanvasId-hash), Pixmap> keyed by content hash (like gradient bake), then draw_image-style composite (alpha blend).
4. wgpu backend: DisplayItem::Canvas → bake to RGBA texture like Gradient (ensure_image-style) then one stretched quad. (defer to later turn if time-constrained — keep enum wgpu match arm as DISABLED/no-op with documented comment so exhaustive match compiles).
5. bindings_canvas.rs (NEW in bowser_js): 
   - `canvas_id_for(heap, node) -> CanvasId` — lazily alloc on first getContext('2d'): registry_alloc(w,h) read from width/height attrs (default 300x150), set_node_canvas(node, id).
   - getContext('2d') returns SAME wrapper object per (node, context-type) (identity reuse: store wrapper object in hidden property `\0bowser:ctx2d` on the ELEMENT wrapper OR keyed by CanvasId on the window? Element wrapper is rebuilt after_dom_mutation... safer: store on element object via hidden prop; wrappers are gc-rooted? Need check wrap_node lifecycle — if wrappers can be recreated, identity is lost but content id survives via node map. Acceptable: keep a registry in JS-side static? No process-global in js crate? store in WebApis map CanvasId → Value (GcHandle) would be right—check how storage/history store Values (StubHistory on WebApis).
   - fillStyle/strokeStyle/lineWidth get/set; colors resolved via bowser_css::parse_css_color at SET time (store resolved Color); fallback transparent? black.
   - fillRect/strokeRect/clearRect/beginPath/moveTo/lineTo/closePath/fill/save/restore with affine CTM [a,b,c,d,e,f] multiplied at record time; commands recorded into a MUTABLE CanvasCommandList in JS-owned state, then registry_store(id, Arc::new(list)) after each command (registry_store replaces snapshot — cheap Arc swap, hash computed at paint time).
   - New canvas context object: ordinary object with def_native per method + def_accessor for styles. Look at how element prototypes are built (element_proto chain).
6. App wiring: window.rs already calls build_display_list_reused_with_backdrop_styles with image_resolver closure — canvas resolution is GLOBAL via NodeId → NO app change needed (paint reads the map directly in build). ✓ minimal diff.
7. Tests:
   - paint unit tests (cpu.rs/canvas.rs): list→rgba render of fillRect+strokeRect+clearRect+FillPolygon; hash equality/inequality; node→id map set/get round trip.
   - golden.rs: new golden for a canvas page? golden helper uses parse_html → layout → build → render; canvas needs a JS-run first to put commands in registry. Golden tests in bowser_paint don't run JS (no bowser_js dep!) — CANNOT. Instead: unit test in bowser_paint that calls registry_alloc/push/etc directly then builds a display list with DisplayItem::Canvas via a builder, renders, checks pixels. That tests paint-side fully. JS-side: bowser_js unit tests calling natives directly (like existing bindings tests do — they don't need full HTML+VM? see tests using call!/prop! macros in bindings.rs test module) — canvas natives need heap+apis; existing test module in bindings.rs has BindingRunner-style helpers. FOLLOW existing style.
   - JS end-to-end: bowser_app test (tests/ dir) like parse_layout_hook-style script runs then screenshot color check? bowser_app tests exist (wpt_render.rs). Add a canvas render test there ONLY if time allows; core correctness = unit tests both crates.

## Order of work
1. canvas.rs: node→id map (no deps issues)
2. display_list.rs: DisplayItem::Canvas + builder emission for canvas tag
3. cpu.rs raster + tests
4. wgpu no-op arm (or full) 
5. bindings_canvas.rs + wiring into bindings.rs install
6. JS tests
7. fmt, clippy, scoped serial tests, commit (crates/ only — NO .folder/aa/*)
8. Remaining slices if time: mutation observer (s4), forms (s3), fetch-body (s6), mq (s7) — check turn plan scratchpad.