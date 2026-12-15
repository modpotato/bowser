//! Canvas 2D integer raster subset and ImageBitmap. A network source is
//! readable only from the current realm's preloaded, origin-clean snapshot.
use super::*;
use bowser_paint::{display_list::DecodedImage, images::decode_image};

const LIMIT: usize = 64 * 1024 * 1024;
const CLOSED: &str = "InvalidStateError";

/// Weak keys: a bitmap keeps its own immutable snapshot, not its source.
/// A context holds its canvas wrapper through its normal JS canvas property.
#[derive(Default)]
pub(super) struct Cache {
    bitmaps: HashMap<Gc<Object>, Option<Arc<DecodedImage>>>,
    contexts: HashMap<NodeId, Gc<Object>>,
    fills: HashMap<NodeId, [u8; 4]>,
    bytes: usize,
}

impl Cache {
    pub fn sweep(&mut self, live: impl Fn(Gc<Object>) -> bool) {
        self.contexts.retain(|_, obj| live(*obj));
        self.fills
            .retain(|node, _| self.contexts.contains_key(node));
        self.bitmaps.retain(|obj, image| {
            if live(*obj) {
                return true;
            }
            if let Some(image) = image {
                self.bytes -= image.rgba.len();
            }
            false
        });
    }
}

fn canvas(
    heap: &Heap,
    this: Value,
) -> Result<(Rc<RefCell<Document>>, NodeId, u32, u32), NativeError> {
    let rc = apis_rc(heap, this)?;
    let api = rc.borrow();
    let doc = api.live_document()?;
    let node = target_node(heap, this, &api)?;
    let (w, h) = doc
        .borrow()
        .canvas_size(node)
        .ok_or_else(|| err_type("Expected HTML canvas"))?;
    Ok((doc, node, w, h))
}

pub(super) fn install(heap: &mut Heap, obj: Gc<Object>) -> Result<(), AllocError> {
    def_native(heap, obj, "getContext", context)?;
    def_accessor(heap, obj, "width", width, set_width)?;
    def_accessor(heap, obj, "height", height, set_height)
}

fn width(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Int(canvas(heap, this)?.2 as i32))
}
fn height(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Int(canvas(heap, this)?.3 as i32))
}
fn dimension(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    key: &str,
) -> Result<Value, NativeError> {
    let n = dom_rect_to_number(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let (doc, node, ..) = canvas(heap, this)?;
    doc.borrow_mut().set_attribute(
        node,
        key,
        &(n.trunc().rem_euclid(4294967296.) as u32).to_string(),
    );
    Ok(Value::Undefined)
}
fn set_width(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    dimension(heap, this, args, "width")
}
fn set_height(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    dimension(heap, this, args, "height")
}

fn context(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    if arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))? != "2d" {
        return Ok(Value::Null);
    }
    let (_, node, ..) = canvas(heap, this)?;
    let api = apis_rc(heap, this)?;
    let roots = api.borrow().gc_roots.clone();
    if let Some(ctx) = roots.borrow().canvas.contexts.get(&node) {
        return Ok(Value::Object(*ctx));
    }
    let ctx = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(ctx), |heap| {
        def_locked_data(heap, ctx, "canvas", this)?;
        def_native(heap, ctx, "drawImage", draw_image)?;
        def_native(heap, ctx, "fillRect", fill_rect)?;
        def_native(heap, ctx, "clearRect", clear_rect)?;
        def_native(heap, ctx, "getImageData", get_image_data)?;
        def_accessor(heap, ctx, "fillStyle", fill_style, set_fill_style)?;
        roots.borrow_mut().canvas.contexts.insert(node, ctx);
        Ok(Value::Object(ctx))
    })
}

fn len(w: u32, h: u32) -> Option<usize> {
    if w == 0 || h == 0 {
        return None;
    }
    (w as usize)
        .checked_mul(h as usize)?
        .checked_mul(4)
        .filter(|&n| n <= LIMIT)
}

fn snapshot(heap: &Heap, source: Value) -> Result<Arc<DecodedImage>, &'static str> {
    let Value::Object(obj) = source else {
        return Err("TypeError");
    };
    let rc = apis_rc(heap, source).map_err(|_| "TypeError")?;
    let api = rc.borrow();
    if let Some(img) = api.gc_roots.borrow().canvas.bitmaps.get(&obj) {
        return img.clone().ok_or(CLOSED);
    }
    let node = target_node(heap, source, &api).map_err(|_| "TypeError")?;
    let doc = api.live_document().map_err(|_| CLOSED)?;
    let doc = doc.borrow();
    if let Some((w, h)) = doc.canvas_size(node) {
        let size = len(w, h).ok_or(CLOSED)?;
        let rgba = doc
            .canvas_pixels(node)
            .map_or_else(|| vec![0; size], <[u8]>::to_vec);
        return Ok(Arc::new(DecodedImage::from_rgba(w, h, rgba)));
    }
    if !is_img_element(&doc, node) {
        return Err("TypeError");
    }
    let src = doc.get_attribute(node, "src").ok_or(CLOSED)?;
    if let Some(image) = canvas_image(&api, &doc, node) {
        return image.clone().ok_or(CLOSED);
    }
    if data_url_over_cap(src) {
        return Err(CLOSED);
    }
    let bytes = data_url_bytes(src).ok_or(CLOSED)?;
    let image = decode_image(&bytes).map_err(|_| CLOSED)?;
    len(image.width, image.height).ok_or(CLOSED)?;
    Ok(Arc::new(image))
}

#[derive(Copy, Clone)]
struct Rect {
    x: i64,
    y: i64,
    w: u32,
    h: u32,
}
impl Rect {
    fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            x: x as i64 + w.min(0) as i64,
            y: y as i64 + h.min(0) as i64,
            w: w.unsigned_abs(),
            h: h.unsigned_abs(),
        }
    }
    fn full(img: &DecodedImage) -> Self {
        Self {
            x: 0,
            y: 0,
            w: img.width,
            h: img.height,
        }
    }
}

const BLACK: [u8; 4] = [0, 0, 0, 255];

struct Context {
    owner: Value,
    doc: Rc<RefCell<Document>>,
    node: NodeId,
    width: u32,
    height: u32,
}

fn checked_context(heap: &Heap, this: Value) -> Result<Context, NativeError> {
    let Value::Object(ctx) = this else {
        return Err(err_type("Expected 2D canvas context"));
    };
    let owner = heap
        .get_property(ctx, Wtf8::from_str("canvas"))
        .ok_or_else(|| err_type("Expected 2D canvas context"))?
        .value;
    let (doc, node, width, height) = canvas(heap, owner)?;
    if apis_rc(heap, owner)?
        .borrow()
        .gc_roots
        .borrow()
        .canvas
        .contexts
        .get(&node)
        != Some(&ctx)
    {
        return Err(err_type("Expected 2D canvas context"));
    }
    Ok(Context {
        owner,
        doc,
        node,
        width,
        height,
    })
}

fn rect_args(heap: &mut Heap, args: &[Value]) -> Result<Option<Rect>, NativeError> {
    if args.len() < 4 {
        return Err(err_type("Canvas rectangle needs four numeric arguments"));
    }
    let mut values = [0; 4];
    for (out, &arg) in values.iter_mut().zip(args) {
        let n = dom_rect_to_number(heap, arg)?;
        if !n.is_finite() {
            return Ok(None);
        }
        *out = n as i32;
    }
    let [x, y, w, h] = values;
    Ok(Some(Rect::new(x, y, w, h)))
}

fn fill_color(heap: &Heap, ctx: &Context) -> Result<[u8; 4], NativeError> {
    let api = apis_rc(heap, ctx.owner)?;
    let roots = api.borrow().gc_roots.clone();
    let color = roots
        .borrow()
        .canvas
        .fills
        .get(&ctx.node)
        .copied()
        .unwrap_or(BLACK);
    Ok(color)
}

fn fill_style(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    let ctx = checked_context(heap, this)?;
    let [r, g, b, a] = fill_color(heap, &ctx)?;
    let text = if a == 255 {
        format!("#{r:02x}{g:02x}{b:02x}")
    } else {
        format!("rgba({r}, {g}, {b}, {})", f64::from(a) / 255.)
    };
    str_of(&text, heap)
}

fn set_fill_style(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = checked_context(heap, this)?;
    let text = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    if let Some(c) = bowser_css::parse_css_color(&text) {
        let api = apis_rc(heap, ctx.owner)?;
        api.borrow()
            .gc_roots
            .borrow_mut()
            .canvas
            .fills
            .insert(ctx.node, [c.r, c.g, c.b, c.a]);
    }
    Ok(Value::Undefined)
}

fn paint_rect(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    clear: bool,
) -> Result<Value, NativeError> {
    let Some(r) = rect_args(heap, args)? else {
        return Ok(Value::Undefined);
    };
    let ctx = checked_context(heap, this)?;
    let w = i64::from(ctx.width);
    let h = i64::from(ctx.height);
    let left = r.x.max(0);
    let right = (r.x + i64::from(r.w)).min(w);
    let top = r.y.max(0);
    let bottom = (r.y + i64::from(r.h)).min(h);
    if left >= right || top >= bottom {
        return Ok(Value::Undefined);
    }
    let color = fill_color(heap, &ctx)?;
    if let Some(buf) = ctx.doc.borrow_mut().canvas_pixels_mut(ctx.node) {
        for y in top..bottom {
            let row = &mut buf[((y * w + left) * 4) as usize..((y * w + right) * 4) as usize];
            if clear {
                row.fill(0);
            } else {
                for pixel in row.chunks_exact_mut(4) {
                    over(pixel, &color);
                }
            }
        }
    }
    Ok(Value::Undefined)
}

fn fill_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    paint_rect(heap, this, args, false)
}

fn clear_rect(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    paint_rect(heap, this, args, true)
}

fn get_image_data(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let bounds = rect_args(heap, args)?;
    let ctx = checked_context(heap, this)?;
    let Some(r) = bounds else {
        return Err(err_type("Non-finite canvas readback rectangle"));
    };
    let Some(n) = len(r.w, r.h) else {
        return Err(NativeError::JsThrown(named_error(heap, "IndexSizeError")?));
    };
    let mut out = vec![0; n];
    let w = i64::from(ctx.width);
    let h = i64::from(ctx.height);
    let left = r.x.max(0);
    let right = (r.x + i64::from(r.w)).min(w);
    if left < right
        && let Some(src) = ctx.doc.borrow().canvas_pixels(ctx.node)
    {
        let count = ((right - left) * 4) as usize;
        for y in r.y.max(0)..(r.y + i64::from(r.h)).min(h) {
            let off = ((y * w + left) * 4) as usize;
            let into = (((y - r.y) * i64::from(r.w) + left - r.x) * 4) as usize;
            out[into..into + count].copy_from_slice(&src[off..off + count]);
        }
    }
    let api = apis_rc(heap, ctx.owner)?;
    let global = api
        .borrow()
        .gc_roots
        .borrow()
        .global
        .ok_or_else(|| err_type("No canvas realm"))?;
    let data = crate::builtin_typedarray::uint8clamped_from_bytes(heap, &out, global)?;
    with_temp_root(heap, data, |heap| {
        let result = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(result), |heap| {
            def_readonly(heap, result, "width", Value::Int(r.w as i32))?;
            def_readonly(heap, result, "height", Value::Int(r.h as i32))?;
            def_readonly(heap, result, "data", data)?;
            Ok(Value::Object(result))
        })
    })
}
/// Composite straight RGBA, preserving the destination under transparent
/// crop padding. Integer source-over arithmetic with final rounding.
fn over(dst: &mut [u8], src: &[u8]) {
    let a = src[3] as u32;
    if a == 0 {
        return;
    }
    if a == 255 || dst[3] == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let b = dst[3] as u32 * (255 - a);
    let alpha = a * 255 + b;
    for i in 0..3 {
        dst[i] = ((src[i] as u32 * a * 255 + dst[i] as u32 * b + alpha / 2) / alpha) as u8;
    }
    dst[3] = ((alpha + 127) / 255) as u8;
}

/// Integer rectangles with nearest-neighbour scaling. Clip to the destination
/// before iteration so huge offscreen coordinates do not expand the work.
fn blit(src: &DecodedImage, from: Rect, dst: &mut [u8], w: u32, h: u32, to: Rect, flip: bool) {
    if to.w == 0 || to.h == 0 || from.w == 0 || from.h == 0 {
        return;
    }
    let sample = |i: i64, n: u32, size: u32| ((2 * i + 1) * n as i64) / (2 * size as i64);
    for y in to.y.max(0)..(to.y + to.h as i64).min(h as i64) {
        let line = sample(y - to.y, from.h, to.h);
        let sy = from.y + if flip { from.h as i64 - 1 - line } else { line };
        if !(0..src.height as i64).contains(&sy) {
            continue;
        }
        for x in to.x.max(0)..(to.x + to.w as i64).min(w as i64) {
            let sx = from.x + sample(x - to.x, from.w, to.w);
            if !(0..src.width as i64).contains(&sx) {
                continue;
            }
            let a = (sy as usize * src.width as usize + sx as usize) * 4;
            let b = (y as usize * w as usize + x as usize) * 4;
            over(&mut dst[b..b + 4], &src.rgba[a..a + 4]);
        }
    }
}

fn named_error(heap: &mut Heap, name: &str) -> Result<Value, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let text = Value::Str(heap.alloc_str(name)?);
        def_readonly(heap, obj, "name", text)?;
        Ok(Value::Object(obj))
    })
}

fn draw_image(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    if !matches!(args.len(), 3 | 5 | 9) {
        return Err(err_type("drawImage: expected 3, 5 or 9 arguments"));
    }
    let Value::Object(ctx) = this else {
        return Err(err_type("Expected 2D canvas context"));
    };
    let mut coords = [0; 8];
    for (out, &value) in coords.iter_mut().zip(&args[1..]) {
        let n = dom_rect_to_number(heap, value)?;
        if !n.is_finite() {
            return Ok(Value::Undefined);
        }
        *out = n as i32;
    }
    let owner = heap
        .get_property(ctx, Wtf8::from_str("canvas"))
        .ok_or_else(|| err_type("Expected 2D canvas context"))?
        .value;
    let (doc, node, w, h) = canvas(heap, owner)?;
    if apis_rc(heap, owner)?
        .borrow()
        .gc_roots
        .borrow()
        .canvas
        .contexts
        .get(&node)
        != Some(&ctx)
    {
        return Err(err_type("Expected 2D canvas context"));
    }
    if let Ok(source_api) = apis_rc(heap, args[0])
        && !Rc::ptr_eq(&source_api, &apis_rc(heap, owner)?)
    {
        return Err(err_type("Invalid image source realm"));
    }
    let image = match snapshot(heap, args[0]) {
        Ok(image) => image,
        Err("TypeError") => return Err(err_type("Invalid image source")),
        Err(name) => return Err(NativeError::JsThrown(named_error(heap, name)?)),
    };
    let [x, y, a, b, dx, dy, c, d] = coords;
    let (from, to) = match args.len() {
        3 => (
            Rect::full(&image),
            Rect::new(x, y, image.width as i32, image.height as i32),
        ),
        5 => (Rect::full(&image), Rect::new(x, y, a, b)),
        _ => (Rect::new(x, y, a, b), Rect::new(dx, dy, c, d)),
    };
    if let Some(dst) = doc.borrow_mut().canvas_pixels_mut(node) {
        blit(&image, from, dst, w, h, to, false);
    }
    Ok(Value::Undefined)
}

fn bitmap_dimension(heap: &Heap, this: Value, width: bool) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("Expected ImageBitmap"));
    };
    let api = apis_rc(heap, this)?;
    let roots = api.borrow().gc_roots.clone();
    let cache = roots.borrow();
    let img = cache
        .canvas
        .bitmaps
        .get(&obj)
        .ok_or_else(|| err_type("Expected ImageBitmap"))?;
    Ok(Value::Int(
        img.as_ref()
            .map_or(0, |img| if width { img.width } else { img.height }) as i32,
    ))
}
fn bitmap_width(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    bitmap_dimension(heap, this, true)
}
fn bitmap_height(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    bitmap_dimension(heap, this, false)
}
fn close(heap: &mut Heap, this: Value, _: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("Expected ImageBitmap"));
    };
    let api = apis_rc(heap, this)?;
    let roots = api.borrow().gc_roots.clone();
    let mut guard = roots.borrow_mut();
    if let Some(img) = guard
        .canvas
        .bitmaps
        .get_mut(&obj)
        .ok_or_else(|| err_type("Expected ImageBitmap"))?
        .take()
    {
        guard.canvas.bytes -= img.rgba.len();
    }
    Ok(Value::Undefined)
}
fn reject(heap: &mut Heap, name: &str) -> Result<Value, NativeError> {
    let error = named_error(heap, name)?;
    with_temp_root(heap, error, |h| {
        crate::vm::promise_reject_static(h, Value::Undefined, &[error])
    })
}

pub(super) fn create_bitmap(
    heap: &mut Heap,
    _: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Some(&source) = args.first() else {
        return reject(heap, "TypeError");
    };
    let region = match args.len() {
        1 | 2 => None,
        5 | 6 => {
            let mut coords = [0; 4];
            for (out, &v) in coords.iter_mut().zip(&args[1..5]) {
                *out = dom_rect_to_number(heap, v)? as i32;
            }
            let [x, y, w, h] = coords;
            if w == 0 || h == 0 {
                return reject(heap, "RangeError");
            }
            Some(Rect::new(x, y, w, h))
        }
        _ => return reject(heap, "TypeError"),
    };
    let mut flip = false;
    let mut rw = None;
    let mut rh = None;
    if let Some(Value::Object(opts)) = args.get(if region.is_some() { 5 } else { 1 }) {
        flip = match dict_string_or(heap, *opts, "imageOrientation", "from-image")?.as_str() {
            "flipY" => true,
            "from-image" => false,
            _ => return reject(heap, "TypeError"),
        };
        for (key, out) in [("resizeWidth", &mut rw), ("resizeHeight", &mut rh)] {
            if let Some(v) = dict_get(heap, *opts, key)?
                && !v.is_undefined()
            {
                let n = dom_rect_to_number(heap, v)?;
                if !n.is_finite() || n < 1. || n > i32::MAX as f64 {
                    return reject(heap, CLOSED);
                }
                *out = Some(n as u32);
            }
        }
    }
    let image = match snapshot(heap, source) {
        Ok(img) => img,
        Err(name) => return reject(heap, name),
    };
    let rect = region.unwrap_or_else(|| Rect::full(&image));
    let aspect = |n: u32, a: u32, b: u32| {
        ((n as u64 * a as u64).div_ceil(b as u64)).min(u32::MAX as u64) as u32
    };
    let w = rw.unwrap_or_else(|| rh.map_or(rect.w, |h| aspect(h, rect.w, rect.h)));
    let h = rh.unwrap_or_else(|| rw.map_or(rect.h, |w| aspect(w, rect.h, rect.w)));
    let Some(size) = len(w, h) else {
        return reject(heap, CLOSED);
    };
    let api = apis_rc(heap, source)?;
    let id = api.borrow().id;
    let roots = api.borrow().gc_roots.clone();
    if size > LIMIT - roots.borrow().canvas.bytes {
        return reject(heap, CLOSED);
    }
    let result = if flip || region.is_some() || rw.is_some() || rh.is_some() {
        let mut rgba = vec![0; size];
        blit(
            &image,
            rect,
            &mut rgba,
            w,
            h,
            Rect { x: 0, y: 0, w, h },
            flip,
        );
        Arc::new(DecodedImage::from_rgba(w, h, rgba))
    } else {
        image
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_locked_data(heap, obj, CTX_KEY, Value::Int(id as i32))?;
        def_accessor(heap, obj, "width", bitmap_width, n_img_complete_set_noop)?;
        def_accessor(heap, obj, "height", bitmap_height, n_img_complete_set_noop)?;
        def_native(heap, obj, "close", close)?;
        {
            let mut guard = roots.borrow_mut();
            guard.canvas.bitmaps.insert(obj, Some(result));
            guard.canvas.bytes += size;
        }
        crate::vm::promise_resolve_static(heap, Value::Undefined, &[Value::Object(obj)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canvas_rect_pixels_and_typed_readback() {
        let mut vm = crate::Vm::new();
        let doc = Rc::new(RefCell::new(
            Document::parse_html(b"<canvas id=c width=3 height=2></canvas>").0,
        ));
        let ctx = vm
            .install_page_web_apis(
                doc.clone(),
                bowser_url::parse("http://127.0.0.1:8000/", None).unwrap(),
                "BowserFixture/1",
            )
            .expect("install");
        let correct = vm
            .eval(
                r#"
            var ctx = document.getElementById('c').getContext('2d');
            ctx.fillStyle = '#112233'; ctx.fillRect(-1,0,4,2);
            ctx.fillStyle = '#e63828'; ctx.fillRect(1,1,2,1);
            ctx.clearRect(2,1,1,1);
            var r = ctx.getImageData(-1,1,4,1);
            r.width === 4 && r.height === 1 &&
              r.data instanceof Uint8ClampedArray &&
              r.data[3] === 0 && r.data[4] === 17 && r.data[7] === 255 &&
              r.data[8] === 230 && r.data[11] === 255 && r.data[15] === 0;
        "#,
            )
            .unwrap();
        assert_eq!(correct, Value::Bool(true));
        vm.remove_page_web_apis(ctx);
    }

    #[test]
    fn current_document_raster_snapshot_tracks_source() {
        let mut vm = crate::Vm::new();
        let doc = Rc::new(RefCell::new(
            Document::parse_html(
                b"<img id=i src=/sprite.png><canvas id=c width=2 height=1></canvas>",
            )
            .0,
        ));
        let node = doc
            .borrow()
            .descendants(doc.borrow().root())
            .into_iter()
            .find(|&n| doc.borrow().get_attribute(n, "id") == Some("i"))
            .unwrap();
        let base = bowser_url::parse("http://127.0.0.1:8000/", None).unwrap();
        let url = bowser_url::parse("/sprite.png", Some(&base))
            .unwrap()
            .serialize();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "BowserFixture/1")
            .expect("install");
        let img = Arc::new(DecodedImage::from_rgba(
            2,
            1,
            vec![123, 40, 12, 255, 21, 44, 85, 255],
        ));
        install_canvas_images(ctx, HashMap::from([(node, (url, Some(img)))]));
        let current = vm.eval(r#"
            var img = document.getElementById('i'), ctx = document.getElementById('c').getContext('2d');
            ctx.drawImage(img,0,0);
            var rgba = ctx.getImageData(0,0,2,1).data;
            img.complete && img.naturalWidth === 2 && img.naturalHeight === 1 &&
                rgba[0] === 123 && rgba[4] === 21;
        "#).unwrap();
        assert_eq!(current, Value::Bool(true));
        // An ordinary source update has no loaded snapshot until its own fetch.
        assert_eq!(
            vm.eval("img.src='/other.png'; img.naturalWidth === 0;")
                .unwrap(),
            Value::Bool(true)
        );
        vm.remove_page_web_apis(ctx);
    }
    #[test]
    fn clipped_flip_and_source_over() {
        let img = DecodedImage::from_rgba(1, 2, vec![255, 0, 0, 128, 0, 255, 0, 255]);
        let mut dst = [0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0];
        blit(
            &img,
            Rect::full(&img),
            &mut dst,
            2,
            2,
            Rect::new(-1, 0, 2, 2),
            true,
        );
        assert_eq!(
            dst,
            [0, 255, 0, 255, 0, 0, 0, 0, 128, 0, 127, 255, 0, 0, 0, 0]
        );
    }
    #[test]
    fn bounded_allocations_and_signed_crops() {
        assert!(len(u32::MAX, u32::MAX).is_none());
        assert!(len(1, 0).is_none());
        let r = Rect::new(i32::MIN, 3, i32::MIN, -3);
        assert_eq!((r.x, r.y, r.w, r.h), (-4294967296, 0, 2147483648, 3));
    }
}
