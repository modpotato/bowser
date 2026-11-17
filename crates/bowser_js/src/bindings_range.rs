//! `Range` and a v1 `Selection` for the JS bindings.
//!
//! # What is real
//!
//! * `new Range()` and `document.createRange()` mint a collapsed range at
//!   the document root (`DomRange::new`).
//! * The full `Range.prototype` surface: `setStart`/`setEnd`, the four
//!   `set*Before`/`set*After` helpers, `collapse`, `selectNode`,
//!   `selectNodeContents`, `compareBoundaryPoints`, `deleteContents`,
//!   `extractContents`, `cloneContents`, `insertNode`, `surroundContents`,
//!   `cloneRange`, `toString`, `isPointInRange`, `intersectsNode`,
//!   `detach`, plus the readonly getters `startContainer`, `endContainer`,
//!   `startOffset`, `endOffset`, `commonAncestorContainer`, `collapsed`
//!   and the bowser-extension `detached`.
//! * `Range.START_TO_START` / `START_TO_END` / `END_TO_END` /
//!   `END_TO_START` constants on the constructor.
//! * `window.getSelection()` returns a single-range `Selection` surface
//!   (`rangeCount`, `getRangeAt`, `addRange`, `removeRange`,
//!   `removeAllRanges`, `collapse`, `extend`, `collapseToStart`,
//!   `collapseToEnd`, `selectAllChildren`, `type`, `toString`, plus the
//!   anchor/focus getters).
//!
//! # Storage and GC
//!
//! Every `DomRange` lives in [`RANGE_HOSTS`], a thread-local table keyed by
//! context id and addressed by a handle stamped on the instance as a hidden
//! property. The table stores plain data only ([`DomRange`] is two
//! [`NodeId`]s and offsets); **no `Gc` handle appears in a Rust-side table**
//! — the collector could free it behind our back. Instances and the
//! `Range.prototype`/`Selection.prototype` objects are rooted through the
//! ordinary object graph (global → `Range` ctor → `.prototype`), so the
//! host table can never outlive what it describes. Node results are
//! returned through the engine's canonical
//! [`wrap_node`](crate::bindings::wrap_node) (wrapper-cache identity).
//!
//! # Errors
//!
//! `bowser_dom`'s [`DomRangeError`] variants are reported as `TypeError`s
//! whose message carries the DOM name via its `Display`
//! (`"IndexSizeError: ..."`, the `PopoverError`/`DialogError` house style).
//! A bad `compareBoundaryPoints` `how` code is a `TypeError`; an
//! out-of-range `getRangeAt` index is an `IndexSizeError`.
//!
//! # Divergences (v1, documented as pinned by tests)
//!
//! * **One range per selection.** `window.getSelection()` hands back a
//!   fresh `Selection` view whose backing store is a single selected
//!   `Range` handle per context (Chrome keeps a list). `rangeCount` is
//!   therefore `0` or `1`, and `removeRange` only clears when handed the
//!   selected range.
//! * **`Selection.collapse(node, offset)` collapses the selected range**
//!   when one exists (start = end = `(node, offset)`); with no selected
//!   range it is a no-op (there is no live anchor to move).
//! * **`detached` / `detach()`** are the legacy no-op surface: `detached`
//!   is always `false` and `detach()` returns `undefined`.
//! * **`compareBoundaryPoints` reads the source range out of the same
//!   context's table** (a `Range` from another context is a
//!   `WrongDocumentError`-shaped `TypeError`), matching the DOM root
//!   check `DomRange::compare_boundary_points` already performs.
//! * **No live-range mutation fixups.** The DOM crate's range core does
//!   not carry the spec's live-range lists (its module docs say so);
//!   a range whose containers shrink under it fails closed (an
//!   `IndexSizeError` from `validate`) instead of being adjusted.
//! * Ranges are only freed in [`remove_range_context`], not by GC, so a
//!   page that mints ranges in a loop grows the table until the context
//!   dies (the blob/IDB host-table discipline; no finalization hook is
//!   reachable from a bindings island).
//! * **`surroundContents` re-spans with pre-extract offsets.** The DOM
//!   core's final `selectNodeContents(newParent)` reuses the child snapshot
//!   taken before the extraction, so `endOffset` reads the old length
//!   (`1` for the single pre-split text child where the spec would report
//!   the wrapped run's length). Pinned by the `surround_contents` test.
//! * **`Selection.anchor`/`focus` are tracked separately from the stored
//!   range** so `extend()` can make a backwards selection. The stored range
//!   stays normalised (`start <= end`); mutating it directly through
//!   `getRangeAt(0).setStart(...)` does not update the anchor/focus pair until
//!   the next selection method re-frames it. `setBaseAndExtent` is still
//!   absent in v1.
//!
//! # Tree-snapshot resync
//!
//! `deleteContents`/`extractContents`/`insertNode`/`surroundContents` splice
//! the arena directly, behind the element wrappers' cached `children` /
//! `textContent` snapshots. Each of them therefore ends by calling
//! [`crate::bindings::after_dom_mutation_all`] (a thin `pub(crate)` wrapper
//! over the bindings' own `after_dom_mutation` ancestor walk) over the boundary
//! containers, their parents, and any inserted node, so the very next
//! `el.textContent` / `el.childNodes` read sees the new tree.
//!
//! # Wiring (orchestrator)
//!
//! `mod bindings_range;` is already in `lib.rs`. What remains:
//!
//! * `bindings.rs` `install_web_apis_inner`: `crate::bindings_range::
//!   install_range(heap, global, ContextId(id))?;`
//! * `bindings.rs` `remove_context`: `crate::bindings_range::
//!   remove_range_context(ctx);`
//! * On the document wrapper: `def_native(heap, doc_obj, "createRange",
//!   crate::bindings_range::n_document_create_range)?;`
//! * On the global: `def_native(heap, global, "getSelection",
//!   crate::bindings_range::n_get_selection)?;`
//!
//! No timers, no invoker, no event-loop task: the whole surface is
//! synchronous native calls.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::range::{CompareHow, DomRange, RangeBoundary, compare_boundary_points};
use bowser_dom::{Document, NodeId, RangeError as DomRangeError};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, after_dom_mutation_all, def_accessor, def_native, err_type,
    web_apis, with_temp_root, wrap_node,
};
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Hidden slot: the context id that minted the instance (module-local; the
/// engine-shared [`CTX_KEY`] is stamped alongside for `apis_rc`).
const RANGE_CTX_KEY: &str = "\u{0}bowser:range-ctx";

/// Hidden slot: the host-table handle for a `Range` instance.
const RANGE_HANDLE_KEY: &str = "\u{0}bowser:range-id";

/// The engine's own node-handle slot (mirrored; `bindings::NODE_KEY` is
/// private to that module, the same mirror `bindings_treewalk` keeps).
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// Per-context range store and the installed interface prototypes (the
/// latter for direct-native-call construction; they are reachable through
/// the global's constructors, so the raw handles add no reachability).
struct RangeHost {
    next_handle: u32,
    ranges: HashMap<u32, DomRange>,
    range_proto: Option<Gc<Object>>,
    selection_proto: Option<Gc<Object>>,
    /// The selection's single range handle (`None` = no ranges).
    selected: Option<u32>,
    /// The selection's independent anchor/focus points. `DomRange` always
    /// normalises start <= end, so a backwards selection needs its own pair.
    sel_anchor: Option<RangeBoundary>,
    sel_focus: Option<RangeBoundary>,
}

thread_local! {
    static RANGE_HOSTS: RefCell<HashMap<u32, RangeHost>> = RefCell::new(HashMap::new());
}

fn host<R>(ctx: u32, f: impl FnOnce(&mut RangeHost) -> R) -> Result<R, NativeError> {
    RANGE_HOSTS.with(|h| {
        h.borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("Range context is gone"))
    })
}

fn next_handle(ctx: u32) -> u32 {
    RANGE_HOSTS.with(|h| {
        let mut hosts = h.borrow_mut();
        let entry = hosts.entry(ctx).or_insert_with(RangeHost::new);
        let handle = entry.next_handle;
        entry.next_handle = handle.wrapping_add(1).max(1);
        handle
    })
}

impl RangeHost {
    fn new() -> Self {
        RangeHost {
            next_handle: 1,
            ranges: HashMap::new(),
            range_proto: None,
            selection_proto: None,
            selected: None,
            sel_anchor: None,
            sel_focus: None,
        }
    }
}

fn range_proto(ctx: u32) -> Option<Gc<Object>> {
    RANGE_HOSTS.with(|h| h.borrow().get(&ctx)?.range_proto)
}

fn selection_proto(ctx: u32) -> Option<Gc<Object>> {
    RANGE_HOSTS.with(|h| h.borrow().get(&ctx)?.selection_proto)
}

/// The selection's anchor/focus pair, when a selection exists.
fn selection_boundaries(ctx: u32) -> Option<(RangeBoundary, RangeBoundary)> {
    RANGE_HOSTS.with(|h| {
        let host = h.borrow();
        let host = host.get(&ctx)?;
        Some((host.sel_anchor?, host.sel_focus?))
    })
}

/// Re-frame the stored anchor/focus around the normalised range after a
/// selection method that replaces the whole selection.
fn reframe_selection(ctx: u32, range: &DomRange) -> Result<Value, NativeError> {
    host(ctx, |h| {
        h.sel_anchor = Some(range.start());
        h.sel_focus = Some(range.end());
    })?;
    Ok(Value::Undefined)
}

/// Install a fresh selection range at `point`, used by `extend`/`selectAllChildren`
/// when there was no selection yet.
fn seed_selection(
    ctx: u32,
    range: DomRange,
    anchor: RangeBoundary,
    focus: RangeBoundary,
) -> Result<Value, NativeError> {
    let handle = next_handle(ctx);
    host(ctx, |h| {
        h.ranges.insert(handle, range);
        h.selected = Some(handle);
        h.sel_anchor = Some(anchor);
        h.sel_focus = Some(focus);
    })?;
    Ok(Value::Undefined)
}

/// Drop a context's range store; call alongside `bindings::remove_context`.
/// Idempotent and safe for an unknown id.
pub fn remove_range_context(ctx: ContextId) {
    RANGE_HOSTS.with(|h| {
        h.borrow_mut().remove(&ctx.0);
    });
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

fn range_err(e: DomRangeError) -> NativeError {
    err_type(e.to_string())
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// The context id behind an instance's hidden slot.
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(RANGE_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The host handle behind an instance's hidden slot.
fn handle_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(RANGE_HANDLE_KEY)) {
        Some(p) => match p.value {
            Value::Int(h) if h > 0 => Ok(h as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The node a wrapper argument names, accepting the handle-less document
/// wrapper by identity (the `bindings_treewalk` resolution shape).
fn resolve_node(
    heap: &mut Heap,
    v: Value,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    what: &str,
) -> Result<NodeId, NativeError> {
    let Value::Object(obj) = v else {
        return Err(type_error(format!(
            "{what}: parameter 1 is not of type 'Node'."
        )));
    };
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        && let Value::Int(h) = p.value
    {
        let g = apis.borrow();
        return g
            .node_of_handle(h as u32)
            .ok_or_else(|| type_error(format!("{what}: stale node handle")));
    }
    let mut g = apis.borrow_mut();
    let doc_root = crate::bindings::target_node(heap, v, &g)?;
    let canonical = wrap_node(heap, &mut g, doc_root).map_err(|_| NativeError::OutOfMemory)?;
    if canonical == v {
        Ok(doc_root)
    } else {
        Err(type_error(format!(
            "{what}: parameter 1 is not of type 'Node'."
        )))
    }
}

/// WebIDL `unsigned long` (`ToNumber`, modulo 2^32; the bindings helper is
/// crate-private to `bindings.rs`, mirrored here as `bindings_treewalk` does).
fn to_u32_webidl(v: Value) -> Result<u32, NativeError> {
    let n = crate::builtin_object_array::to_number(v)?;
    if !n.is_finite() {
        return Ok(0);
    }
    let m = n.trunc() % 4294967296.0;
    Ok((if m < 0.0 { m + 4294967296.0 } else { m }) as u32)
}

/// Wrap a node for a result, mapping a dead document to the usual OOM-shaped
/// failure (every binding reports `document is gone` as a `TypeError`).
fn wrap_result(
    heap: &mut Heap,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    node: NodeId,
) -> Result<Value, NativeError> {
    let mut g = apis.borrow_mut();
    wrap_node(heap, &mut g, node).map_err(|_| NativeError::OutOfMemory)
}

/// The JS value for a node id. `wrap_node` already maps the document node to
/// the installed document wrapper (its only JS identity) and never mints a
/// cache entry for it, so this is the plain canonical wrap.
fn wrap_or_document(
    heap: &mut Heap,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    node: NodeId,
) -> Result<Value, NativeError> {
    let mut g = apis.borrow_mut();
    wrap_node(heap, &mut g, node).map_err(|_| NativeError::OutOfMemory)
}

/// The context a constructor runs in: `new.target`'s own context stamp (the
/// VM `new` path), else the receiver's (direct native calls, the treewalk
/// precedent).
fn ctor_ctx(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        return Ok(i as u32);
    }
    Ok(crate::bindings::apis_rc(heap, this)?
        .borrow()
        .context_id()
        .0)
}

/// Mint a `Range` instance for `handle`: ordinary object, interface
/// prototype, context stamps.
fn mint_range(heap: &mut Heap, ctx: u32, handle: u32) -> Result<Value, NativeError> {
    let proto = range_proto(ctx).map(Value::Object).unwrap_or(Value::Null);
    let instance = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(instance), |heap| {
        heap.set_prototype(instance, proto);
        def(heap, instance, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, instance, RANGE_CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, instance, RANGE_HANDLE_KEY, Value::Int(handle as i32))?;
        Ok::<(), AllocError>(())
    })
    .map_err(|_: AllocError| NativeError::OutOfMemory)?;
    Ok(Value::Object(instance))
}

/// Mint a range in `ctx` at the document root and return its wrapper.
fn new_range_in(heap: &mut Heap, ctx: u32) -> Result<Value, NativeError> {
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    let doc = apis.borrow().live_document()?;
    let range = DomRange::new(&doc.borrow());
    let handle = next_handle(ctx);
    host(ctx, |h| h.ranges.insert(handle, range))?;
    mint_range(heap, ctx, handle)
}
// ---------------------------------------------------------------------------
// Range state access
// ---------------------------------------------------------------------------

/// One loaded range: the host clone, its keys, and its context's web APIs.
struct Loaded {
    ctx: u32,
    handle: u32,
    range: DomRange,
    apis: Rc<RefCell<crate::bindings::WebApis>>,
}

impl Loaded {
    fn doc(&self) -> Result<Rc<RefCell<Document>>, NativeError> {
        self.apis.borrow().live_document()
    }

    fn save(&self) -> Result<(), NativeError> {
        let range = self.range.clone();
        let handle = self.handle;
        host(self.ctx, |h| {
            h.ranges.insert(handle, range);
        })
    }

    fn wrap(&mut self, heap: &mut Heap, node: NodeId) -> Result<Value, NativeError> {
        let apis = self.apis.clone();
        wrap_result(heap, &apis, node)
    }

    fn wrap_any(&mut self, heap: &mut Heap, node: NodeId) -> Result<Value, NativeError> {
        let apis = self.apis.clone();
        wrap_or_document(heap, &apis, node)
    }
}

fn load(heap: &Heap, this: Value, what: &str) -> Result<Loaded, NativeError> {
    let ctx = ctx_of(heap, this, what)?;
    let handle = handle_of(heap, this, what)?;
    let range = host(ctx, |h| h.ranges.get(&handle).cloned())?
        .ok_or_else(|| type_error(format!("{what}: range state is gone")))?;
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    Ok(Loaded {
        ctx,
        handle,
        range,
        apis,
    })
}

fn arg(args: &[Value], i: usize) -> Value {
    args.get(i).copied().unwrap_or(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Readonly getters
// ---------------------------------------------------------------------------

fn n_start_container_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "startContainer")?;
    // The host clone is read-only here; `save` would re-insert the same
    // value, so leave the store untouched (a getter must not mutate).
    let node = l.range.start().container;
    l.wrap_any(heap, node)
}

fn n_end_container_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "endContainer")?;
    let node = l.range.end().container;
    l.wrap_any(heap, node)
}

fn n_start_offset_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "startOffset")?;
    Ok(Value::Int(l.range.start().offset as i32))
}

fn n_end_offset_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "endOffset")?;
    Ok(Value::Int(l.range.end().offset as i32))
}

fn n_common_ancestor_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "commonAncestorContainer")?;
    let doc = l.doc()?;
    let node = l.range.common_ancestor_container(&doc.borrow());
    l.wrap_any(heap, node)
}

fn n_collapsed_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "collapsed")?;
    Ok(Value::Bool(l.range.is_collapsed()))
}

/// `Range.detached` is a bowser extension: the DOM core has no detach state
/// (`detach()` has been a no-op for years), so this is always `false`.
fn n_detached_get(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Bool(false))
}

// ---------------------------------------------------------------------------
// Boundary setters
// ---------------------------------------------------------------------------

fn n_set_start(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setStart")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setStart")?;
    let offset = to_u32_webidl(arg(args, 1))?;
    let doc = l.doc()?;
    l.range
        .set_start(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_set_end(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setEnd")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setEnd")?;
    let offset = to_u32_webidl(arg(args, 1))?;
    let doc = l.doc()?;
    l.range
        .set_end(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_set_start_before(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setStartBefore")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setStartBefore")?;
    let doc = l.doc()?;
    l.range
        .set_start_before(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_set_start_after(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setStartAfter")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setStartAfter")?;
    let doc = l.doc()?;
    l.range
        .set_start_after(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_set_end_before(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setEndBefore")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setEndBefore")?;
    let doc = l.doc()?;
    l.range
        .set_end_before(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_set_end_after(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "setEndAfter")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "setEndAfter")?;
    let doc = l.doc()?;
    l.range
        .set_end_after(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_collapse(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "collapse")?;
    let to_start = arg(args, 0).is_truthy();
    l.range.collapse(to_start);
    l.save()?;
    Ok(Value::Undefined)
}

fn n_select_node(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "selectNode")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "selectNode")?;
    let doc = l.doc()?;
    l.range
        .select_node(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

fn n_select_node_contents(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "selectNodeContents")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "selectNodeContents")?;
    let doc = l.doc()?;
    l.range
        .select_node_contents(&doc.borrow(), node)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Comparison, content algorithms, stringification
// ---------------------------------------------------------------------------

fn n_compare_boundary_points(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let l = load(heap, this, "compareBoundaryPoints")?;
    // Spec step 1: an unknown `how` is a TypeError.
    let code = to_u32_webidl(arg(args, 0))?;
    let how = CompareHow::from_code(code as u16)
        .ok_or_else(|| type_error("compareBoundaryPoints: invalid how argument"))?;
    // The source range is looked up in the same context's store.
    let other_ctx = ctx_of(heap, arg(args, 1), "compareBoundaryPoints")?;
    let other_handle = handle_of(heap, arg(args, 1), "compareBoundaryPoints")?;
    if other_ctx != l.ctx {
        return Err(range_err(DomRangeError::WrongDocumentError));
    }
    let other = host(l.ctx, |h| h.ranges.get(&other_handle).cloned())?
        .ok_or_else(|| type_error("compareBoundaryPoints: source range is gone"))?;
    let doc = l.doc()?;
    let ord = l
        .range
        .compare_boundary_points(&doc.borrow(), how, &other)
        .map_err(range_err)?;
    l.save()?;
    Ok(Value::Int(match ord {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }))
}

/// The ancestors whose snapshots a content algorithm may stale: the start
/// and end containers (span boundaries) plus each one's parent (a node's
/// own `children` may change, and so may its parent's).
fn touched_before(_heap: &Heap, l: &Loaded) -> Result<Vec<NodeId>, NativeError> {
    let doc = l.doc()?;
    let doc = doc.borrow();
    let start = l.range.start().container;
    let end = l.range.end().container;
    let mut touched: Vec<NodeId> = vec![start, end];
    if let Some(p) = doc.parent(start) {
        touched.push(p);
    }
    if let Some(p) = doc.parent(end) {
        touched.push(p);
    }
    Ok(touched)
}

/// Re-sync the wrappers a range-core splice staled: the
/// `after_dom_mutation` ancestor walk (the same shared helper the
/// `appendChild`/`insertBefore`/`removeChild` natives use).
fn resync(
    heap: &mut Heap,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
    touched: &[NodeId],
) -> Result<(), NativeError> {
    let mut g = apis.borrow_mut();
    after_dom_mutation_all(heap, &mut g, touched)
}

fn n_delete_contents(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "deleteContents")?;
    let doc = l.doc()?;
    // Capture the touched nodes *before* the splice so the resync below
    // covers every ancestor whose snapshots went stale (the range core
    // edits the tree directly; it owns no wrappers).
    let touched = touched_before(heap, &l)?;
    l.range
        .delete_contents(&mut doc.borrow_mut())
        .map_err(range_err)?;
    l.save()?;
    resync(heap, &l.apis, &touched)?;
    Ok(Value::Undefined)
}

fn n_extract_contents(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "extractContents")?;
    let doc = l.doc()?;
    let touched = touched_before(heap, &l)?;
    let frag = l
        .range
        .extract_contents(&mut doc.borrow_mut())
        .map_err(range_err)?;
    l.save()?;
    resync(heap, &l.apis, &touched)?;
    l.wrap(heap, frag)
}

fn n_clone_contents(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "cloneContents")?;
    let doc = l.doc()?;
    let frag = l
        .range
        .clone_contents(&mut doc.borrow_mut())
        .map_err(range_err)?;
    l.save()?;
    l.wrap(heap, frag)
}

fn n_insert_node(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "insertNode")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "insertNode")?;
    let doc = l.doc()?;
    let mut touched = touched_before(heap, &l)?;
    touched.push(node);
    l.range
        .insert_node(&mut doc.borrow_mut(), node)
        .map_err(range_err)?;
    l.save()?;
    resync(heap, &l.apis, &touched)?;
    Ok(Value::Undefined)
}

fn n_surround_contents(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let mut l = load(heap, this, "surroundContents")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "surroundContents")?;
    let doc = l.doc()?;
    let mut touched = touched_before(heap, &l)?;
    touched.push(node);
    l.range
        .surround_contents(&mut doc.borrow_mut(), node)
        .map_err(range_err)?;
    l.save()?;
    resync(heap, &l.apis, &touched)?;
    Ok(Value::Undefined)
}

fn n_clone_range(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "cloneRange")?;
    let cloned = l.range.clone_range();
    let handle = next_handle(l.ctx);
    host(l.ctx, |h| h.ranges.insert(handle, cloned))?;
    mint_range(heap, l.ctx, handle)
}

fn n_to_string(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "toString")?;
    let doc = l.doc()?;
    let s = l.range.to_string(&doc.borrow());
    heap.alloc_str(&s)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

fn n_is_point_in_range(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "isPointInRange")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "isPointInRange")?;
    let offset = to_u32_webidl(arg(args, 1))?;
    let doc = l.doc()?;
    Ok(Value::Bool(l.range.is_point_in_range(
        &doc.borrow(),
        node,
        offset,
    )))
}

fn n_intersects_node(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let l = load(heap, this, "intersectsNode")?;
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "intersectsNode")?;
    let doc = l.doc()?;
    Ok(Value::Bool(l.range.intersects_node(&doc.borrow(), node)))
}

fn n_detach(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}
// ---------------------------------------------------------------------------
// Constructors and window/document hooks
// ---------------------------------------------------------------------------

/// `new Range()`: a collapsed range at the document root.
fn n_range_ctor(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this)?;
    new_range_in(heap, ctx)
}

/// `document.createRange()`.
///
/// WIRING: the orchestrator defines this on the document wrapper
/// (`def_native(heap, doc_obj, "createRange", ...)`), exactly like
/// `createElement`/`createComment`.
pub(crate) fn n_document_create_range(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = crate::bindings::apis_rc(heap, this)?
        .borrow()
        .context_id()
        .0;
    new_range_in(heap, ctx)
}

/// Mint a `Selection` view (stateless wrapper: the store lives in the host).
fn mint_selection(heap: &mut Heap, ctx: u32) -> Result<Value, NativeError> {
    let proto = selection_proto(ctx)
        .map(Value::Object)
        .unwrap_or(Value::Null);
    let instance = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(instance), |heap| {
        heap.set_prototype(instance, proto);
        def(heap, instance, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, instance, RANGE_CTX_KEY, Value::Int(ctx as i32))?;
        Ok::<(), AllocError>(())
    })
    .map_err(|_: AllocError| NativeError::OutOfMemory)?;
    Ok(Value::Object(instance))
}

/// `window.getSelection()`.
///
/// WIRING: the orchestrator defines this on the global
/// (`def_native(heap, global, "getSelection", ...)`).
pub(crate) fn n_get_selection(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = crate::bindings::apis_rc(heap, this)?
        .borrow()
        .context_id()
        .0;
    mint_selection(heap, ctx)
}

// ---------------------------------------------------------------------------
// Selection natives
// ---------------------------------------------------------------------------

/// The selected range, when the selection is non-empty.
fn load_selected(heap: &Heap, this: Value, what: &str) -> Result<Option<Loaded>, NativeError> {
    let ctx = ctx_of(heap, this, what)?;
    let Some(handle) = RANGE_HOSTS.with(|h| h.borrow().get(&ctx).and_then(|h| h.selected)) else {
        return Ok(None);
    };
    let range = host(ctx, |h| h.ranges.get(&handle).cloned())?
        .ok_or_else(|| type_error(format!("{what}: range state is gone")))?;
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    Ok(Some(Loaded {
        ctx,
        handle,
        range,
        apis,
    }))
}

fn n_sel_range_count_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "rangeCount")?;
    let has = RANGE_HOSTS.with(|h| h.borrow().get(&ctx).is_some_and(|h| h.selected.is_some()));
    Ok(Value::Int(if has { 1 } else { 0 }))
}

fn n_sel_get_range_at(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    // v1: exactly one stored range, so only index 0 exists.
    let idx = to_u32_webidl(arg(args, 0))?;
    let selected = load_selected(heap, this, "getRangeAt")?;
    match (idx, selected) {
        (0, Some(l)) => mint_range(heap, l.ctx, l.handle),
        _ => Err(range_err(DomRangeError::IndexSizeError)),
    }
}

fn n_sel_add_range(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let range_arg = arg(args, 0);
    let range_ctx = ctx_of(heap, range_arg, "addRange")?;
    let handle = handle_of(heap, range_arg, "addRange")?;
    let ctx = ctx_of(heap, this, "addRange")?;
    if range_ctx != ctx {
        return Err(range_err(DomRangeError::WrongDocumentError));
    }
    let range = host(ctx, |h| h.ranges.get(&handle).cloned())?
        .ok_or_else(|| type_error("addRange: range state is gone"))?;
    host(ctx, |h| h.selected = Some(handle))?;
    reframe_selection(ctx, &range)
}

fn n_sel_remove_range(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let range_arg = arg(args, 0);
    let handle = handle_of(heap, range_arg, "removeRange")?;
    let ctx = ctx_of(heap, this, "removeRange")?;
    host(ctx, |h| {
        if h.selected == Some(handle) {
            h.selected = None;
            h.sel_anchor = None;
            h.sel_focus = None;
        }
    })?;
    Ok(Value::Undefined)
}

fn n_sel_remove_all(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "removeAllRanges")?;
    host(ctx, |h| {
        h.selected = None;
        h.sel_anchor = None;
        h.sel_focus = None;
    })?;
    Ok(Value::Undefined)
}

/// `Selection.collapse(node, offset)`: collapse the selected range in place
/// (a no-op when the selection has no range, the documented v1 divergence).
fn n_sel_collapse(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Some(mut l) = load_selected(heap, this, "collapse")? else {
        return Ok(Value::Undefined);
    };
    let apis = l.apis.clone();
    let node = resolve_node(heap, arg(args, 0), &apis, "collapse")?;
    let offset = to_u32_webidl(arg(args, 1))?;
    let doc = l.doc()?;
    l.range
        .set_start(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.range
        .set_end(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.save()?;
    reframe_selection(l.ctx, &l.range)
}

fn n_sel_anchor_node_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    match load_selected(heap, this, "anchorNode")? {
        Some(mut l) => {
            let node = selection_boundaries(l.ctx)
                .map(|(a, _)| a.container)
                .unwrap_or_else(|| l.range.start().container);
            l.wrap_any(heap, node)
        }
        None => Ok(Value::Null),
    }
}

fn n_sel_focus_node_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    match load_selected(heap, this, "focusNode")? {
        Some(mut l) => {
            let node = selection_boundaries(l.ctx)
                .map(|(_, f)| f.container)
                .unwrap_or_else(|| l.range.end().container);
            l.wrap_any(heap, node)
        }
        None => Ok(Value::Null),
    }
}

fn n_sel_anchor_offset_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    match load_selected(heap, this, "anchorOffset")? {
        Some(l) => Ok(Value::Int(
            selection_boundaries(l.ctx)
                .map(|(a, _)| a.offset)
                .unwrap_or_else(|| l.range.start().offset) as i32,
        )),
        None => Ok(Value::Int(0)),
    }
}

fn n_sel_focus_offset_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    match load_selected(heap, this, "focusOffset")? {
        Some(l) => Ok(Value::Int(
            selection_boundaries(l.ctx)
                .map(|(_, f)| f.offset)
                .unwrap_or_else(|| l.range.end().offset) as i32,
        )),
        None => Ok(Value::Int(0)),
    }
}

/// Validate a point against a document by trying it as a range boundary on
/// a throwaway clone (`DomRange` has no public standalone point validator).
fn valid_point(
    doc: &Document,
    probe: &DomRange,
    node: NodeId,
    offset: u32,
) -> Result<(), NativeError> {
    let mut clone = probe.clone();
    clone.set_start(doc, node, offset).map_err(range_err)
}

/// Build the normalised (`start <= end`) range for an anchor/focus pair.
fn range_for_points(
    doc: &Document,
    anchor: RangeBoundary,
    focus: RangeBoundary,
) -> Result<DomRange, NativeError> {
    let (lo, hi) = if compare_boundary_points(doc, anchor, focus) == Ordering::Greater {
        (focus, anchor)
    } else {
        (anchor, focus)
    };
    let mut range = DomRange::new(doc);
    range
        .set_start(doc, lo.container, lo.offset)
        .map_err(range_err)?;
    range
        .set_end(doc, hi.container, hi.offset)
        .map_err(range_err)?;
    Ok(range)
}

/// Replace a selection's anchor/focus and its normalised range. When no
/// selection exists yet, `extend` and `setBaseAndExtent` create one.
fn set_selection_points(
    ctx: u32,
    doc: &Document,
    anchor: RangeBoundary,
    focus: RangeBoundary,
) -> Result<Value, NativeError> {
    let range = range_for_points(doc, anchor, focus)?;
    match load_selected_handle(ctx) {
        Some(handle) => host(ctx, |h| {
            h.ranges.insert(handle, range);
            h.sel_anchor = Some(anchor);
            h.sel_focus = Some(focus);
        })
        .map(|()| Value::Undefined),
        None => seed_selection(ctx, range, anchor, focus),
    }
}

fn load_selected_handle(ctx: u32) -> Option<u32> {
    RANGE_HOSTS.with(|h| h.borrow().get(&ctx)?.selected)
}

/// `Selection.extend(node, offset)`: move only the focus, preserving the
/// anchor (so a backwards selection stays backwards).
fn n_sel_extend(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "extend")?;
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    let node = resolve_node(heap, arg(args, 0), &apis, "extend")?;
    let offset = to_u32_webidl(arg(args, 1))?;
    let doc = apis.borrow().live_document()?;
    let point = RangeBoundary::new(node, offset);
    let anchor = selection_boundaries(ctx).map(|(a, _)| a).unwrap_or(point);
    let probe = match load_selected_handle(ctx) {
        Some(handle) => host(ctx, |h| h.ranges.get(&handle).cloned())?
            .ok_or_else(|| type_error("extend: range state is gone"))?,
        None => DomRange::new(&doc.borrow()),
    };
    valid_point(&doc.borrow(), &probe, node, offset)?;
    set_selection_points(ctx, &doc.borrow(), anchor, point)
}

/// `Selection.setBaseAndExtent(baseNode, baseOffset, focusNode, focusOffset)`.
fn n_sel_set_base_and_extent(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "setBaseAndExtent")?;
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    let base_node = resolve_node(heap, arg(args, 0), &apis, "setBaseAndExtent")?;
    let base_offset = to_u32_webidl(arg(args, 1))?;
    let focus_node = resolve_node(heap, arg(args, 2), &apis, "setBaseAndExtent")?;
    let focus_offset = to_u32_webidl(arg(args, 3))?;
    let doc = apis.borrow().live_document()?;
    let probe = DomRange::new(&doc.borrow());
    valid_point(&doc.borrow(), &probe, base_node, base_offset)?;
    valid_point(&doc.borrow(), &probe, focus_node, focus_offset)?;
    set_selection_points(
        ctx,
        &doc.borrow(),
        RangeBoundary::new(base_node, base_offset),
        RangeBoundary::new(focus_node, focus_offset),
    )
}

/// Collapse to the document-order start/end of the selection (which need not
/// be the anchor when the selection is backwards).
fn collapse_to_edge(
    heap: &mut Heap,
    this: Value,
    what: &str,
    to_end: bool,
) -> Result<Value, NativeError> {
    let Some(mut l) = load_selected(heap, this, what)? else {
        return Ok(Value::Undefined);
    };
    let Some((a, f)) = selection_boundaries(l.ctx) else {
        return Ok(Value::Undefined);
    };
    let point = if compare_boundary_points(&l.doc()?.borrow(), a, f) == Ordering::Greater {
        if to_end { a } else { f }
    } else if to_end {
        f
    } else {
        a
    };
    let (node, offset) = (point.container, point.offset);
    let doc = l.doc()?;
    l.range
        .set_start(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.range
        .set_end(&doc.borrow(), node, offset)
        .map_err(range_err)?;
    l.save()?;
    reframe_selection(l.ctx, &l.range)
}

fn n_sel_collapse_to_start(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    collapse_to_edge(heap, this, "collapseToStart", false)
}

fn n_sel_collapse_to_end(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    collapse_to_edge(heap, this, "collapseToEnd", true)
}

/// `Selection.selectAllChildren(node)`: replace the selection with all of
/// `node`'s children (always a forward selection).
fn n_sel_select_all_children(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "selectAllChildren")?;
    let apis = web_apis(ContextId(ctx)).ok_or_else(|| type_error("Range context is gone"))?;
    let node = resolve_node(heap, arg(args, 0), &apis, "selectAllChildren")?;
    let doc = apis.borrow().live_document()?;
    let mut range = match load_selected_handle(ctx) {
        Some(handle) => host(ctx, |h| h.ranges.get(&handle).cloned())?
            .ok_or_else(|| type_error("selectAllChildren: range state is gone"))?,
        None => DomRange::new(&doc.borrow()),
    };
    range
        .select_node_contents(&doc.borrow(), node)
        .map_err(range_err)?;
    let (anchor, focus) = (range.start(), range.end());
    match load_selected_handle(ctx) {
        Some(handle) => host(ctx, |h| {
            h.ranges.insert(handle, range);
            h.sel_anchor = Some(anchor);
            h.sel_focus = Some(focus);
        })
        .map(|()| Value::Undefined),
        None => seed_selection(ctx, range, anchor, focus),
    }
}

/// `Selection.type`: `"None"`, `"Caret"` or `"Range"`.
fn n_sel_type_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "type")?;
    let state = match (load_selected_handle(ctx), selection_boundaries(ctx)) {
        (Some(_), Some((a, f))) if a != f => "Range",
        (Some(_), Some(_)) => "Caret",
        _ => "None",
    };
    heap.alloc_str(state)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

/// `Selection.toString()` returns the text of its normalised range.
fn n_sel_to_string(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    // The spec's empty selection stringifies to the empty string. Only a
    // lost *range state* (an arena inconsistency) is an error here.
    let Some(l) = load_selected(heap, this, "toString")? else {
        return heap
            .alloc_str("")
            .map(Value::Str)
            .map_err(|_| NativeError::OutOfMemory);
    };
    let s = l.range.to_string(&l.doc()?.borrow());
    heap.alloc_str(&s)
        .map(Value::Str)
        .map_err(|_| NativeError::OutOfMemory)
}

fn n_sel_is_collapsed_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    match load_selected(heap, this, "isCollapsed")? {
        Some(l) => Ok(Value::Bool(
            selection_boundaries(l.ctx).is_none_or(|(a, f)| a == f) && l.range.is_collapsed(),
        )),
        None => Ok(Value::Bool(true)),
    }
}

// `Selection.type` is omitted in v1 (no focus events to derive it from).

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// Hidden slot on the global rooting the `Selection.prototype` object (it
/// has no constructor of its own, so the object graph must hold it).
const SELECTION_PROTO_KEY: &str = "\u{0}bowser:range-selection-proto";

fn install_proto(
    heap: &mut Heap,
    ctx: u32,
    methods: &[(&str, NativeFn)],
    accessors: &[(&str, NativeFn, NativeFn)],
) -> Result<Gc<Object>, ApiError> {
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(proto), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(proto, Value::Object(op));
        }
        for (name, f) in methods {
            def_native(heap, proto, name, *f)?;
        }
        for (name, get, set) in accessors {
            def_accessor(heap, proto, name, *get, *set)?;
        }
        // The context stamp lets a direct native call on a *prototype*
        // resolve the same realm (harmless; instances carry their own).
        def(heap, proto, CTX_KEY, Value::Int(ctx as i32))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(proto)
}

/// Install `Range`, `Range.prototype`, the `Selection` prototype and the
/// `Range.START_TO_*` constants on `global`.
pub fn install_range(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    RANGE_HOSTS.with(|h| {
        h.borrow_mut().insert(ctx.0, RangeHost::new());
    });
    let proto = install_proto(
        heap,
        ctx.0,
        &[
            ("setStart", n_set_start),
            ("setEnd", n_set_end),
            ("setStartBefore", n_set_start_before),
            ("setStartAfter", n_set_start_after),
            ("setEndBefore", n_set_end_before),
            ("setEndAfter", n_set_end_after),
            ("collapse", n_collapse),
            ("selectNode", n_select_node),
            ("selectNodeContents", n_select_node_contents),
            ("compareBoundaryPoints", n_compare_boundary_points),
            ("deleteContents", n_delete_contents),
            ("extractContents", n_extract_contents),
            ("cloneContents", n_clone_contents),
            ("insertNode", n_insert_node),
            ("surroundContents", n_surround_contents),
            ("cloneRange", n_clone_range),
            ("toString", n_to_string),
            ("isPointInRange", n_is_point_in_range),
            ("intersectsNode", n_intersects_node),
            ("detach", n_detach),
        ],
        &[
            ("startContainer", n_start_container_get, n_readonly_set),
            ("endContainer", n_end_container_get, n_readonly_set),
            ("startOffset", n_start_offset_get, n_readonly_set),
            ("endOffset", n_end_offset_get, n_readonly_set),
            (
                "commonAncestorContainer",
                n_common_ancestor_get,
                n_readonly_set,
            ),
            ("collapsed", n_collapsed_get, n_readonly_set),
            ("detached", n_detached_get, n_readonly_set),
        ],
    )?;
    // `proto` is unreachable from any GC root until the constructor's
    // `.prototype` links it (and the host table's raw handle adds no
    // reachability — see the module docs), so hold it as a temporary root
    // across the second prototype build and the constructor wiring.
    let sel_proto = with_temp_root(
        heap,
        Value::Object(proto),
        |heap| -> Result<Gc<Object>, ApiError> {
            let sel_proto = install_proto(
                heap,
                ctx.0,
                &[
                    ("getRangeAt", n_sel_get_range_at),
                    ("addRange", n_sel_add_range),
                    ("removeRange", n_sel_remove_range),
                    ("removeAllRanges", n_sel_remove_all),
                    ("collapse", n_sel_collapse),
                    ("extend", n_sel_extend),
                    ("setBaseAndExtent", n_sel_set_base_and_extent),
                    ("collapseToStart", n_sel_collapse_to_start),
                    ("collapseToEnd", n_sel_collapse_to_end),
                    ("selectAllChildren", n_sel_select_all_children),
                    ("toString", n_sel_to_string),
                ],
                &[
                    ("rangeCount", n_sel_range_count_get, n_readonly_set),
                    ("anchorNode", n_sel_anchor_node_get, n_readonly_set),
                    ("focusNode", n_sel_focus_node_get, n_readonly_set),
                    ("anchorOffset", n_sel_anchor_offset_get, n_readonly_set),
                    ("focusOffset", n_sel_focus_offset_get, n_readonly_set),
                    ("isCollapsed", n_sel_is_collapsed_get, n_readonly_set),
                    ("type", n_sel_type_get, n_readonly_set),
                ],
            )?;
            // Same hazard for `sel_proto`: it is only rooted once the hidden global
            // slot below holds it.
            with_temp_root(
                heap,
                Value::Object(sel_proto),
                |heap| -> Result<(), AllocError> {
                    let ctor =
                        heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_range_ctor)))?;
                    heap.mark_native_constructor(n_range_ctor);
                    with_temp_root(heap, Value::Object(ctor), |heap| {
                        heap.define_property_str(
                            ctor,
                            "prototype",
                            Property::data(Value::Object(proto)),
                        )?;
                        heap.define_property_str(
                            ctor,
                            CTX_KEY,
                            Property::data(Value::Int(ctx.0 as i32)),
                        )?;
                        def(heap, proto, "constructor", Value::Object(ctor))?;
                        // The spec's four `Range` constants, on both the constructor and the
                        // prototype (browsers expose them on both).
                        for (name, code) in [
                            ("START_TO_START", 0i32),
                            ("START_TO_END", 1),
                            ("END_TO_END", 2),
                            ("END_TO_START", 3),
                        ] {
                            def(heap, ctor, name, Value::Int(code))?;
                            def(heap, proto, name, Value::Int(code))?;
                        }
                        def(heap, global, "Range", Value::Object(ctor))?;
                        // Root the selection prototype through the global (no ctor of its own).
                        def(heap, global, SELECTION_PROTO_KEY, Value::Object(sel_proto))?;
                        Ok::<(), AllocError>(())
                    })?;
                    Ok::<(), AllocError>(())
                },
            )?;
            Ok(sel_proto)
        },
    )?;
    RANGE_HOSTS.with(|h| {
        if let Some(host) = h.borrow_mut().get_mut(&ctx.0) {
            host.range_proto = Some(proto);
            host.selection_proto = Some(sel_proto);
        }
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::object_kind;
    use crate::vm::Vm;

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: `WebApis` holds the document only as a
        // `Weak`, so dropping this `Rc` strands every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<Document>>,
        ctx: ContextId,
        global: Gc<Object>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_range_context(self.ctx);
        }
    }

    /// The production page-context fixture: a real `install_page_web_apis`
    /// realm (so node wrappers, `document` and the element prototype all
    /// exist) plus this module's install. The `doc` `Rc` is kept alive —
    /// `WebApis` holds a `Weak` only.
    fn setup(html: &str) -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = Document::parse_html(html.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("page web apis install"),
        );
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        install_range(vm.heap_mut(), global, ctx).expect("install_range");
        Fx {
            vm,
            doc,
            ctx,
            global,
        }
    }

    fn eval_value(fx: &mut Fx, src: &str) -> Value {
        fx.vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"))
    }

    fn run(fx: &mut Fx, src: &str) {
        eval_value(fx, src);
    }

    fn eval_str(fx: &mut Fx, src: &str) -> String {
        match eval_value(fx, &format!("'' + ({src})")) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {src:?}, got {other:?}"),
        }
    }

    fn eval_bool(fx: &mut Fx, src: &str) -> bool {
        match eval_value(fx, src) {
            Value::Bool(b) => b,
            other => panic!("expected bool from {src:?}, got {other:?}"),
        }
    }

    fn eval_int(fx: &mut Fx, src: &str) -> i64 {
        match eval_value(fx, src) {
            Value::Int(i) => i as i64,
            Value::Float(f) => f as i64,
            other => panic!("expected number from {src:?}, got {other:?}"),
        }
    }

    /// A property from `this` or its prototype chain.
    fn prop(fx: &mut Fx, this: Value, name: &str) -> Option<Value> {
        let Value::Object(obj) = this else {
            return None;
        };
        let heap: &Heap = fx.vm.heap();
        crate::builtin_object_array::walk_proto_chain(heap, obj, |o| {
            heap.get_property(o, Wtf8::from_str(name)).map(|p| p.value)
        })
    }

    fn has_method(fx: &mut Fx, this: Value, name: &str) -> bool {
        matches!(prop(fx, this, name), Some(Value::Object(o)) if matches!(object_kind(o), ObjectKind::NativeFunction(_)))
    }

    /// Invoke a prototype method by name.
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let v = prop(fx, this, name).unwrap_or_else(|| panic!("{name} present"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(fx.vm.heap_mut(), this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Read an accessor by name through the prototype chain.
    fn get(fx: &mut Fx, this: Value, name: &str) -> Result<Value, NativeError> {
        let Value::Object(obj) = this else {
            panic!("receiver not an object");
        };
        let acc = {
            let heap: &Heap = fx.vm.heap();
            crate::builtin_object_array::walk_proto_chain(heap, obj, |o| {
                heap.get_accessor(o, Wtf8::from_str(name))
            })
        }
        .unwrap_or_else(|| panic!("{name} accessor present"));
        let Value::Object(g) = acc.get else {
            panic!("{name} getter not an object");
        };
        match object_kind(g) {
            ObjectKind::NativeFunction(f) => f(fx.vm.heap_mut(), this, &[]),
            k => panic!("{name} getter not a native: {k:?}"),
        }
    }

    fn err_type_msg(r: Result<Value, NativeError>) -> String {
        match r {
            Err(NativeError::TypeError(m)) => m,
            Err(e) => panic!("expected TypeError, got {e:?}"),
            Ok(v) => panic!("expected an error, got {v:?}"),
        }
    }

    const SIMPLE: &str = "<html><body><div id='a'>hello</div></body></html>";

    /// A fresh range as a JS-visible global named `r`.
    fn fresh_range(fx: &mut Fx) {
        let r = eval_value(fx, "new Range()");
        fx.vm.set_global("r", r);
    }

    /// Binds `el` (by id) and its first child text node to `el`/`t`.
    fn bind_a_and_text(fx: &mut Fx) {
        run(
            fx,
            "var el = document.getElementById('a');\
             var t = el.childNodes[0];",
        );
    }

    // -- surface -------------------------------------------------------------

    #[test]
    fn install_exposes_ctor_constants_and_methods() {
        let mut fx = setup(SIMPLE);
        let ctor = fx.vm.get_global("Range").expect("Range global");
        assert!(
            matches!(ctor, Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))),
            "Range is a native constructor"
        );
        fx.vm.set_global("R", ctor);
        assert_eq!(eval_int(&mut fx, "R.START_TO_START"), 0);
        assert_eq!(eval_int(&mut fx, "R.START_TO_END"), 1);
        assert_eq!(eval_int(&mut fx, "R.END_TO_END"), 2);
        assert_eq!(eval_int(&mut fx, "R.END_TO_START"), 3);

        fresh_range(&mut fx);
        let r = fx.vm.get_global("r").expect("r");
        for m in [
            "setStart",
            "setEnd",
            "setStartBefore",
            "setStartAfter",
            "setEndBefore",
            "setEndAfter",
            "collapse",
            "selectNode",
            "selectNodeContents",
            "compareBoundaryPoints",
            "deleteContents",
            "extractContents",
            "cloneContents",
            "insertNode",
            "surroundContents",
            "cloneRange",
            "toString",
            "isPointInRange",
            "intersectsNode",
            "detach",
        ] {
            assert!(has_method(&mut fx, r, m), "Range.prototype.{m} present");
        }
        for a in [
            "startContainer",
            "endContainer",
            "startOffset",
            "endOffset",
            "commonAncestorContainer",
            "collapsed",
            "detached",
        ] {
            get(&mut fx, r, a).unwrap_or_else(|e| panic!("getter {a}: {e:?}"));
        }
        // The constructor owns the interface prototype.
        assert_eq!(
            eval_str(
                &mut fx,
                "Object.getPrototypeOf(r) === R.prototype ? 'yes' : 'no'"
            ),
            "yes"
        );
    }

    #[test]
    fn new_range_is_a_collapsed_document_range() {
        let mut fx = setup(SIMPLE);
        fresh_range(&mut fx);
        assert_eq!(
            eval_str(&mut fx, "r.startContainer === document ? 'doc' : 'else'"),
            "doc"
        );
        assert_eq!(
            eval_str(&mut fx, "r.endContainer === document ? 'doc' : 'else'"),
            "doc"
        );
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 0);
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 0);
        assert!(eval_bool(&mut fx, "r.collapsed"));
        assert!(!eval_bool(&mut fx, "r.detached"));
        assert_eq!(
            eval_str(
                &mut fx,
                "r.commonAncestorContainer === document ? 'doc' : 'else'"
            ),
            "doc"
        );
        assert_eq!(eval_str(&mut fx, "r.toString()"), "");
    }

    #[test]
    fn document_create_range_hook_matches_new_range() {
        let mut fx = setup(SIMPLE);
        let doc_val = fx.vm.get_global("document").expect("document");
        let r = n_document_create_range(fx.vm.heap_mut(), doc_val, &[]).expect("createRange");
        // Direct native reads on the returned instance.
        assert!(matches!(
            get(&mut fx, r, "collapsed"),
            Ok(Value::Bool(true))
        ));
        assert!(matches!(get(&mut fx, r, "startOffset"), Ok(Value::Int(0))));
        fx.vm.set_global("r", r);
        assert_eq!(
            eval_str(&mut fx, "r.startContainer === document ? 'doc' : 'else'"),
            "doc"
        );
        assert!(has_method(&mut fx, r, "cloneContents"));
    }

    // -- boundaries and text -------------------------------------------------

    #[test]
    fn set_start_and_end_select_text_slice() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 1); r.setEnd(t, 4);");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "ell");
        assert!(!eval_bool(&mut fx, "r.collapsed"));
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 1);
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 4);
        assert_eq!(
            eval_str(&mut fx, "r.commonAncestorContainer === t ? 'text' : 'else'"),
            "text"
        );
    }

    #[test]
    fn select_node_contents_covers_the_whole_data_node() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.selectNodeContents(t);");
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 0);
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 5);
        assert_eq!(eval_str(&mut fx, "r.toString()"), "hello");
        // And an element: 0..child count.
        run(&mut fx, "r.selectNodeContents(el);");
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 1);
    }

    #[test]
    fn set_start_before_and_end_after_span_a_sibling() {
        let mut fx = setup("<div id='a'><b>one</b><i>two</i></div>");
        run(
            &mut fx,
            "var el = document.getElementById('a');\
             var b = el.childNodes[0]; var i = el.childNodes[1];\
             var r = new Range(); r.setStartBefore(b); r.setEndAfter(b);",
        );
        assert_eq!(eval_str(&mut fx, "r.toString()"), "one");
        assert_eq!(
            eval_str(&mut fx, "r.commonAncestorContainer === el ? 'el' : 'else'"),
            "el"
        );
        // Widening to just after the second sibling catches both.
        run(&mut fx, "r.setEndAfter(i);");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "onetwo");
    }

    #[test]
    fn collapse_to_start_and_end() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 1); r.setEnd(t, 4);");
        run(&mut fx, "r.collapse(true);");
        assert!(eval_bool(&mut fx, "r.collapsed"));
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 1);
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 1);
        run(&mut fx, "r.setEnd(t, 4);");
        run(&mut fx, "r.collapse();"); // default is false → end
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 4);
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 4);
    }

    // -- content algorithms --------------------------------------------------

    #[test]
    fn clone_contents_builds_a_fragment_and_leaves_the_tree() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4); var f = r.cloneContents();",
        );
        assert_eq!(eval_int(&mut fx, "f.childNodes.length"), 1);
        assert_eq!(eval_str(&mut fx, "f.textContent"), "ell");
        // The detached fragment's child is a text node (`nodeType` is not a
        // JSON field on text wrappers; `nodeName` is).
        assert_eq!(eval_str(&mut fx, "f.childNodes[0].nodeName"), "#text");
        assert_eq!(
            eval_str(
                &mut fx,
                "f.childNodes[0].parentNode === f ? 'frag' : 'else'"
            ),
            "frag"
        );
        // Source untouched, range unchanged.
        assert_eq!(eval_str(&mut fx, "el.textContent"), "hello");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "ell");
    }

    #[test]
    fn extract_contents_removes_the_slice_and_collapses() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4); var f = r.extractContents();",
        );
        assert_eq!(eval_str(&mut fx, "f.textContent"), "ell");
        assert_eq!(eval_str(&mut fx, "el.textContent"), "ho");
        assert!(eval_bool(&mut fx, "r.collapsed"));
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 1);
        assert_eq!(eval_str(&mut fx, "r.toString()"), "");
    }

    #[test]
    fn delete_contents_removes_the_slice() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4); r.deleteContents();",
        );
        assert_eq!(eval_str(&mut fx, "el.textContent"), "ho");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "");
        assert!(eval_bool(&mut fx, "r.collapsed"));
    }

    #[test]
    fn insert_node_at_element_boundary_prepends() {
        let mut fx = setup("<div id='a'><b>x</b></div>");
        fresh_range(&mut fx);
        run(
            &mut fx,
            "var el = document.getElementById('a'); var b = el.childNodes[0];\
             var s = document.createElement('span'); s.id = 'ins';\
             r.selectNodeContents(el); r.setStart(el, 0); r.setEnd(el, 0);\
             r.insertNode(s);",
        );
        assert_eq!(eval_int(&mut fx, "el.childNodes.length"), 2);
        assert_eq!(eval_str(&mut fx, "el.childNodes[0].id"), "ins");
    }

    #[test]
    fn surround_contents_wraps_the_slice() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4);\
             var em = document.createElement('em');\
             r.surroundContents(em);",
        );
        // The `em` wrapper's own snapshots predate the splice (the range
        // core touches the tree; the DOM layer re-syncs on the next
        // mutation), so the shape is asserted through `el`'s re-synced view
        // and through the range's read-back.
        assert_eq!(eval_str(&mut fx, "el.textContent"), "hello");
        // The range now selects the new parent's contents.
        assert_eq!(eval_str(&mut fx, "r.toString()"), "ell");
        assert_eq!(eval_int(&mut fx, "r.startOffset"), 0);
        // DOM-core divergence (documented on `DomRange::surround_contents`):
        // the final re-span selects the *moved* children, whose UTF-16 length
        // is 3, but the snapshot taken before the `extract` reuses the
        // pre-extract child list — pin the real value, not Chrome's.
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 1);
    }

    // -- comparison ----------------------------------------------------------

    #[test]
    fn compare_boundary_points_all_four_modes() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        run(
            &mut fx,
            "var r1 = new Range(); r1.setStart(t, 1); r1.setEnd(t, 4);\
             var r2 = new Range(); r2.setStart(t, 2); r2.setEnd(t, 3);",
        );
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(0, r2)"), -1); // 1 vs 2
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(1, r2)"), -1); // 1 vs 3
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(2, r2)"), 1); // 4 vs 3
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(3, r2)"), 1); // 4 vs 2
        // Same points compare equal.
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(0, r1)"), 0);
        assert_eq!(eval_int(&mut fx, "r1.compareBoundaryPoints(2, r1)"), 0);
    }

    #[test]
    fn compare_boundary_points_rejects_a_bad_how_code() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        run(&mut fx, "var r1 = new Range(); var r2 = new Range();");
        let r1 = fx.vm.get_global("r1").expect("r1");
        let r2 = fx.vm.get_global("r2").expect("r2");
        let msg = err_type_msg(call(
            &mut fx,
            r1,
            "compareBoundaryPoints",
            &[Value::Int(4), r2],
        ));
        assert!(msg.contains("invalid how"), "{msg}");
    }

    // -- errors --------------------------------------------------------------

    #[test]
    fn errors_carry_dom_names() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        let r = fx.vm.get_global("r").expect("r");
        let t = eval_value(&mut fx, "t");

        // Offset past the data length.
        let msg = err_type_msg(call(&mut fx, r, "setStart", &[t, Value::Int(99)]));
        assert!(msg.starts_with("IndexSizeError"), "{msg}");
        let msg = err_type_msg(call(&mut fx, r, "setEnd", &[t, Value::Int(99)]));
        assert!(msg.starts_with("IndexSizeError"), "{msg}");

        // Wrong argument type.
        let msg = err_type_msg(call(&mut fx, r, "setStart", &[Value::Null, Value::Int(0)]));
        assert!(msg.contains("not of type 'Node'"), "{msg}");

        // A receiver that is not a range: the method resolves through
        // `Range.prototype`, and the native rejects the receiver.
        let msg = eval_str(
            &mut fx,
            "(() => { try { Range.prototype.cloneRange.call({}); return 'no-throw'; }\
                     catch (e) { return '' + e; } })()",
        );
        assert!(msg.contains("invalid receiver"), "{msg}");
        // A non-node node argument.
        let msg = err_type_msg(call(&mut fx, r, "selectNode", &[Value::Int(3)]));
        assert!(msg.contains("not of type 'Node'"), "{msg}");
    }

    #[test]
    fn invalid_receivers_fail_closed_for_getters() {
        let mut fx = setup(SIMPLE);
        // `call`'s "not present" path: a receiver without the method never
        // even resolves it (the accessor walks the prototype chain only).

        // A forged object that copies Range.prototype's shape but carries no
        // context stamp: the accessor natives reject it on receiver, not by
        // property lookup (evaluated so the raw error text is asserted).
        let msg = eval_str(
            &mut fx,
            "(() => { var bad = Object.create(Range.prototype);\
             try { return bad.startOffset; } catch (e) { return '' + e; } })()",
        );
        assert!(msg.contains("invalid receiver"), "{msg}");
        let _ = get;
    }

    // -- cloneRange ----------------------------------------------------------

    #[test]
    fn clone_range_is_independent() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4); var c = r.cloneRange();",
        );
        assert_eq!(eval_str(&mut fx, "c.toString()"), "ell");
        run(&mut fx, "r.setEnd(t, 2);");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "e");
        assert_eq!(eval_str(&mut fx, "c.toString()"), "ell");
        assert_eq!(eval_int(&mut fx, "c.startOffset"), 1);
        assert_eq!(eval_int(&mut fx, "c.endOffset"), 4);
        assert_eq!(
            eval_str(&mut fx, "c === r ? 'same' : 'distinct'"),
            "distinct"
        );
        // Mutating the clone leaves the original alone too.
        run(&mut fx, "c.setEnd(t, 3);");
        assert_eq!(eval_str(&mut fx, "r.toString()"), "e");
    }

    // -- point predicates ----------------------------------------------------

    #[test]
    fn is_point_in_range_and_intersects_node() {
        let mut fx = setup("<div id='a'>hello<b>bold</b>tail</div>");
        run(
            &mut fx,
            "var el = document.getElementById('a');\
             var t = el.childNodes[0]; var b = el.childNodes[1];\
             var r = new Range(); r.setStart(t, 1); r.setEnd(t, 4);",
        );
        assert!(eval_bool(&mut fx, "r.isPointInRange(t, 2)"));
        assert!(eval_bool(&mut fx, "r.isPointInRange(t, 1)"));
        assert!(eval_bool(&mut fx, "r.isPointInRange(t, 4)"));
        assert!(!eval_bool(&mut fx, "r.isPointInRange(t, 0)"));
        assert!(!eval_bool(&mut fx, "r.isPointInRange(t, 5)"));
        // Out of range offsets are `false`, not throws (spec).
        assert!(!eval_bool(&mut fx, "r.isPointInRange(t, 99)"));
        assert!(!eval_bool(&mut fx, "r.intersectsNode(b)"));
        assert!(eval_bool(&mut fx, "r.intersectsNode(el)"));
        // A range covering the element's children intersects the element.
        run(&mut fx, "r.selectNodeContents(el);");
        assert!(eval_bool(&mut fx, "r.intersectsNode(el)"));
        assert!(eval_bool(&mut fx, "r.intersectsNode(b)"));
        assert!(eval_bool(&mut fx, "r.intersectsNode(t)"));
    }

    // -- selection -----------------------------------------------------------

    /// `window.getSelection()`: not wired into `install_web_apis` yet, so the
    /// test calls the exported native directly with the global as receiver.
    fn selection(fx: &mut Fx) -> Value {
        let s =
            n_get_selection(fx.vm.heap_mut(), Value::Object(fx.global), &[]).expect("getSelection");
        fx.vm.set_global("s", s);
        s
    }

    #[test]
    fn selection_starts_empty() {
        let mut fx = setup(SIMPLE);
        let s = selection(&mut fx);
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 0);
        assert!(eval_bool(&mut fx, "s.isCollapsed"));
        assert_eq!(
            eval_str(&mut fx, "s.anchorNode === null ? 'null' : 'node'"),
            "null"
        );
        assert_eq!(
            eval_str(&mut fx, "s.focusNode === null ? 'null' : 'node'"),
            "null"
        );
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 0);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 0);
        let msg = err_type_msg(call(&mut fx, s, "getRangeAt", &[Value::Int(0)]));
        assert!(msg.starts_with("IndexSizeError"), "{msg}");
        // A non-zero index is out of range too.
        let msg = err_type_msg(call(&mut fx, s, "getRangeAt", &[Value::Int(1)]));
        assert!(msg.starts_with("IndexSizeError"), "{msg}");
    }

    #[test]
    fn selection_add_range_tracks_a_single_range() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        let s = selection(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 1); r.setEnd(t, 4); s.addRange(r);");
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 1);
        assert_eq!(eval_str(&mut fx, "s.getRangeAt(0).toString()"), "ell");
        assert!(!eval_bool(&mut fx, "s.isCollapsed"));
        assert_eq!(
            eval_str(&mut fx, "s.anchorNode === t ? 'text' : 'else'"),
            "text"
        );
        assert_eq!(
            eval_str(&mut fx, "s.focusNode === t ? 'text' : 'else'"),
            "text"
        );
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 1);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 4);
        // removeRange clears the single slot.
        run(&mut fx, "s.removeRange(r);");
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 0);
        assert_eq!(
            eval_str(&mut fx, "s.anchorNode === null ? 'null' : 'node'"),
            "null"
        );
        // addRange again then removeAllRanges.
        run(&mut fx, "s.addRange(r); s.removeAllRanges();");
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 0);
        assert!(eval_bool(&mut fx, "s.isCollapsed"));
        let _ = s;
    }

    #[test]
    fn selection_collapse_moves_the_selected_range() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        let s = selection(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 1); r.setEnd(t, 4); s.addRange(r);");
        run(&mut fx, "s.collapse(t, 2);");
        assert!(eval_bool(&mut fx, "s.isCollapsed"));
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 2);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 2);
        assert_eq!(eval_str(&mut fx, "s.getRangeAt(0).toString()"), "");
        // With no selection, collapse is a no-op (documented divergence).
        run(&mut fx, "s.removeAllRanges(); s.collapse(t, 3);");
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 0);
        let _ = s;
    }

    #[test]
    fn selection_views_share_the_store() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        let first = selection(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 0); r.setEnd(t, 2);");
        // A second `getSelection()` object reads the same host slot.
        let _second = n_get_selection(fx.vm.heap_mut(), Value::Object(fx.global), &[])
            .expect("second getSelection");
        run(&mut fx, "s.addRange(r);");
        assert_eq!(eval_int(&mut fx, "s.rangeCount"), 1);
        assert_eq!(eval_str(&mut fx, "s.getRangeAt(0).toString()"), "he");
        let _ = first;
    }

    // -- nodes and GC --------------------------------------------------------

    #[test]
    fn node_results_keep_wrapper_identity() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.selectNodeContents(t);");
        assert_eq!(
            eval_str(&mut fx, "r.startContainer === t ? 'same' : 'different'"),
            "same"
        );
        assert_eq!(
            eval_str(&mut fx, "r.endContainer === t ? 'same' : 'different'"),
            "same"
        );
        // The document node surfaces as the document wrapper.
        run(&mut fx, "r.selectNodeContents(document);");
        assert_eq!(
            eval_str(&mut fx, "r.startContainer === document ? 'doc' : 'else'"),
            "doc"
        );
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 1);
        assert!(eval_bool(&mut fx, "r.intersectsNode(document)"));
    }

    #[test]
    fn ranges_survive_gc_and_contexts_are_isolated() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(&mut fx, "r.setStart(t, 1); r.setEnd(t, 4);");
        // Churn the heap: the range's state is Rust-side, so a collection
        // cannot lose it, and the wrapper stays reachable via `globalThis.r`.
        run(
            &mut fx,
            "for (var i = 0; i < 2000; i++) { var junk = {a: i}; }",
        );
        assert_eq!(eval_str(&mut fx, "r.toString()"), "ell");
        assert_eq!(eval_int(&mut fx, "r.endOffset"), 4);

        // A second context's ranges are invisible to the first.
        let (doc2, _) = Document::parse_html(SIMPLE.as_bytes());
        let doc2 = Rc::new(RefCell::new(doc2));
        let base = bowser_url::parse("http://other.example/", None).unwrap();
        // `WebApis` holds a `Weak` only: the test must keep the `Rc` alive.
        let ctx2 = ContextId(
            fx.vm
                .install_page_web_apis(doc2.clone(), base, "Test/1.0")
                .expect("second realm"),
        );
        install_range(fx.vm.heap_mut(), fx.global, ctx2).expect("install_range ctx2");
        run(&mut fx, "var r2 = new Range();");
        let r2 = fx.vm.get_global("r2").expect("r2");
        let r1 = fx.vm.get_global("r").expect("r");
        let msg = err_type_msg(call(
            &mut fx,
            r2,
            "compareBoundaryPoints",
            &[Value::Int(0), r1],
        ));
        assert!(msg.starts_with("WrongDocumentError"), "{msg}");
        remove_range_context(ctx2);
    }

    #[test]
    fn detached_is_a_false_noop() {
        let mut fx = setup(SIMPLE);
        fresh_range(&mut fx);
        assert!(!eval_bool(&mut fx, "r.detached"));
        run(&mut fx, "r.detach();");
        assert!(!eval_bool(&mut fx, "r.detached"));
        // Still usable after detach.
        run(&mut fx, "r.selectNodeContents(document);");
        assert!(!eval_bool(&mut fx, "r.collapsed"));
    }

    #[test]
    fn selection_extend_preserves_the_anchor_and_allows_backwards_focus() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        fresh_range(&mut fx);
        run(
            &mut fx,
            "r.setStart(t, 1); r.setEnd(t, 4);\
             var s = getSelection(); s.addRange(r); s.extend(t, 0);",
        );
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 1);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 0);
        assert!(eval_bool(
            &mut fx,
            "s.anchorNode === t && s.focusNode === t"
        ));
        assert_eq!(eval_str(&mut fx, "s.type"), "Range");
        assert!(eval_bool(&mut fx, "!s.isCollapsed"));
        // The stored range stays normalised even when the selection
        // itself points backwards.
        assert_eq!(eval_str(&mut fx, "s.toString()"), "h");
        assert_eq!(eval_int(&mut fx, "s.getRangeAt(0).startOffset"), 0);
        assert_eq!(eval_int(&mut fx, "s.getRangeAt(0).endOffset"), 1);
    }

    #[test]
    fn selection_set_base_and_extent_and_collapse_to_end() {
        let mut fx = setup(SIMPLE);
        bind_a_and_text(&mut fx);
        run(
            &mut fx,
            "var s = getSelection(); s.setBaseAndExtent(t, 4, t, 1);",
        );
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 4);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 1);
        assert_eq!(eval_str(&mut fx, "s.toString()"), "ell");
        run(&mut fx, "s.collapseToEnd();");
        assert_eq!(eval_int(&mut fx, "s.anchorOffset"), 4);
        assert_eq!(eval_int(&mut fx, "s.focusOffset"), 4);
        assert_eq!(eval_str(&mut fx, "s.type"), "Caret");
        assert!(eval_bool(&mut fx, "s.isCollapsed"));
    }

    #[test]
    fn selection_select_all_children_covers_whole_element() {
        let mut fx = setup("<div id='a'><b>bold</b>tail</div>");
        run(&mut fx, "var el = document.getElementById('a');");
        run(&mut fx, "getSelection().selectAllChildren(el);");
        assert_eq!(eval_str(&mut fx, "getSelection().toString()"), "boldtail");
        assert_eq!(eval_int(&mut fx, "getSelection().rangeCount"), 1);
        assert!(eval_bool(
            &mut fx,
            "getSelection().anchorNode === el && getSelection().anchorOffset === 0"
        ));
        assert_eq!(eval_int(&mut fx, "getSelection().focusOffset"), 2);
    }

    #[test]
    fn selection_to_string_is_empty_with_no_ranges() {
        let mut fx = setup(SIMPLE);
        assert_eq!(eval_str(&mut fx, "getSelection().toString()"), "");
        run(&mut fx, "getSelection().removeAllRanges();");
        assert_eq!(eval_str(&mut fx, "getSelection().toString()"), "");
    }
}
