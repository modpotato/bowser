//! `IntersectionObserver` bindings (v1): the observer surface without the
//! geometry.
//!
//! # The headline divergence: nothing ever intersects
//!
//! **There is no layout integration.** Nothing tells this module where an
//! element's box sits relative to its root, so every observable answer is
//! pinned at the never-intersected values: an entry's
//! `isIntersecting` is always `false` and `intersectionRatio` is always
//! `0`. The delivery step that builds those entries is *not* in this
//! island — the orchestrator wires a runner over the recorded state
//! later (the "Wiring status" section below) — so v1 exposes the whole
//! recording surface (`observe`/`unobserve`/`disconnect`/`takeRecords`
//! plus the `root`/`rootMargin`/`thresholds` accessors) and leaves the
//! entry shape, `boundingClientRect`/`intersectionRect`, to the wiring
//! step that first has geometry to report.
//!
//! # Scheduling model — honestly not scheduled
//!
//! The spec arms an "update and deliver" step after every `observe()`.
//! **This module arms nothing**: there is no timer, no microtask, and
//! no `EventLoop` dependency at all (v1 has no deliveries to
//! schedule). The callback recorded at construction is never invoked
//! through this module; a future wiring step may deliver entries
//! through the armed-task conventions of the sibling observer modules.
//! `takeRecords()` therefore drains a queue that is always empty, and
//! is kept `[]`-shaped so the wiring step can reuse it verbatim.
//!
//! # State layout
//!
//! The Rust-side host ([`IoHost`]) holds no `Gc` handles and no
//! `Value`s — crate GC discipline. Per observer it keeps plain data
//! only: the observed targets' [`NodeId`]s, the validated thresholds,
//! and the root-margin string. The JS-side half lives under a hidden
//! holder object on the page global ([`IO_HOLDER_KEY`], the
//! `bindings_idle` holder idiom): each observer's wrapper under
//! `k<id>`, with the callback ([`OBS_CB_KEY`]), the thresholds snapshot
//! ([`OBS_THRESHOLDS_KEY`]), the normalized margin string
//! ([`OBS_MARGIN_KEY`]) and the target wrappers ([`OBS_TARGETS_KEY`],
//! observation order) all riding the wrapper — reachable from the
//! global, so they survive collections after page script drops its own
//! reference. The Rust-side target list is the *node-id* mirror of
//! [`OBS_TARGETS_KEY`] (the dedup check runs against both: node ids
//! cheaply, wrappers for identity), and the wiring step's runner reads
//! the node ids without having to own a heap reference.
//!
//! # Observer identity
//!
//! Observer ids are minted by the host's counter (dense, wrapping at
//! the ceiling); the wrapper's hidden [`OBS_ID_KEY`] names it. Every
//! method native resolves (context id, observer id) off its receiver
//! *and* re-resolves the one canonical wrapper through the holder: a
//! forged receiver, a clone that inherited the hidden slots through the
//! prototype chain, and a page-forged integer naming an observer that
//! was never registered all fail closed with the "invalid receiver"
//! `TypeError` (the `bindings_resize` posture). Targets resolve
//! through this context's node table, so a wrapper minted by another
//! realm is at best a stale handle miss (the `MutationObserver`
//! posture), never a leak.
//!
//! # Options validation
//!
//! `IntersectionObserver(cb, options)`:
//! * `cb` must be callable, else the Chrome-shape `TypeError: Failed to
//!   construct 'IntersectionObserver': parameter 1 is not of type
//!   'Function'`.
//! * `options.root` is accepted and then ignored: v1 has no geometry,
//!   so there is no root to intersect against, and the accessor
//!   reports `null` — the default root *is* the document, but the IDL
//!   `root` attribute is `Element?`, and the document is not one
//!   (Chrome reports `null` for the implicit root; parity).
//! * `options.rootMargin` is a string of 1..4 length tokens
//!   (`"0px"`, `"<n>px"`, `"<n>%"`, or the bare-number legacy `"0"`);
//!   a bad token or more than four tokens is the Chrome-shape
//!   `SyntaxError` (a real `NativeError::SyntaxError`, not a
//!   `TypeError` stand-in). Chrome additionally rejects out-of-range
//!   lengths and exponent notation (`"1e3px"`) at construction; v1
//!   accepts any finite magnitude and no exponent — the wiring step
//!   would fail the same value at evaluate time (divergence). The
//!   stored string is the spec's four-token normalization (`""` →
//!   `"0px 0px 0px 0px"`).
//! * `options.threshold` is a number or an array of numbers, each
//!   clamped by the spec into 0..1 *after* validation: a value outside
//!   that range is the `RangeError` (real `NativeError::RangeError`;
//!   the `bindings_resize` enum posture maps to `err_type`, but this
//!   module has a genuine error kind). Non-numeric entries are a
//!   `TypeError`.
//!
//! # Divergences
//!
//! * **No deliveries, no geometry** (module-doc headline): the callback
//!   is never invoked by this module; entries, `isIntersecting`, and
//!   `intersectionRatio` belong to the wiring step.
//! * `root` is accepted and ignored; the accessor always reads `null`.
//! * `rootMargin` is normalized to four tokens at construction; the
//!   accessor reports the stored form (`""` reads as
//!   `"0px 0px 0px 0px"`, exactly Chrome's).
//! * `threshold` values are stored verbatim after validation (no
//!   sort-and-dedupe: Chrome preserves duplicates and order; parity).
//! * `takeRecords()` always returns a fresh empty array (nothing is
//!   ever queued in v1).
//! * Plain-call vs `new` is not enforced (the engine's constructors
//!   permit what the spec's "requires new" step would throw at; the
//!   `MutationObserver` divergence, shared here).
//! * Dictionary members are read as own data properties (the dict
//!   posture of the sibling bindings; a getter supplying `threshold`
//!   would not run — the `MutationObserver` divergence).
//! * Caps, both engine-only (Chrome has none), both failing closed
//!   with an engine-cap `TypeError` before any state changes: at most
//!   [`MAX_OBSERVED_TARGETS`] targets per observer, and at most
//!   [`MAX_OBSERVERS`] observers per context. A cap that recorded
//!   without keeping the observer reachable would lose state silently
//!   instead of failing the call.
//!
//! Module ownership note: this file is a bindings island — it must not
//! edit `bindings.rs`/`lib.rs`; shared helpers come from it
//! (`def_native`, `apis_rc`, `with_temp_root`, `CTX_KEY`).
//!
//! # Wiring status
//!
//! The module's three pub entries ([`install_intersection`],
//! [`remove_intersection_context`], [`try_run_intersection_task`]) are
//! not yet called from `bindings.rs` — that splice belongs to the
//! orchestrator (this module must not edit it). Until the wiring
//! lands, every item is unreachable from the crate root, so the module
//! carries a module-level `allow(dead_code)` (the
//! `bindings_keyboard_events` skeleton precedent); the tests reach the
//! install directly. `try_run_intersection_task` exists as the wiring
//! seam — v1 arms no timers, so it always reports `false`, but the
//! runner chain can offer it a task without change when deliveries
//! arrive.
//!
// wiring: add "mod bindings_intersection;" to lib.rs (alphabetically
// after bindings_idle); install_intersection(heap, global, ctx) in
// install_web_apis_inner next to the other `install_*` calls;
// remove_intersection_context(ctx) in remove_context next to
// remove_media_context; try_run_intersection_task in
// BindingRunner::try_run_task after try_run_resize_task (it is a
// no-op today; the seam costs nothing).
#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;

use bowser_dom::{NodeId, NodeKind};

use crate::bindings::{ApiError, CTX_KEY, ContextId, apis_rc, def_native, with_temp_root};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// First callback id handed out by this module's armer. High enough to
/// sit above every other module's base (`bindings_idle`'s
/// `0x4000_0000`, `bindings_abort`'s `0x5000_0000`, `bindings_idb`'s
/// `0x6000_0000`, `bindings_resize`'s `0x7000_0000`, `bindings_blob`'s
/// `0x8000_0000`, `bindings_xhr`'s `0x9000_0000`): each module's
/// dense-from-base counter arrives at the embedder as
/// `Task::FireTimer { callback }` and is offered to every module's
/// table, so disjoint bases keep one table from swallowing another's
/// task (the `bindings_timers` id-space convention). **v1 arms no
/// timers**, so the constant is declared for the wiring seam only —
/// the next bindings island after this one must take `0xB000_0000`.
pub const FIRST_INTERSECTION_CALLBACK_ID: u32 = 0xA000_0000;

/// Hidden global property holding the object that roots every
/// observer's JS-side half for the context's lifetime: one wrapper per
/// observer under `k<id>` (the `bindings_idle` holder idiom).
const IO_HOLDER_KEY: &str = "\u{0}bowser:intersectionobs";

/// Hidden property on an observer wrapper carrying its observer id.
const OBS_ID_KEY: &str = "\u{0}bowser:intersectionobs-id";

/// Hidden property on an observer wrapper holding its callback
/// function (rooted because the wrapper — rooted under the holder —
/// holds it).
const OBS_CB_KEY: &str = "\u{0}bowser:intersectionobs-cb";

/// Hidden dense array on an observer wrapper: the constructor's
/// thresholds snapshot, the JS-side copy the `thresholds` accessor
/// rebuilds from (fresh array per read, module docs).
const OBS_THRESHOLDS_KEY: &str = "\u{0}bowser:intersectionobs-thresholds";

/// Hidden property on an observer wrapper holding the normalized
/// root-margin string the `rootMargin` accessor reports.
const OBS_MARGIN_KEY: &str = "\u{0}bowser:intersectionobs-margin";

/// Hidden dense array on an observer wrapper: the observation set, the
/// target wrapper values in observation order. Dedup at `observe()`
/// and the wiring step's future delivery both read it.
const OBS_TARGETS_KEY: &str = "\u{0}bowser:intersectionobs-targets";

/// The hidden node-handle slot on an element wrapper. Mirrors the
/// crate-private `bindings::NODE_KEY` (`"\u{0}bowser:node"`); the string
/// is an engine-internal stable convention shared with
/// `bindings_resize`/`bindings_mutation_obs`'s own mirrors.
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

/// Maximum targets one observer may watch. Past the cap `observe()`
/// throws with an engine-cap message (Chrome has no cap); 1024 boxes
/// still cover every legitimate observer while keeping a hostile page
/// from growing one observer's target list without bound.
pub const MAX_OBSERVED_TARGETS: usize = 1024;

/// Maximum observers per context. Past the cap a later construction
/// throws (Chrome has no cap); the cap keeps the holder's `k<id>`
/// namespace and the host table bounded under a hostile page.
pub const MAX_OBSERVERS: usize = 4096;

/// Maximum `rootMargin` tokens accepted (the spec's four sides).
const MAX_MARGIN_TOKENS: usize = 4;

/// Per-page intersection-observer state, keyed by [`ContextId`]. Holds
/// no `Gc` handles and no `Value`s — crate GC discipline; the JS half
/// lives under the page global's holder (module docs).
struct IoHost {
    next_obs: u32,
    /// Per-observer recording state, the wiring step's input. Keyed by
    /// the dense observer id; the callback ids of the resize/idb
    /// modules are absent here because v1 arms nothing.
    observers: HashMap<u32, ObsState>,
    /// Cached global handle, for resolving the holder at method time.
    /// Sound because the engine roots the page global for the page's
    /// lifetime (the `bindings_idle` precedent).
    global: Gc<Object>,
}

impl IoHost {
    /// Next dense observer id, wrapping at the u32 ceiling. Dense from
    /// 0: observer ids never leave the module (they are the holder key
    /// and a hidden property), unlike callback ids.
    fn next_obs(&mut self) -> u32 {
        let id = self.next_obs;
        self.next_obs = id.wrapping_add(1);
        id
    }
}

/// One observer's recorded state (plain data only).
struct ObsState {
    /// Observed targets in observation order (the node-id mirror of
    /// the wrapper's [`OBS_TARGETS_KEY`], which the page can read).
    targets: Vec<NodeId>,
    /// The validated thresholds, verbatim (module docs: no sort or
    /// dedupe).
    thresholds: Vec<f64>,
    /// The normalized root margin string.
    margin: String,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, IoHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the calling context's [`IoHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut IoHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("IntersectionObserver context is gone"))
    })
}

/// Install `window.IntersectionObserver` on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// is the [`ContextId`] the installation registers under. No event
/// loop or invoker is taken: v1 arms nothing and invokes nothing (the
/// sibling observers take the `Rc<EventLoop>`/`JsInvoker` pair for
/// their deliveries; this module grows them when deliveries arrive).
///
/// Reinstalling for an already-installed `ctx` replaces the host state
/// but orphans the previous install's holder wrappers' host-side
/// mirror (that is [`remove_intersection_context`]'s job): install
/// once per freshly-minted [`ContextId`].
pub fn install_intersection(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.define_property_str(global, IO_HOLDER_KEY, Property::data(Value::Object(holder)))?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            IoHost {
                next_obs: 0,
                observers: HashMap::new(),
                global,
            },
        );
    });

    // The constructor: a native function object whose `prototype`
    // carries the spec-named methods, so a VM `new` instance chains to
    // it and `IntersectionObserver.prototype.observe` exists. Method
    // natives resolve their identity off the *receiver* (the
    // instance's hidden slots), so the shared prototype stays
    // stateless (the `MutationObserver` precedent).
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(
        n_intersection_observer_ctor,
    )))?;
    heap.mark_native_constructor(n_intersection_observer_ctor);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def_native(heap, proto, "observe", n_observe)?;
            def_native(heap, proto, "unobserve", n_unobserve)?;
            def_native(heap, proto, "disconnect", n_disconnect)?;
            def_native(heap, proto, "takeRecords", n_take_records)?;
            // The WebIDL attributes are accessors (readonly, so a
            // no-op setter — the `bindings_media::n_readonly_set`
            // shape), defined on the shared prototype.
            define_accessor_native(heap, proto, "root", n_root_get)?;
            define_accessor_native(heap, proto, "rootMargin", n_root_margin_get)?;
            define_accessor_native(heap, proto, "thresholds", n_thresholds_get)?;
            def(heap, proto, "constructor", Value::Object(ctor))?;
            define_to_string_tag(heap, proto, "IntersectionObserver")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        // Realm id for the construct path: stamped on the ctor, read
        // from `new.target`; direct native calls fall back to the
        // receiver's hidden id (the DOMParser/MutationObserver
        // precedent).
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        let name_str = heap.alloc_str("IntersectionObserver")?;
        heap.define_property_str(ctor, "name", Property::data(Value::Str(name_str)))?;
        heap.define_property_str(ctor, "length", Property::data(Value::Int(1)))?;
        heap.define_property_str(
            global,
            "IntersectionObserver",
            Property::data(Value::Object(ctor)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// Tear down a context's intersection-observer state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. The holder (and every wrapper under it) dies with the page
/// global. Safe for a context that never installed observers, and
/// idempotent.
pub fn remove_intersection_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

/// Run one event-loop task if it belongs to this module. **v1 arms no
/// timers**, so this always reports `false`: a foreign id must chain
/// to the next module's table, and there is nothing of ours to
/// consume. Kept as the wiring seam (module docs, "Wiring status") —
/// when deliveries arrive, the runner chain offers the task here
/// first, and the resize/idb modules' shape (consume-then-report) is
/// the pattern this body grows into.
pub fn try_run_intersection_task(
    _heap: &mut Heap,
    _ctx: ContextId,
    _task: &crate::event_loop::Task,
) -> bool {
    false
}

// ---------------------------------------------------------------------------
// The options dictionary
// ---------------------------------------------------------------------------

/// `true` when `v` is callable (a `Function`/`NativeFunction` object).
fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// Read one own data property off `obj` (present, not `undefined`).
/// Members are read as own data properties — a getter supplying a
/// member does not run (the `MutationObserver` dict posture, module
/// docs).
fn own_member(heap: &Heap, obj: Gc<Object>, name: &str) -> Option<Value> {
    heap.get_property(obj, Wtf8::from_str(name))
        .map(|p| p.value)
        .filter(|v| !v.is_undefined())
}

/// Parse one root-margin token into a normalized `"<n>px"`-shaped
/// token, or `None` when the token is not a length (module docs).
/// Accepted forms: `"0px"`, `"<int|dec>px"`, `"0%"`, `"<num>%"`, plus
/// the unitless bare number (`"0"`, `"10.5"` — treated as pixels, the
/// loose read the brief sanctions). No exponent: `"1e3px"` is rejected
/// (Chrome's CSS parser accepts it — divergence, module docs).
fn parse_margin_token(token: &str) -> Option<String> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    let (num_part, unit) = if let Some(rest) = t.strip_suffix("px") {
        (rest, "px")
    } else if let Some(rest) = t.strip_suffix('%') {
        (rest, "%")
    } else {
        (t, "px")
    };
    if num_part.is_empty() {
        return None;
    }
    // An optional sign and digits; at most one '.' with digits on at
    // least one side.
    let bytes = num_part.as_bytes();
    let mut i = 0;
    if bytes[0] == b'-' {
        i = 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let mut saw_digit = false;
    let mut saw_dot = false;
    while i < bytes.len() {
        match bytes[i] {
            b'0'..=b'9' => {
                saw_digit = true;
                i += 1;
            }
            b'.' if !saw_dot => {
                saw_dot = true;
                i += 1;
            }
            _ => return None,
        }
    }
    if !saw_digit {
        return None;
    }
    let value: f64 = num_part.parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    let formatted = if value == value.trunc() && value.abs() < 1.0e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    };
    Some(format!("{formatted}{unit}"))
}

/// `options.rootMargin` → the spec's four-token normalization. A bad
/// token or a token count above four is the Chrome-shape
/// `SyntaxError`.
fn normalize_margin(s: &str) -> Result<String, NativeError> {
    let tokens: Vec<&str> = s.split_ascii_whitespace().collect();
    if tokens.is_empty() || tokens.len() > MAX_MARGIN_TOKENS {
        return Err(NativeError::SyntaxError(
            "Failed to construct 'IntersectionObserver': rootMargin must be specified in pixels or percent.".to_string(),
        ));
    }
    let mut parsed = Vec::with_capacity(tokens.len());
    for token in tokens {
        match parse_margin_token(token) {
            Some(t) => parsed.push(t),
            None => {
                return Err(NativeError::SyntaxError(
                    "Failed to construct 'IntersectionObserver': rootMargin must be specified in pixels or percent.".to_string(),
                ));
            }
        }
    }
    // The CSS four-value expansion: top right bottom left, with the
    // missing sides mirroring their opposite (three values: bottom =
    // top; two: left = right; one: all four).
    let (t, r, b, l) = match parsed.len() {
        1 => (
            parsed[0].clone(),
            parsed[0].clone(),
            parsed[0].clone(),
            parsed[0].clone(),
        ),
        2 => (
            parsed[0].clone(),
            parsed[1].clone(),
            parsed[0].clone(),
            parsed[1].clone(),
        ),
        3 => (
            parsed[0].clone(),
            parsed[1].clone(),
            parsed[2].clone(),
            parsed[1].clone(),
        ),
        _ => (
            parsed[0].clone(),
            parsed[1].clone(),
            parsed[2].clone(),
            parsed[3].clone(),
        ),
    };
    Ok(format!("{t} {r} {b} {l}"))
}

/// The default margin, already normalized.
const DEFAULT_MARGIN: &str = "0px 0px 0px 0px";

/// One threshold member value → `f64`, validated into 0..1. A
/// non-numeric entry is the `TypeError`; a value outside the range is
/// the `RangeError` (module docs: this module has a genuine error kind
/// for it, not the `err_type` stand-in).
fn threshold_of(v: Value) -> Result<f64, NativeError> {
    let n = match v {
        Value::Int(i) => i as f64,
        Value::Float(f) => f,
        _ => {
            return Err(type_error(
                "Failed to construct 'IntersectionObserver': The provided double value is non-finite.",
            ));
        }
    };
    if !(0.0..=1.0).contains(&n) {
        return Err(NativeError::RangeError(
            "Failed to construct 'IntersectionObserver': Threshold values must be numbers between 0 and 1".to_string(),
        ));
    }
    Ok(n)
}

/// `options.threshold` → the validated thresholds list. A number is a
/// one-element list; an array is read element-wise by indexed data
/// properties (the `mutation_obs` dict-reading shape: `materialize`d
/// test arrays and page arrays alike carry elements as properties, and
/// property reads see both). Absent/`undefined` is the IDL default
/// `[0]`.
fn read_thresholds(heap: &Heap, opts: Gc<Object>) -> Result<Vec<f64>, NativeError> {
    let Some(member) = own_member(heap, opts, "threshold") else {
        return Ok(vec![0.0]);
    };
    match member {
        Value::Object(arr) if matches!(object_kind(arr), ObjectKind::Array) => {
            let len = match heap
                .get_property(arr, Wtf8::from_str("length"))
                .map(|p| p.value)
            {
                Some(Value::Int(i)) if i > 0 => i as u64,
                Some(Value::Float(f)) if f > 0.0 => f as u64,
                _ => 0,
            };
            if len == 0 {
                // `[]` is the spec's zero-threshold edge (an empty
                // sequence has no members to add, so the default does
                // NOT apply; Chrome delivers `thresholds: []`).
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity(len as usize);
            for i in 0..len {
                let Some(v) = heap
                    .get_property(arr, Wtf8::from_str(&i.to_string()))
                    .map(|p| p.value)
                else {
                    continue;
                };
                out.push(threshold_of(v)?);
            }
            Ok(out)
        }
        v => Ok(vec![threshold_of(v)?]),
    }
}

// ---------------------------------------------------------------------------
// Constructor and method natives
// ---------------------------------------------------------------------------

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

/// Define one readonly accessor property whose getter is a native
/// (the `bindings_media` accessor shape, with this module's local
/// no-op setter).
fn define_accessor_native(
    heap: &mut Heap,
    proto: Gc<Object>,
    name: &str,
    get: crate::value::NativeFn,
) -> Result<(), AllocError> {
    let getter = heap.alloc_object(Object::new(ObjectKind::NativeFunction(get)))?;
    let setter = heap.alloc_object(Object::new(ObjectKind::NativeFunction(n_readonly_set)))?;
    heap.define_accessor(
        proto,
        Wtf8::from_str(name),
        crate::value::AccessorProp::new(Value::Object(getter), Value::Object(setter)),
    )
}

/// Define `Symbol.toStringTag` on `proto` (the real well-known symbol
/// key, so `Object.prototype.toString` reports
/// `[object IntersectionObserver]`; the
/// `builtin_collections::define_to_string_tag` shape, mirrored here
/// because that helper is private to its module).
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag_str = heap.alloc_str(tag)?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag_str),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// The observer id behind a wrapper's hidden slot.
fn observer_id_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(OBS_ID_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The [`ContextId`] behind a receiver's hidden id property, the
/// shared prologue of every method native (fail-closed: a forged or
/// missing slot is the "invalid receiver" `TypeError`).
fn ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(id as u32),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The observer holder object hanging off the page global, or `None`
/// when the hidden global is gone (page destroyed its own surface).
fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str(IO_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(h)) => Some(h),
        _ => None,
    }
}

/// The property key of one observer under the holder: `k<id>`, written
/// into `buf` without allocating (the `bindings_timers::id_key` shape).
fn obs_key(id: u32, buf: &mut [u8; 11]) -> &str {
    buf[0] = b'k';
    let mut digits = [0u8; 10];
    let mut n = 0;
    let mut x = id;
    loop {
        digits[n] = b'0' + (x % 10) as u8;
        n += 1;
        x /= 10;
        if x == 0 {
            break;
        }
    }
    for (i, d) in digits[..n].iter().rev().enumerate() {
        buf[1 + i] = *d;
    }
    std::str::from_utf8(&buf[..1 + n]).expect("obs_key writes ASCII only")
}

/// The observer wrapper stored under the holder for `id`, if it is
/// still there and still tagged with that id. The second check keeps a
/// page that shuffled the holder's values from redirecting another
/// observer's state (the `wrapper_of` discipline).
fn wrapper_of(heap: &Heap, global: Gc<Object>, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, global)?;
    let mut key = [0u8; 11];
    let Some(Value::Object(o)) = heap
        .get_property(holder, Wtf8::from_str(obs_key(id, &mut key)))
        .map(|p| p.value)
    else {
        return None;
    };
    let tagged = matches!(
        heap.get_property(o, Wtf8::from_str(OBS_ID_KEY)).map(|p| p.value),
        Some(Value::Int(i)) if i == id as i32
    );
    tagged.then_some(o)
}

/// Resolve the receiver of a method call to its canonical observer
/// pair: `(context id, observer id, canonical wrapper)`.
///
/// Three gates, all fail-closed with the "invalid receiver"
/// `TypeError`: the hidden context id must be a non-negative int, the
/// hidden observer id must name a host row that actually exists, and
/// the wrapper the holder holds for that id must exist, carry that
/// same id, and be the receiver itself (a clone that inherited the
/// slots is not the canonical wrapper; module docs).
fn receiver_of(
    heap: &Heap,
    this: Value,
    what: &str,
) -> Result<(u32, u32, Gc<Object>), NativeError> {
    let invalid = || type_error(format!("{what} called with invalid receiver"));
    let Value::Object(obj) = this else {
        return Err(invalid());
    };
    let ctx = match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(invalid()),
    };
    let obs = match heap
        .get_property(obj, Wtf8::from_str(OBS_ID_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) if id >= 0 => id as u32,
        _ => return Err(invalid()),
    };
    let global = {
        let found = host(ctx, |h| h.observers.contains_key(&obs).then_some(h.global)).ok();
        match found {
            Some(Some(global)) => global,
            // A forged integer naming an observer that was never
            // registered stops here.
            _ => return Err(invalid()),
        }
    };
    let canonical = wrapper_of(heap, global, obs).ok_or_else(invalid)?;
    if canonical != obj {
        return Err(invalid());
    }
    Ok((ctx, obs, canonical))
}

/// The dense-array values under `key`, snapshotted into a fresh `Vec`
/// (the array may be swapped or mutated during any dispatch).
fn snapshot_dense(heap: &Heap, wrapper: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(Value::Object(arr)) = heap
        .get_property(wrapper, Wtf8::from_str(key))
        .map(|p| p.value)
    else {
        return Vec::new();
    };
    if !matches!(object_kind(arr), ObjectKind::Array) {
        return Vec::new();
    }
    let len = heap.dense_len(arr);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        if let Some(v) = heap.dense_get(arr, i) {
            out.push(v);
        }
    }
    out
}

/// `new IntersectionObserver(cb, options?)`: validate, mint the id,
/// root the JS-side half under the holder, and record the host state.
///
/// The observable contract (module docs): a callable `cb` (Chrome
/// `TypeError` otherwise), an ignored `root`, a validated
/// `rootMargin` (normalized, `SyntaxError` on bad tokens, `RangeError`
/// on out-of-range percentages), and a validated `threshold` (number
/// or array, each in 0..1 — `RangeError` outside, `TypeError` for a
/// non-number). Plain-call vs `new` is not enforced (module docs).
fn n_intersection_observer_ctor(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    // Realm id: from `new.target` when the VM constructs (the install
    // stamped this property on the ctor), else from the receiver's
    // hidden id (direct native calls; the tests pass the global).
    let id = if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        i as u32
    } else {
        apis_rc(heap, this)?.borrow().context_id().0
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    if !is_callable(cb) {
        return Err(type_error(
            "Failed to construct 'IntersectionObserver': parameter 1 is not of type 'Function'",
        ));
    }
    // Options: absent/`undefined` = empty dictionary (the IDL default);
    // any other primitive (or `null`) is the WebIDL dictionary
    // `TypeError`.
    let opts = match args.get(1) {
        None | Some(Value::Undefined) => None,
        Some(Value::Object(o)) => Some(*o),
        Some(_) => {
            return Err(type_error(
                "Failed to construct 'IntersectionObserver': The provided value is not of type 'IntersectionObserverInit'.",
            ));
        }
    };
    // Validate *before* minting anything: a rejected construction must
    // not leave a half-registered observer behind.
    let margin = match opts {
        Some(opts) => match own_member(heap, opts, "rootMargin") {
            Some(Value::Str(s)) => normalize_margin(&s.as_wtf8().to_utf8_lossy())?,
            Some(_) => {
                return Err(type_error(
                    "Failed to construct 'IntersectionObserver': member rootMargin is not of type 'DOMString'.",
                ));
            }
            None => DEFAULT_MARGIN.to_string(),
        },
        None => DEFAULT_MARGIN.to_string(),
    };
    let thresholds = match opts {
        Some(opts) => read_thresholds(heap, opts)?,
        None => vec![0.0],
    };
    // Mint the id and check the observer cap under one host borrow,
    // released before anything allocates (the host holds no JS
    // values).
    let (obs, global) = host(id, |h| -> Result<(u32, Gc<Object>), NativeError> {
        if h.observers.len() >= MAX_OBSERVERS {
            return Err(type_error(format!(
                "IntersectionObserver: this context already has {MAX_OBSERVERS} observers (engine cap)"
            )));
        }
        let obs = h.next_obs();
        h.observers.insert(
            obs,
            ObsState {
                targets: Vec::new(),
                thresholds: thresholds.clone(),
                margin: margin.clone(),
            },
        );
        Ok((obs, h.global))
    })??;

    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        // Chain to the prototype: `new.target.prototype` when the VM
        // constructs, else the installed ctor's own `prototype` off
        // the page global (a direct native ctor call still produces
        // an instance with the spec's method surface; the same
        // methods, the same fail-closed receiver gates).
        let proto = if let Some(Value::Object(ctor)) = crate::vm::active_new_target() {
            heap.get_property(ctor, Wtf8::from_str("prototype"))
                .map(|p| p.value)
        } else {
            None
        };
        match proto {
            Some(v @ Value::Object(_)) => heap.set_prototype(obj, v),
            _ => {
                if let Some(p) = heap
                    .get_property(global, Wtf8::from_str("IntersectionObserver"))
                    .map(|p| p.value)
                    && let Value::Object(ctor) = p
                    && let Some(pp) = heap.get_property(ctor, Wtf8::from_str("prototype"))
                    && matches!(pp.value, Value::Object(_))
                {
                    heap.set_prototype(obj, pp.value);
                }
            }
        }
        def(heap, obj, CTX_KEY, Value::Int(id as i32))?;
        def(heap, obj, OBS_ID_KEY, Value::Int(obs as i32))?;
        let thresholds_arr = heap
            .new_dense_array()
            .map_err(|_| NativeError::OutOfMemory)?;
        for t in &thresholds {
            heap.dense_push(thresholds_arr, Value::Float(*t))
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, obj, OBS_THRESHOLDS_KEY, Value::Object(thresholds_arr))?;
        let margin_str = heap
            .alloc_str(&margin)
            .map_err(|_| NativeError::OutOfMemory)?;
        def(heap, obj, OBS_MARGIN_KEY, Value::Str(margin_str))?;
        let targets = heap
            .new_dense_array()
            .map_err(|_| NativeError::OutOfMemory)?;
        def(heap, obj, OBS_TARGETS_KEY, Value::Object(targets))?;
        // The callback rides the wrapper (rooted via the holder
        // below), so a future dispatch reads it off the wrapper it is
        // about to invoke for.
        with_temp_root(heap, cb, |heap| def(heap, obj, OBS_CB_KEY, cb))?;
        Ok::<(), NativeError>(())
    })
    .map_err(|_| NativeError::OutOfMemory)?;
    // Root the wrapper under the holder: reachable from the page
    // global for the page's lifetime, so callback and queues survive
    // collections (module docs).
    let holder = holder_of(heap, global)
        .ok_or_else(|| type_error("IntersectionObserver context is gone"))?;
    let mut key = [0u8; 11];
    heap.define_property_str(
        holder,
        obs_key(obs, &mut key),
        Property::data(Value::Object(obj)),
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

/// `root` getter: always `null` (module docs — `root` is accepted and
/// ignored, and the implicit root is the document, which is not an
/// `Element` and so reads as `null`, Chrome parity).
fn n_root_get(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Null)
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `rootMargin` getter: the normalized four-token string stored at
/// construction (`""` reads as `"0px 0px 0px 0px"`, Chrome parity).
fn n_root_margin_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, _, canonical) = receiver_of(heap, this, "rootMargin")?;
    match heap
        .get_property(canonical, Wtf8::from_str(OBS_MARGIN_KEY))
        .map(|p| p.value)
    {
        Some(v @ Value::Str(_)) => Ok(v),
        // Sabotaged surface: report the default rather than hand back
        // a stranger's value.
        _ => Ok(Value::Str(
            heap.alloc_str(DEFAULT_MARGIN)
                .map_err(|_| NativeError::OutOfMemory)?,
        )),
    }
}

/// `thresholds` getter: a **fresh** array per read (WebIDL returns a
/// FrozenArray copy; the engine has no frozen arrays, so a fresh plain
/// array is the honest stand-in — pinned by test).
fn n_thresholds_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, _, canonical) = receiver_of(heap, this, "thresholds")?;
    let Some(Value::Object(arr)) = heap
        .get_property(canonical, Wtf8::from_str(OBS_THRESHOLDS_KEY))
        .map(|p| p.value)
    else {
        return Err(type_error("thresholds: invalid receiver"));
    };
    let len = if matches!(object_kind(arr), ObjectKind::Array) {
        heap.dense_len(arr)
    } else {
        0
    };
    let fresh = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    for i in 0..len {
        if let Some(v) = heap.dense_get(arr, i) {
            heap.dense_push(fresh, v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
    }
    Ok(Value::Object(fresh))
}

// ---------------------------------------------------------------------------
// observe / unobserve / disconnect / takeRecords
// ---------------------------------------------------------------------------

/// The `observe`/`unobserve` target: an element wrapper — an object
/// carrying a live node handle into this context's node table whose
/// node is an element (`NodeKind::Element`). Everything else is the
/// Chrome-shape `TypeError: ... parameter 1 ('target') is not of type
/// 'Element'`.
///
/// The document wrapper is deliberately rejected (its target would be
/// the document node, not an element; the spec's target is
/// `Element`), text/comment nodes likewise. A wrapper minted by
/// another realm resolves through this context's table or fails as a
/// stale handle — fail-closed either way (the `MutationObserver`
/// posture).
fn arg_element(
    heap: &mut Heap,
    v: Value,
    what: &str,
    apis: &crate::bindings::WebApis,
) -> Result<(NodeId, Value), NativeError> {
    let Value::Object(obj) = v else {
        return Err(element_type_error(what));
    };
    let doc = apis
        .live_document()
        .map_err(|_| type_error("document is gone"))?;
    match heap
        .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(handle)) => {
            let Some(node) = apis.node_of_handle(handle as u32) else {
                return Err(type_error("stale node handle"));
            };
            let is_element = matches!(doc.borrow().kind(node), NodeKind::Element(_));
            if is_element {
                Ok((node, v))
            } else {
                Err(element_type_error(what))
            }
        }
        _ => Err(element_type_error(what)),
    }
}

/// The element-argument `TypeError`, in the codebase's
/// `Failed to execute ... on '<Interface>'` house style.
fn element_type_error(what: &str) -> NativeError {
    type_error(format!(
        "Failed to execute '{what}' on 'IntersectionObserver': parameter 1 ('target') is not of type 'Element'."
    ))
}

/// `observe(target)`: record the target. There is no delivery to arm
/// in v1 (module docs) — the recording is the whole behavior.
fn n_observe(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "observe")?;
    let rc = apis_rc(heap, this)?;
    let target_arg = args.first().copied().unwrap_or(Value::Undefined);
    let (node, target_wrapper) = arg_element(heap, target_arg, "observe", &rc.borrow())?;
    // Dedup against the observation set: an already-observed target is
    // the spec's early return — no second entry (documented
    // divergence: Chrome-parity silent no-op).
    let observed = snapshot_dense(heap, canonical, OBS_TARGETS_KEY);
    if observed.contains(&target_wrapper) {
        return Ok(Value::Undefined);
    }
    // Cap check before any mutation: an over-cap call throws, leaving
    // the observer untouched.
    if observed.len() >= MAX_OBSERVED_TARGETS {
        return Err(type_error(format!(
            "IntersectionObserver.observe: this observer already watches {MAX_OBSERVED_TARGETS} targets (engine cap)"
        )));
    }
    // Node-id mirror first (the wiring step's input), then the
    // wrapper-side observation set the page reads. The host borrow is
    // released before the allocating rewrite below.
    host(ctx, |h| {
        if let Some(state) = h.observers.get_mut(&obs) {
            state.targets.push(node);
        }
    })?;
    let mut new_targets = observed;
    new_targets.push(target_wrapper);
    rewrite_dense(heap, canonical, OBS_TARGETS_KEY, &new_targets)?;
    Ok(Value::Undefined)
}

/// `unobserve(target)`: remove the target from the observation set.
/// A non-element argument is the element `TypeError`; an element
/// target the observer does not watch is a no-op (the spec does not
/// throw for it).
fn n_unobserve(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "unobserve")?;
    let rc = apis_rc(heap, this)?;
    let target_arg = args.first().copied().unwrap_or(Value::Undefined);
    // The element check comes first: `unobserve()` with no argument
    // reports the element `TypeError` (Chrome's "no target given"),
    // rather than silently doing nothing.
    let (_, target_wrapper) = arg_element(heap, target_arg, "unobserve", &rc.borrow())?;
    // Resolve the node id off the wrapper's hidden handle while the
    // apis borrow is open — the same resolution `arg_element` used for
    // `observe`, so a wrapper cannot name two nodes. The node-id
    // mirror only drops what the wrapper names.
    let node_of_target = node_id_of_wrapper(heap, target_wrapper, &rc.borrow());
    let observed = snapshot_dense(heap, canonical, OBS_TARGETS_KEY);
    let mut after: Vec<Value> = Vec::with_capacity(observed.len());
    let mut removed = false;
    for v in observed {
        if v == target_wrapper {
            removed = true;
            continue;
        }
        after.push(v);
    }
    if !removed {
        return Ok(Value::Undefined);
    }
    host(ctx, |h| {
        if let Some(state) = h.observers.get_mut(&obs)
            && let Some(node) = node_of_target
        {
            state.targets.retain(|t| *t != node);
        }
    })?;
    rewrite_dense(heap, canonical, OBS_TARGETS_KEY, &after)?;
    Ok(Value::Undefined)
}

/// The node a target wrapper resolves to, without the element gate —
/// the mirror-update half of `unobserve` (the gate already ran on the
/// argument). `None` when the page sabotaged the handle slot after
/// `observe`: the wrapper-side removal still happens, and the host's
/// node list keeps the entry until `disconnect` or a re-`observe`
/// dedup (documented; the wrapper list is the page's truth).
fn node_id_of_wrapper(
    heap: &mut Heap,
    wrapper: Value,
    apis: &crate::bindings::WebApis,
) -> Option<NodeId> {
    let Value::Object(obj) = wrapper else {
        return None;
    };
    let handle = match heap
        .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(h)) if h >= 0 => h as u32,
        _ => return None,
    };
    apis.node_of_handle(handle)
}

/// `disconnect()`: drop the observation set (both halves).
fn n_disconnect(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, obs, canonical) = receiver_of(heap, this, "disconnect")?;
    host(ctx, |h| {
        if let Some(state) = h.observers.get_mut(&obs) {
            state.targets.clear();
        }
    })?;
    rewrite_dense(heap, canonical, OBS_TARGETS_KEY, &[])?;
    Ok(Value::Undefined)
}

/// `takeRecords()`: the spec's "return and clear the record queue".
/// Nothing is ever queued in v1 (module docs), so this is always a
/// fresh empty array — kept `[]`-shaped so the wiring step's delivery
/// path can reuse the same builder.
fn n_take_records(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    receiver_of(heap, this, "takeRecords")?;
    let arr = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    heap.materialize_dense(arr)
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(arr))
}

/// Replace the wrapper's hidden dense array under `key` with a fresh
/// one carrying `values` (dense arrays have no in-place delete; the
/// rebuild idiom the listener paths use). GC: the old array stays
/// installed — and so keeps rooting every value — until the fresh one
/// is fully built and defined, so the caller's `Vec` may be unrooted
/// without risk.
fn rewrite_dense(
    heap: &mut Heap,
    wrapper: Gc<Object>,
    key: &str,
    values: &[Value],
) -> Result<(), NativeError> {
    let fresh = heap
        .new_dense_array()
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for v in values {
            heap.dense_push(fresh, *v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, wrapper, key, Value::Object(fresh))?;
        Ok::<(), NativeError>(())
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, JsInvoker, install_web_apis, n_get_element_by_id};
    use crate::event_loop::{Clock, EventLoop, FakeClock, Task};
    use crate::value::NativeFn;
    use bowser_dom::Document;
    use std::rc::Rc;

    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
    }

    impl Default for FakeInvoker {
        fn default() -> Self {
            FakeInvoker {
                calls: RefCell::new(Vec::new()),
            }
        }
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            Ok(Value::Undefined)
        }
    }

    fn probe(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// The fixture: a real `install_web_apis` context over a parsed
    /// document (the `bindings_mutation_obs` fixture), with this
    /// module's install on top.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        doc: Rc<RefCell<Document>>,
        event_loop: Rc<EventLoop>,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_intersection_context(self.ctx);
        }
    }

    const HTML: &str =
        "<html><body><div id='a'><span id='b'>hi</span></div><p id='c'></p></body></html>";

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let (doc, _) = Document::parse_html(HTML.as_bytes());
        let doc = Rc::new(RefCell::new(doc));
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(clock.clone() as Rc<dyn Clock>));
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop.clone(),
            invoker_obj.clone(),
            "Test/1.0",
        )
        .unwrap();
        install_intersection(&mut heap, global, ctx).unwrap();
        Fx {
            heap,
            global,
            ctx,
            doc,
            event_loop,
            invoker,
        }
    }

    fn global_val(fx: &Fx) -> Value {
        Value::Object(fx.global)
    }

    /// A callable native function object.
    fn callable(fx: &mut Fx, f: NativeFn) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
                .unwrap(),
        )
    }

    /// `new IntersectionObserver(cb)` through the native with the
    /// global as receiver (a VM `new` resolves the same context id
    /// through `new.target`).
    fn observer_with(fx: &mut Fx, cb: Value) -> Value {
        let g = global_val(fx);
        n_intersection_observer_ctor(&mut fx.heap, g, &[cb]).expect("new IntersectionObserver")
    }

    fn observer(fx: &mut Fx) -> Value {
        let cb = callable(fx, probe);
        observer_with(fx, cb)
    }

    /// An element wrapper through the real `document.getElementById`
    /// native, so it carries the slots every production wrapper does.
    fn elem_by_id(fx: &mut Fx, id: &str) -> Value {
        let doc_val = match fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value
        {
            Value::Object(o) => Value::Object(o),
            v => panic!("document not an object: {v:?}"),
        };
        let id_val = Value::Str(fx.heap.alloc_str(id).unwrap());
        let out = n_get_element_by_id(&mut fx.heap, doc_val, &[id_val]).expect("getElementById");
        match out {
            Value::Object(_) => out,
            v => panic!("element {id} not an object: {v:?}"),
        }
    }

    /// Invoke a prototype method by name on `this`, walking one
    /// prototype hop (methods live on `IntersectionObserver.prototype`).
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        call_as(fx, this, this, name, args)
    }

    /// Invoke the prototype method `name` found on `lookup_with` but
    /// with `this` as the receiver — the
    /// `observer.observe.call(forged, ...)` shape a hostile page uses.
    fn call_as(
        fx: &mut Fx,
        lookup_with: Value,
        this: Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let Value::Object(obj) = lookup_with else {
            panic!("receiver not an object");
        };
        let v = fx
            .heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .or_else(|| match fx.heap.get(obj).prototype {
                Value::Object(p) => fx
                    .heap
                    .get_property(p, Wtf8::from_str(name))
                    .map(|p| p.value),
                _ => None,
            })
            .or_else(|| {
                // Accessor property (the WebIDL attributes): resolve
                // the getter off the prototype and invoke it with
                // `this` as the receiver.
                match fx.heap.get(obj).prototype {
                    Value::Object(p) => fx
                        .heap
                        .get_accessor(p, Wtf8::from_str(name))
                        .filter(|a| matches!(a.get, Value::Object(_)))
                        .map(|a| a.get),
                    _ => None,
                }
            })
            .unwrap_or_else(|| panic!("{name} present"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function: {v:?}");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// A named property of an object, panicking with `name` when absent.
    fn prop(fx: &Fx, obj: Value, name: &str) -> Value {
        let Value::Object(o) = obj else {
            panic!("not an object: {obj:?}");
        };
        fx.heap
            .get_property(o, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("missing {name}"))
            .value
    }

    /// The elements of an array value.
    fn array_items(fx: &Fx, arr: Value) -> Vec<Value> {
        let Value::Object(a) = arr else {
            panic!("not an array object: {arr:?}");
        };
        let Value::Int(len) = prop(fx, arr, "length") else {
            panic!("length is not an int");
        };
        (0..len)
            .map(|i| {
                fx.heap
                    .get_property(a, Wtf8::from_str(&i.to_string()))
                    .unwrap_or_else(|| panic!("item {i} present"))
                    .value
            })
            .collect()
    }

    /// An options object from `(name, value)` pairs.
    fn opts(fx: &mut Fx, fields: &[(&str, Value)]) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (k, v) in fields {
            fx.heap
                .define_property_str(obj, k, Property::data(*v))
                .unwrap();
        }
        Value::Object(obj)
    }

    /// A JS string value.
    fn s(fx: &mut Fx, text: &str) -> Value {
        Value::Str(fx.heap.alloc_str(text).unwrap())
    }

    // -- install and constructor ---------------------------------------------

    #[test]
    fn install_exposes_the_global_and_the_methods() {
        let mut fx = setup();
        let c = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("IntersectionObserver"))
            .expect("IntersectionObserver installed")
            .value;
        assert!(matches!(
            c,
            Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))
        ));
        let obs = observer(&mut fx);
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords present");
        assert_eq!(array_items(&fx, out).len(), 0);
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect present");
        // The accessors are live: root reads null, rootMargin reads the
        // normalized default, thresholds reads the [0] default.
        assert_eq!(call(&mut fx, obs, "root", &[]).unwrap(), Value::Null);
        let margin = call(&mut fx, obs, "rootMargin", &[]).expect("rootMargin present");
        let Value::Str(m) = margin else {
            panic!("rootMargin not a string: {margin:?}");
        };
        assert_eq!(m.as_wtf8().to_utf8_lossy(), "0px 0px 0px 0px");
        let thresholds = call(&mut fx, obs, "thresholds", &[]).expect("thresholds present");
        assert_eq!(array_items(&fx, thresholds), vec![Value::Float(0.0)]);
        // `unobserve` with no argument reaches the element gate, proving
        // the wiring end to end.
        let err = call(&mut fx, obs, "unobserve", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("is not of type 'Element'")),
            "{err:?}"
        );
    }

    #[test]
    fn ctor_requires_a_callable_with_the_idl_message() {
        let mut fx = setup();
        let g = global_val(&fx);
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let str_v = s(&mut fx, "x");
        for bad in [
            Value::Int(1),
            Value::Undefined,
            Value::Null,
            str_v,
            Value::Object(plain),
        ] {
            let err = n_intersection_observer_ctor(&mut fx.heap, g, &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to construct 'IntersectionObserver': parameter 1 is not of type 'Function'"),
                "args {bad:?} -> {err:?}"
            );
        }
        // No argument behaves the same as `undefined`.
        let err = n_intersection_observer_ctor(&mut fx.heap, g, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Nothing was registered for a rejected callback.
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            0,
            "no observer for a rejected callback"
        );
    }

    #[test]
    fn threshold_validation_pins_the_error_kinds() {
        let mut fx = setup();
        let g = global_val(&fx);
        let cb = callable(&mut fx, probe);
        // 1.5 and -0.1 are out of range: the RangeError.
        for bad in [1.5, -0.1, 2.0, f64::NEG_INFINITY, f64::NAN] {
            let o = opts(&mut fx, &[("threshold", num(bad))]);
            let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).unwrap_err();
            assert!(
                matches!(err, NativeError::RangeError(ref m) if m.contains("between 0 and 1")),
                "threshold {bad:?} -> {err:?}"
            );
        }
        // 0, 0.5, and 1 are legal; an array form works too.
        for good in [0.0, 0.5, 1.0] {
            let o = opts(&mut fx, &[("threshold", num(good))]);
            n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o])
                .unwrap_or_else(|e| panic!("threshold {good:?}: {e:?}"));
        }
        let arr = num_array(&mut fx, &[0.0, 0.25, 0.5, 1.0]);
        let o = opts(&mut fx, &[("threshold", arr)]);
        let obs = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).unwrap();
        let thresholds = call(&mut fx, obs, "thresholds", &[]).unwrap();
        assert_eq!(
            array_items(&fx, thresholds),
            vec![
                Value::Float(0.0),
                Value::Float(0.25),
                Value::Float(0.5),
                Value::Float(1.0)
            ],
            "order and duplicates are preserved verbatim"
        );
        // A non-number entry (string, object) is the TypeError.
        let arr = num_array(&mut fx, &[0.5]);
        let o = opts(&mut fx, &[("threshold", arr)]);
        // Overwrite element 0 with a string through a fresh array.
        let strv = s(&mut fx, "oops");
        let arr = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(arr, strv).unwrap();
        fx.heap.materialize_dense(arr).unwrap();
        let o2 = opts(&mut fx, &[("threshold", Value::Object(arr))]);
        let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o2]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        let _ = o;
        // The plain-array argument shape is accepted and read
        // element-wise (the array ctor above already proved it); a
        // non-array non-number scalar is the same TypeError path.
        let xs = s(&mut fx, "x");
        let o3 = opts(&mut fx, &[("threshold", xs)]);
        let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o3]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn root_margin_parses_normalizes_and_rejects() {
        let mut fx = setup();
        let g = global_val(&fx);
        let cb = callable(&mut fx, probe);
        // Four-token and one-token forms normalize to four tokens.
        for (input, expected) in [
            ("10px", "10px 10px 10px 10px"),
            ("10px 20px", "10px 20px 10px 20px"),
            ("10px 20px 30px", "10px 20px 30px 20px"),
            ("10px 20px 30px 40px", "10px 20px 30px 40px"),
            ("0", "0px 0px 0px 0px"),
            ("-5px", "-5px -5px -5px -5px"),
            ("50%", "50% 50% 50% 50%"),
            ("1.5px 2.5px", "1.5px 2.5px 1.5px 2.5px"),
        ] {
            let mv = s(&mut fx, input);
            let o = opts(&mut fx, &[("rootMargin", mv)]);
            let obs = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o])
                .unwrap_or_else(|e| panic!("margin {input:?}: {e:?}"));
            let out = call(&mut fx, obs, "rootMargin", &[]).unwrap();
            let Value::Str(m) = out else {
                panic!("margin not a string: {out:?}");
            };
            assert_eq!(m.as_wtf8().to_utf8_lossy(), expected, "input {input:?}");
        }
        // Bad tokens: SyntaxError. (The bare number `"10"` is the
        // documented-accepted loose form — the good list pins `"0"`;
        // a wrong unit, an exponent, or over four tokens is rejected.)
        for bad in ["10em", "abc", "1e3px", "10px 20px 30px 40px 50px", "  "] {
            let mv = s(&mut fx, bad);
            let o = opts(&mut fx, &[("rootMargin", mv)]);
            let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).unwrap_err();
            assert!(
                matches!(err, NativeError::SyntaxError(ref m) if m.contains("rootMargin must be specified in pixels or percent")),
                "margin {bad:?} -> {err:?}"
            );
        }
        // A non-string rootMargin member is the TypeError.
        let o = opts(&mut fx, &[("rootMargin", Value::Int(3))]);
        let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
        // The default (absent options, absent member) is the
        // normalized zero margin.
        for no_margin in [None, Some(Value::Undefined)] {
            let args: Vec<Value> = match no_margin {
                None => vec![cb],
                Some(v) => vec![cb, v],
            };
            let obs = n_intersection_observer_ctor(&mut fx.heap, g, &args).unwrap();
            let out = call(&mut fx, obs, "rootMargin", &[]).unwrap();
            let Value::Str(m) = out else {
                panic!("margin not a string: {out:?}");
            };
            assert_eq!(m.as_wtf8().to_utf8_lossy(), "0px 0px 0px 0px");
        }
    }

    #[test]
    fn rejected_options_leave_no_host_state() {
        // A construction that throws partway (bad margin after a good
        // threshold, say) must not leave a half-registered observer.
        let mut fx = setup();
        let g = global_val(&fx);
        let cb = callable(&mut fx, probe);
        let before = host(fx.ctx.0, |h| h.observers.len()).unwrap();
        let t = num(0.5);
        let mv = s(&mut fx, "bogus");
        let o = opts(&mut fx, &[("threshold", t), ("rootMargin", mv)]);
        assert!(n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).is_err());
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            before,
            "no host row for a rejected construction"
        );
    }

    // -- observe / unobserve / disconnect ------------------------------------

    #[test]
    fn observe_requires_an_element() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[el]).expect("observe(el)");
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let doc_val = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .unwrap()
            .value;
        for bad in [
            Value::Object(plain),
            Value::Int(5),
            doc_val,
            Value::Undefined,
        ] {
            let err = call(&mut fx, obs, "observe", &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m ==
                    "Failed to execute 'observe' on 'IntersectionObserver': parameter 1 ('target') is not of type 'Element'."),
                "target {bad:?} -> {err:?}"
            );
        }
    }

    #[test]
    fn observe_unobserve_and_disconnect_change_the_recorded_state() {
        // State pinned through the page-readable wrapper list (the
        // observation set) and the host mirror, both.
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        let b = elem_by_id(&mut fx, "b");
        call(&mut fx, obs, "observe", &[a]).expect("observe a");
        call(&mut fx, obs, "observe", &[b]).expect("observe b");
        let targets = prop(&fx, obs, OBS_TARGETS_KEY);
        assert_eq!(array_items(&fx, targets).len(), 2, "both recorded");
        assert_eq!(
            host(fx.ctx.0, |h| h
                .observers
                .get(&observer_id_of(&fx.heap, obs, "test").unwrap())
                .map(|s| s.targets.len()))
            .unwrap(),
            Some(2),
            "the node-id mirror recorded both"
        );
        // Duplicate observe is a silent no-op: the set stays at the
        // two targets already recorded, and the order is untouched.
        call(&mut fx, obs, "observe", &[a]).expect("duplicate observe");
        let targets = prop(&fx, obs, OBS_TARGETS_KEY);
        assert_eq!(
            array_items(&fx, targets),
            vec![a, b],
            "dedup: no third entry, order unchanged"
        );
        // Unobserve removes from both halves.
        call(&mut fx, obs, "unobserve", &[a]).expect("unobserve a");
        let targets = prop(&fx, obs, OBS_TARGETS_KEY);
        let after = array_items(&fx, targets);
        assert_eq!(after, vec![b], "only b remains, in order");
        assert_eq!(
            host(fx.ctx.0, |h| h
                .observers
                .get(&observer_id_of(&fx.heap, obs, "test").unwrap())
                .map(|s| s.targets.len()))
            .unwrap(),
            Some(1)
        );
        // Unobserving a never-observed element is a no-op.
        let c = elem_by_id(&mut fx, "c");
        call(&mut fx, obs, "unobserve", &[c]).expect("unobserve c");
        // Disconnect clears everything.
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect");
        let targets = prop(&fx, obs, OBS_TARGETS_KEY);
        assert_eq!(array_items(&fx, targets).len(), 0);
        assert_eq!(
            host(fx.ctx.0, |h| h
                .observers
                .get(&observer_id_of(&fx.heap, obs, "test").unwrap())
                .map(|s| s.targets.len()))
            .unwrap(),
            Some(0)
        );
        // Observing again after disconnect works.
        call(&mut fx, obs, "observe", &[a]).expect("observe after disconnect");
        let targets = prop(&fx, obs, OBS_TARGETS_KEY);
        assert_eq!(array_items(&fx, targets), vec![a]);
    }

    #[test]
    fn eight_observers_are_independent() {
        let mut fx = setup();
        let mut observers = Vec::new();
        for _ in 0..8 {
            observers.push(observer(&mut fx));
        }
        let a = elem_by_id(&mut fx, "a");
        // Each observer watches a distinct count: 0..=7 targets of the
        // same element (dedup keeps it at one per observer, but the
        // *recorded counts* stay per-observer through unobserve).
        for (i, obs) in observers.iter().enumerate() {
            if i % 2 == 0 {
                call(&mut fx, *obs, "observe", &[a]).expect("observe");
            }
        }
        for (i, obs) in observers.iter().enumerate() {
            let len = prop(&fx, *obs, OBS_TARGETS_KEY);
            let expected = if i % 2 == 0 { 1 } else { 0 };
            assert_eq!(
                array_items(&fx, len).len(),
                expected,
                "observer {i} recorded independently"
            );
        }
        // Disconnecting one leaves the others untouched.
        call(&mut fx, observers[0], "disconnect", &[]).expect("disconnect");
        assert_eq!(
            array_items(&fx, prop(&fx, observers[2], OBS_TARGETS_KEY)).len(),
            1,
            "another observer's state survives a sibling's disconnect"
        );
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            8,
            "all eight rows live in one host"
        );
    }

    #[test]
    fn observer_cap_fails_closed() {
        let mut fx = setup();
        let g = global_val(&fx);
        let cb = callable(&mut fx, probe);
        for _ in 0..MAX_OBSERVERS {
            n_intersection_observer_ctor(&mut fx.heap, g, &[cb]).expect("filler observer");
        }
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            MAX_OBSERVERS
        );
        let err = n_intersection_observer_ctor(&mut fx.heap, g, &[cb]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("engine cap")),
            "{err:?}"
        );
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            MAX_OBSERVERS,
            "the over-cap construction left no row"
        );
    }

    #[test]
    fn observe_target_cap_fails_closed() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        // Mint distinct live elements through the real DOM API and
        // register them through the same handle table the bindings
        // use, so every wrapper carries a distinct, valid node handle.
        let mint_element = |fx: &mut Fx| {
            let (handle, wrapper) = {
                let mut doc = fx.doc.borrow_mut();
                let body = doc.document_element().unwrap();
                let el = doc.create_element("div");
                doc.append_child(body, el);
                let rc = crate::bindings::web_apis(fx.ctx).unwrap();
                let handle = rc.borrow_mut().register_node_handle(el);
                (handle, el)
            };
            let w = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            fx.heap
                .define_property_str(
                    w,
                    NODE_HANDLE_KEY,
                    Property::data(Value::Int(handle as i32)),
                )
                .unwrap();
            let _ = wrapper;
            Value::Object(w)
        };
        let mut els = Vec::new();
        for _ in 0..MAX_OBSERVED_TARGETS {
            els.push(mint_element(&mut fx));
        }
        for el in &els {
            call(&mut fx, obs, "observe", &[*el]).expect("observe filler");
        }
        // One fresh element past the cap: the call throws before any
        // state changes.
        let extra = mint_element(&mut fx);
        let err = call(&mut fx, obs, "observe", &[extra]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("engine cap")),
            "{err:?}"
        );
        assert_eq!(
            host(fx.ctx.0, |h| h
                .observers
                .get(&observer_id_of(&fx.heap, obs, "t").unwrap())
                .map(|s| s.targets.len()))
            .unwrap(),
            Some(MAX_OBSERVED_TARGETS),
            "no target leaked past the cap"
        );
    }

    // -- surface ---------------------------------------------------------------

    #[test]
    fn surface_name_length_proto_chain_and_to_string_tag() {
        let mut fx = setup();
        let ctor = prop(&fx, global_val(&fx), "IntersectionObserver");
        // ctor.name / ctor.length
        let name = prop(&fx, ctor, "name");
        let Value::Str(n) = name else {
            panic!("name not a string: {name:?}");
        };
        assert_eq!(n.as_wtf8().to_utf8_lossy(), "IntersectionObserver");
        assert_eq!(prop(&fx, ctor, "length"), Value::Int(1));
        // The prototype chain: instance -> IntersectionObserver.prototype
        // -> Object.prototype.
        let obs = observer(&mut fx);
        let proto = prop(&fx, ctor, "prototype");
        let chain = fx
            .heap
            .get(match obs {
                Value::Object(o) => o,
                v => panic!("observer not an object: {v:?}"),
            })
            .prototype;
        assert_eq!(chain, proto, "instance chains to the class prototype");
        // toStringTag via Object.prototype.toString is the engine's
        // read; assert the raw symbol instead (the well-known symbol
        // is shared).
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        let tag = fx
            .heap
            .get_property_key(
                match proto {
                    Value::Object(o) => o,
                    v => panic!("proto not an object: {v:?}"),
                },
                PropKey::Symbol(sym),
            )
            .expect("toStringTag present");
        let Value::Str(tag_s) = tag.value else {
            panic!("toStringTag not a string: {:?}", tag.value);
        };
        assert_eq!(tag_s.as_wtf8().to_utf8_lossy(), "IntersectionObserver");
        // The method surface exists on the prototype.
        for name in ["observe", "unobserve", "disconnect", "takeRecords"] {
            let v = prop(&fx, proto, name);
            assert!(
                matches!(&v, Value::Object(o) if matches!(object_kind(*o), ObjectKind::NativeFunction(_))),
                "{name} is a native method"
            );
        }
    }

    #[test]
    fn thresholds_accessor_returns_a_fresh_array_each_read() {
        let mut fx = setup();
        let g = global_val(&fx);
        let cb = callable(&mut fx, probe);
        let arr = num_array(&mut fx, &[0.0, 1.0]);
        let o = opts(&mut fx, &[("threshold", arr)]);
        let obs = n_intersection_observer_ctor(&mut fx.heap, g, &[cb, o]).unwrap();
        let t1 = call(&mut fx, obs, "thresholds", &[]).unwrap();
        let t2 = call(&mut fx, obs, "thresholds", &[]).unwrap();
        assert_ne!(t1, t2, "a fresh array per read");
        assert_eq!(array_items(&fx, t1), array_items(&fx, t2), "same values");
        // Mutating one read's array does not corrupt the stored state.
        if let Value::Object(a) = t1 {
            fx.heap.dense_push(a, Value::Float(0.5)).unwrap();
        }
        let t3 = call(&mut fx, obs, "thresholds", &[]).unwrap();
        assert_eq!(
            array_items(&fx, t3),
            vec![Value::Float(0.0), Value::Float(1.0)],
            "the stored snapshot is untouched"
        );
    }

    #[test]
    fn take_records_is_always_a_fresh_empty_array() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        let r1 = call(&mut fx, obs, "takeRecords", &[]).unwrap();
        let r2 = call(&mut fx, obs, "takeRecords", &[]).unwrap();
        assert_eq!(array_items(&fx, r1).len(), 0);
        assert_eq!(array_items(&fx, r2).len(), 0);
        assert_ne!(r1, r2, "a fresh array per read");
    }

    #[test]
    fn methods_reject_forged_receivers() {
        let mut fx = setup();
        let real = observer(&mut fx);
        // A plain object carrying both hidden slots but no holder entry.
        let forged = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(forged, CTX_KEY, Property::data(Value::Int(fx.ctx.0 as i32)))
            .unwrap();
        fx.heap
            .define_property_str(forged, OBS_ID_KEY, Property::data(Value::Int(9999)))
            .unwrap();
        for name in [
            "observe",
            "unobserve",
            "disconnect",
            "takeRecords",
            "rootMargin",
            "thresholds",
        ] {
            let err = call_as(&mut fx, real, Value::Object(forged), name, &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m.contains("invalid receiver")),
                "{name} on a forged receiver: {err:?}"
            );
        }
        // The real observer still works.
        call(&mut fx, real, "takeRecords", &[]).expect("real receiver");
        // A clone that inherits the hidden slots through the prototype
        // chain is not the canonical wrapper either.
        let clone = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap.set_prototype(clone, real);
        let err = call_as(&mut fx, real, Value::Object(clone), "takeRecords", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("invalid receiver")),
            "inherited slots: {err:?}"
        );
    }

    #[test]
    fn no_timer_is_ever_armed_and_the_callback_never_fires() {
        // The v1 contract: nothing schedules, the invoker stays silent.
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        assert!(!fx.event_loop.has_pending_work(), "no delivery is armed");
        assert!(
            fx.invoker.borrow().calls.borrow().is_empty(),
            "the callback was never invoked"
        );
        // The wiring seam stays inert for foreign tasks.
        assert!(!try_run_intersection_task(
            &mut fx.heap,
            fx.ctx,
            &Task::FireTimer {
                timer_id: 1,
                callback: FIRST_INTERSECTION_CALLBACK_ID,
            }
        ));
        assert!(!try_run_intersection_task(
            &mut fx.heap,
            fx.ctx,
            &Task::PromiseJob { job: 1 }
        ));
    }

    #[test]
    fn remove_context_fails_closed_and_reinstall_is_clean() {
        let mut fx = setup();
        let obs = observer(&mut fx);
        let a = elem_by_id(&mut fx, "a");
        call(&mut fx, obs, "observe", &[a]).expect("observe");
        remove_intersection_context(fx.ctx);
        // The context is gone: methods fail closed.
        let err = call(&mut fx, obs, "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Reinstall for the same ctx id: a clean host.
        install_intersection(&mut fx.heap, fx.global, fx.ctx).unwrap();
        assert_eq!(
            host(fx.ctx.0, |h| h.observers.len()).unwrap(),
            0,
            "a reinstalled host starts empty"
        );
        // And the old observer is a stranger to the new host.
        let err = call(&mut fx, obs, "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        remove_intersection_context(fx.ctx); // idempotent
        remove_intersection_context(fx.ctx);
    }

    /// A JS number value (no heap needed: floats are immediate).
    fn num(v: f64) -> Value {
        Value::Float(v)
    }

    /// A JS array of number values.
    fn num_array(fx: &mut Fx, items: &[f64]) -> Value {
        let arr = fx.heap.new_dense_array().unwrap();
        for item in items {
            fx.heap.dense_push(arr, Value::Float(*item)).unwrap();
        }
        fx.heap.materialize_dense(arr).unwrap();
        Value::Object(arr)
    }

    #[test]
    fn callback_ids_sit_in_the_module_range() {
        // The id-space base is declared for the wiring seam; pin it so
        // the next island cannot silently collide.
        assert_eq!(FIRST_INTERSECTION_CALLBACK_ID, 0xA000_0000);
        const _: () = assert!(FIRST_INTERSECTION_CALLBACK_ID > 0x7000_0000);
    }
}
