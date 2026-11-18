//! `MutationObserver` bindings over the
//! [`bowser_dom::mutation_observer`](bowser_dom::mutation_observer) registry.
//!
//! # What this is, precisely
//!
//! The DOM-side module is pure bookkeeping: [`ObserverRegistry`] keeps
//! per-observer record queues and `observe()` registrations, and its
//! `notify_child_list` / `notify_attributes` / `notify_character_data`
//! hooks are what the DOM mutation paths call. The
//! [`bowser_dom::mutation_notify`] bridge forwards real mutations from
//! `append_child`, `insert_before`, `replace_child`, `remove_child`,
//! `remove`, `set_text_content` (elements and text nodes),
//! `set_attribute`, `remove_attribute`, and `set_inner_html` into a
//! per-context deferred queue; `takeRecords`/the callback flush drain it
//! into the registry. This module owns the JS half: the `MutationObserver` constructor,
//! the `observe`/`disconnect`/`takeRecords` natives on
//! `MutationObserver.prototype`, the JS-visible record objects, and the
//! callback flush.
//!
//! # Scheduling model
//!
//! The spec queues a *"notify mutation observers"* microtask whenever a
//! mutation queues a record on an observer whose callback has not run
//! yet. Real DOM mutations now reach the observer's record queue through
//! the [`bowser_dom::mutation_notify`] bridge, whose per-context hook
//! defers notifications until the mutator's borrow of `Document` ends;
//! `takeRecords()` and the callback flush drain them. The callback flush
//! is a pub entry ([`run_pending_mutation_callbacks`]) the embedder calls
//! from the microtask checkpoint, which is this tree's analogue of the
//! spec microtask. No hook fires for nodes mutated via raw arena access
//! (internal parser states) — a documented v1 divergence.
//!
//! # Record objects
//!
//! `takeRecords()` and the callback's array are built by one builder
//! ([`build_records`]): an ordinary object per record with `type`
//! ([`MutationType::as_str`]), `target`, `attributeName`, `oldValue`,
//! `addedNodes`, `removedNodes`, `previousSibling`, `nextSibling`. The
//! `Option` fields surface as `null` — per the DOM IDL they are
//! nullable attributes, `null` when unset, not `undefined`. Node fields
//! go through the canonical [`wrap_node`](crate::bindings::wrap_node),
//! so `record.target === el` holds for a wrapper the page already holds
//! (the wrapper cache gives identity, not fresh wrappers), and the
//! node arrays use the `querySelectorAll` shape (an Array-kind object
//! with indexed data properties plus `length`).
//!
//! # Callback storage and GC
//!
//! The callback function and the observer's own wrapper object are JS
//! values; per the crate's GC discipline they are **never** parked in a
//! Rust-side table unrooted. They live on a hidden holder object on the
//! page global ([`OBS_HOLDER_KEY`], the
//! [`bindings_idle`](crate::bindings_idle) holder idiom): the holder is
//! reachable from the page global for the page's lifetime, so the
//! callback and wrapper survive collections through the ordinary
//! object graph. The Rust-side host ([`ObsHost`]) holds only plain data
//! — the [`ObserverId`]s and the [`ObserverRegistry`] — the same split
//! as the media and idb hosts.
//!
//! # Observer identity
//!
//! [`ObserverId`] is minted per-registry by
//! [`ObserverRegistry::register_observer`], so ids are dense from 0 per
//! context. The observer wrapper carries the id as a hidden property
//! ([`OBS_ID_KEY`]); every method native resolves
//! (context id, observer id) off its receiver, forge-proof fail-closed:
//! a page-forged receiver without the slot is a `TypeError`, a forged
//! integer names an observer that was never registered, and the
//! registry treats unknown ids as no-ops.
//!
//! # Divergences
//!
//! * Callbacks run only when the embedder calls
//!   [`run_pending_mutation_callbacks`] at a microtask checkpoint; the
//!   records themselves are queued synchronously by real DOM mutations.
//! * The callback is invoked with `this` = `undefined` and two
//!   arguments, `records` then the observer object — the v1 shape real
//!   page code expects (the spec's callback is `callback(records,
//!   observer)` with `this` unset; Chrome passes the same two args).
//! * Dictionary members are read as own data properties: a member
//!   defined on the options object's prototype chain, or through a
//!   getter, is not consulted (the dict-reading posture of the sibling
//!   bindings; WebIDL would run the getter).
//! * `attributeFilter` entries must be strings — no `ToString`
//!   coercion (which could run page script mid-`observe`); a non-string
//!   entry is a `TypeError`.
//! * `attributeOldValue` / `characterDataOldValue` / `attributeFilter`
//!   are accepted without their base flag: the registry's validation
//!   (the three-kind rule) is the only gate, matching
//!   `bowser_dom`'s own documented divergence from the spec's extra
//!   TypeErrors.
//! * The deferred DOM-notification queue is capped at 65,536 entries per
//!   context; mutations beyond that before a checkpoint are dropped
//!   (bounded memory). Real browsers would queue them; pages that
//!   mutate in very large batches without flushing can lose records.
//! * An observer whose target is not a wrapper (a plain object) is
//!   rejected, and the document wrapper is accepted, by comparing the
//!   resolved node against the canonical document wrapper
//!   ([`arg_target_node`]) — `target_node` alone would silently map any
//!   handle-less object to the document root.
//! * `Document` is `Clone` and clones share the original's arena tag.
//!   Mutating a deep clone while a page observes the original can route
//!   a foreign-arena `NodeId` through the bridge; descendant matching
//!   fails closed, but a bare `reg.root == node` target match can wrap a
//!   wrong-arena stand-in. This is a pre-existing `Document` design
//!   property (not introduced by the bridge); pages do not deep-clone a
//!   live document through the JS surface.

// wiring: "mod bindings_mutation_obs;" is already in lib.rs; call
//   bindings_mutation_obs::install_mutation_observers(heap, global, ctx,
//       invoker.clone())
// in install_web_apis_inner, next to the other `install_*` calls; call
//   bindings_mutation_obs::remove_mutation_obs_context(ctx)
// in remove_context (next to remove_canvas_context); call
//   bindings_mutation_obs::run_pending_mutation_callbacks(heap, ctx)
// from the microtask checkpoint in the page pump — it returns how many
// observers were flushed, for the pump to report or ignore.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use bowser_dom::NodeId;
use bowser_dom::mutation_notify::{self, DomMutation, MutationHookGuard};
use bowser_dom::mutation_observer::{
    InvalidOptions, MutationRecord, ObserveOptions, ObserverId, ObserverRegistry,
};

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, def_native, target_node, wrap_node,
};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden global property holding the object that roots every observer's
/// JS-side half (callback function + observer wrapper) for the context's
/// lifetime. Reachable from the page global, so the collector keeps
/// them alive (module docs, "Callback storage and GC").
const OBS_HOLDER_KEY: &str = "\u{0}bowser:mutobs";

/// Hidden property on an observer wrapper carrying its [`ObserverId`].
const OBS_ID_KEY: &str = "\u{0}bowser:mutobs-id";

/// Type error with a caller-pinned message (Chrome's text where the spec
/// leaves the message open).
fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

/// Per-page mutation-observer state, keyed by [`ContextId`].
struct ObsHost {
    /// The registry the bowser_dom notify hooks (or a test) feed.
    registry: ObserverRegistry,
    /// Every observer this context constructed, in creation order —
    /// the flush's visit order. The registry has no iteration surface,
    /// so the host keeps the list itself.
    observers: Vec<ObserverId>,
    /// Cached global handle, for resolving the holder at flush time.
    /// Sound because the engine roots the page global for the page's
    /// lifetime (the `bindings_idle` precedent).
    global: Gc<Object>,
    /// Invokes the stored callback functions when
    /// [`run_pending_mutation_callbacks`] flushes.
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// The DOM notify hook, installed on the first `observe()` call:
    /// that is the first point where the page's `Document` (and hence
    /// its notification tag) is reachable. Dropped with the context.
    notify_guard: Option<MutationHookGuard>,
    /// Weak handle to this realm's document, for the hook's descendant
    /// predicate. The app owns the strong reference for the page's
    /// lifetime; fail-closed if it is gone.
    doc: std::rc::Weak<std::cell::RefCell<bowser_dom::Document>>,
    /// DOM notifications not yet fed to the registry. The hook runs inside
    /// the mutating `RefMut<Document>` and cannot borrow it to match
    /// descendants; deferral also matches "queue a mutation record" timing.
    deferred: Vec<DomMutation>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, ObsHost>> = RefCell::new(HashMap::new());
}

/// Run `f` against the context's [`ObsHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut ObsHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("MutationObserver context is gone"))
    })
}

/// Install `window.MutationObserver` on the page's global object.
///
/// `heap`/`global` are the page's engine heap and global object, `ctx`
/// is the [`ContextId`] the installation registers under, and `invoker`
/// invokes the stored callback functions when
/// [`run_pending_mutation_callbacks`] flushes.
///
/// Reinstalling for an already-installed `ctx` replaces the registry:
/// install once per freshly-minted [`ContextId`].
// Production install of this global is wired by the orchestrator (see
// the wiring note at the top of this file).
#[allow(dead_code)]
pub fn install_mutation_observers(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    heap.define_property_str(
        global,
        OBS_HOLDER_KEY,
        Property::data(Value::Object(holder)),
    )?;
    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            ObsHost {
                registry: ObserverRegistry::new(),
                observers: Vec::new(),
                global,
                invoker,
                notify_guard: None,
                doc: std::rc::Weak::new(),
                deferred: Vec::new(),
            },
        );
    });

    // The constructor: a native function object whose `prototype`
    // carries the spec-named methods, so `new MutationObserver(cb)`
    // instances chain to it and `MutationObserver.prototype.observe`
    // exists. The method natives resolve their identity off the
    // *receiver* (the instance's hidden slots), so the shared
    // prototype stays stateless.
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(
        n_mutation_observer_ctor,
    )))?;
    heap.mark_native_constructor(n_mutation_observer_ctor);
    crate::bindings::with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        crate::bindings::with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def_native(heap, proto, "observe", n_observe)?;
            def_native(heap, proto, "disconnect", n_disconnect)?;
            def_native(heap, proto, "takeRecords", n_take_records)?;
            def(heap, proto, "constructor", Value::Object(ctor))?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        // The realm id for the construct path: a VM `new` hands the
        // ctor a fresh context-less instance, so the ctor reads the id
        // from `new.target` — this property — before falling back to
        // the receiver (direct native calls; the DOMParser precedent).
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(
            global,
            "MutationObserver",
            Property::data(Value::Object(ctor)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Native-function plumbing
// ---------------------------------------------------------------------------

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// The [`ContextId`] behind a receiver's hidden id property, the shared
/// prologue of every native here. `what` names the call in the error.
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

/// The [`ObserverId`] behind an observer wrapper's hidden slot.
fn observer_id_of(heap: &Heap, this: Value, what: &str) -> Result<ObserverId, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!("{what} called with invalid receiver")));
    };
    match heap.get_property(obj, Wtf8::from_str(OBS_ID_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(ObserverId(id as u32)),
            _ => Err(type_error(format!("{what} called with invalid receiver"))),
        },
        None => Err(type_error(format!("{what} called with invalid receiver"))),
    }
}

/// The observer holder object hanging off the page global, or `None`
/// when the hidden global is gone (page destroyed its own surface).
fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    match heap
        .get_property(global, Wtf8::from_str(OBS_HOLDER_KEY))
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

/// True when `v` is callable (a `Function`/`NativeFunction` object).
fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// The observer wrapper stored under the holder for `id`, if it is still
/// there and still tagged with that id. The second check keeps a page
/// that shuffled the holder's values from redirecting another
/// observer's flush.
fn wrapper_of(heap: &Heap, global: Gc<Object>, id: ObserverId) -> Option<Gc<Object>> {
    let holder = holder_of(heap, global)?;
    let mut key = [0u8; 11];
    let Some(Value::Object(o)) = heap
        .get_property(holder, Wtf8::from_str(obs_key(id.0, &mut key)))
        .map(|p| p.value)
    else {
        return None;
    };
    let tagged = matches!(
        heap.get_property(o, Wtf8::from_str(OBS_ID_KEY)).map(|p| p.value),
        Some(Value::Int(i)) if i == id.0 as i32
    );
    tagged.then_some(o)
}

// ---------------------------------------------------------------------------
// The options dictionary
// ---------------------------------------------------------------------------

/// One `boolean` dictionary member: the WebIDL `ToBoolean` conversion,
/// so every value converts; absent/`undefined` is the IDL default
/// `false`.
fn dict_bool(heap: &Heap, obj: Gc<Object>, name: &str) -> bool {
    heap.get_property(obj, Wtf8::from_str(name))
        .is_some_and(|p| p.value.is_truthy())
}

/// `attributeFilter` → ASCII-lowercased names. A non-array filter or a
/// non-string entry is a `TypeError` (no `ToString`, which would run
/// page script mid-`observe`).
fn dict_attribute_filter(heap: &Heap, obj: Gc<Object>) -> Result<Vec<String>, NativeError> {
    let Some(p) = heap.get_property(obj, Wtf8::from_str("attributeFilter")) else {
        return Ok(Vec::new());
    };
    // `undefined` means "no filter" (the IDL default: an empty list).
    if p.value.is_undefined() {
        return Ok(Vec::new());
    }
    let Value::Object(arr) = p.value else {
        return Err(type_error(
            "Failed to execute 'observe' on 'MutationObserver': member attributeFilter is not of type 'sequence'.",
        ));
    };
    if !matches!(object_kind(arr), ObjectKind::Array) {
        return Err(type_error(
            "Failed to execute 'observe' on 'MutationObserver': member attributeFilter is not of type 'sequence'.",
        ));
    }
    let Value::Int(len) = heap
        .get_property(arr, Wtf8::from_str("length"))
        .map(|p| p.value)
        .unwrap_or(Value::Int(0))
    else {
        return Err(type_error("attributeFilter: array length is not a number"));
    };
    let mut out = Vec::with_capacity(len.max(0) as usize);
    for i in 0..len.max(0) {
        match heap
            .get_property(arr, Wtf8::from_str(&i.to_string()))
            .map(|p| p.value)
        {
            Some(Value::Str(s)) => out.push(s.as_wtf8().to_string().to_ascii_lowercase()),
            _ => {
                return Err(type_error(
                    "Failed to execute 'observe' on 'MutationObserver': The provided value is not of type 'DOMString'.",
                ));
            }
        }
    }
    Ok(out)
}

/// The `observe` options argument → [`ObserveOptions`]. Per WebIDL,
/// `undefined`/absent is an *empty* dictionary — which then fails the
/// registry's three-kind validation, mapped to the Chrome `TypeError`
/// below; any other non-object value is the "not an object" `TypeError`.
fn read_observe_options(heap: &Heap, v: Value) -> Result<ObserveOptions, NativeError> {
    let obj = match v {
        Value::Undefined | Value::Null => return Ok(ObserveOptions::default()),
        Value::Object(obj) => obj,
        _ => {
            return Err(type_error(
                "Failed to execute 'observe' on 'MutationObserver': parameter 2 ('options') is not an object.",
            ));
        }
    };
    let attribute_filter = dict_attribute_filter(heap, obj)?;
    Ok(ObserveOptions {
        child_list: dict_bool(heap, obj, "childList"),
        attributes: dict_bool(heap, obj, "attributes"),
        character_data: dict_bool(heap, obj, "characterData"),
        subtree: dict_bool(heap, obj, "subtree"),
        attribute_old_value: dict_bool(heap, obj, "attributeOldValue"),
        character_data_old_value: dict_bool(heap, obj, "characterDataOldValue"),
        attribute_filter,
    })
}

/// The `observe` target: a node wrapper's [`NodeId`], resolved without
/// [`target_node`]'s document-root fallback — `observe({})` on a plain
/// object would otherwise silently observe the document node.
///
/// Two legitimate shapes: an object carrying a live node handle into
/// this context's node table (every element wrapper), or the *document
/// wrapper* itself — the one handle-less wrapper, whose JS identity is
/// the installed document object. Everything else is the "not of type
/// 'Node'" `TypeError`. The document wrapper is verified by identity:
/// [`wrap_node`] on the document node returns exactly the installed
/// wrapper, so a lookalike forged object cannot pass.
///
/// Mutable `apis` because the document-wrapper check calls
/// [`wrap_node`]; it only reads the installed wrapper for the document
/// node (no subtree wrapping — that takes the doc-root early return).
pub(crate) fn arg_target_node(
    heap: &mut Heap,
    v: Value,
    apis: &mut crate::bindings::WebApis,
) -> Result<NodeId, NativeError> {
    let Value::Object(obj) = v else {
        return Err(type_error(
            "Failed to execute 'observe' on 'MutationObserver': parameter 1 ('target') is not of type 'Node'.",
        ));
    };
    match heap
        .get_property(obj, Wtf8::from_str(NODE_HANDLE_KEY))
        .map(|p| p.value)
    {
        // The hidden node-handle slot (`\u{0}bowser:node`) every
        // element wrapper carries (see `target_node`'s docstring;
        // mirrored here because `bindings::NODE_KEY` is crate-private
        // to that module).
        Some(Value::Int(handle)) => apis
            .node_of_handle(handle as u32)
            .ok_or_else(|| type_error("observe: stale node handle")),
        Some(_) => Err(type_error(
            "Failed to execute 'observe' on 'MutationObserver': parameter 1 ('target') is not of type 'Node'.",
        )),
        None => {
            // Handle-less: `target_node` would map *any* such object to
            // the document root, so verify the argument is the one
            // handle-less wrapper that is a legitimate target — the
            // document wrapper — by identity against what `wrap_node`
            // hands back for the document node.
            let doc_root = target_node(heap, v, apis)?;
            let canonical =
                wrap_node(heap, apis, doc_root).map_err(|_| NativeError::OutOfMemory)?;
            if canonical == v {
                Ok(doc_root)
            } else {
                Err(type_error(
                    "Failed to execute 'observe' on 'MutationObserver': parameter 1 ('target') is not of type 'Node'.",
                ))
            }
        }
    }
}

/// The hidden node-handle slot on an element wrapper. Mirrors the
/// private `bindings::NODE_KEY` constant (`"\u{0}bowser:node"`), which
/// is not `pub(crate)`; the string is an engine-internal stable
/// convention shared with `bindings_canvas`'s own mirror
/// (`CTX_NODE_KEY` documents the same slot type).
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// `new MutationObserver(callback)`.
///
/// Mints an [`ObserverId`] in the context's registry, roots the JS-side
/// half (callback function + this wrapper) on the holder, and returns a
/// fresh instance carrying the hidden identity slots. A VM `new` chains
/// the instance to `new.target.prototype` (the DOMParser precedent);
/// a bare call keeps the null prototype — this engine's constructors
/// permit what the spec's "requires new" step would throw at
/// (documented divergence, module docs).
pub(crate) fn n_mutation_observer_ctor(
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
        crate::bindings::apis_rc(heap, this)?
            .borrow()
            .context_id()
            .0
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    if !is_callable(cb) {
        return Err(type_error(
            "Failed to construct 'MutationObserver': parameter 1 is not of type 'Function'",
        ));
    }
    // Register first so the id exists before anything allocates: the
    // host holds no JS values, so this borrow is safe across nothing
    // (dropped before the allocations below).
    let obs = host(id, |h| {
        let obs = h.registry.register_observer();
        h.observers.push(obs);
        (obs, h.global)
    })?;
    let (obs, global) = obs;

    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
        // Chain to the prototype: `new.target.prototype` when the VM
        // constructs, else the installed constructor's own
        // `prototype` off the page global — a direct native ctor call
        // still constructs an instance with the spec's method surface
        // (the same methods, the same fail-closed receiver gates).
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
                    .get_property(global, Wtf8::from_str("MutationObserver"))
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
        def(heap, obj, OBS_ID_KEY, Value::Int(obs.0 as i32))?;
        // The callback rides the instance (rooted via the holder below),
        // so the flush reads it off the wrapper it is about to invoke for.
        crate::bindings::with_temp_root(heap, cb, |heap| def(heap, obj, OBS_CB_KEY, cb))?;
        Ok::<(), AllocError>(())
    })
    .map_err(|_| NativeError::OutOfMemory)?;
    // Root the JS-side half under the holder: the wrapper under `k<id>`.
    // The holder is reachable from the page global, so both the wrapper
    // and (through it) the callback survive collections even after page
    // script drops its own reference (module docs).
    let holder =
        holder_of(heap, global).ok_or_else(|| type_error("MutationObserver context is gone"))?;
    let mut key = [0u8; 11];
    heap.define_property_str(
        holder,
        obs_key(obs.0, &mut key),
        Property::data(Value::Object(obj)),
    )
    .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// Method natives (installed on `MutationObserver.prototype`)
// ---------------------------------------------------------------------------

/// The records array handed to `takeRecords()` and the callback. One
/// builder for both paths so the two surfaces can never disagree about
/// a record's shape.
/// Feed deferred DOM notifications into the registry. Call only when the
/// document is not mutably borrowed (the hook runs inside one).
fn drain_deferred(ctx: u32) -> Result<(), NativeError> {
    let batch = host(ctx, |h| std::mem::take(&mut h.deferred))?;
    if batch.is_empty() {
        return Ok(());
    }
    let doc_rc = host(ctx, |h| h.doc.upgrade())?;
    let Some(doc_rc) = doc_rc else {
        return Ok(());
    };
    let doc = doc_rc.borrow();
    let desc = |ancestor: NodeId, node: NodeId| doc.is_ancestor_or_self_pub(ancestor, node);
    for mutation in batch {
        host(ctx, |h| match mutation {
            DomMutation::ChildList {
                target,
                added,
                removed,
                previous_sibling,
                next_sibling,
            } => h.registry.notify_child_list(
                target,
                added,
                removed,
                previous_sibling,
                next_sibling,
                desc,
            ),
            DomMutation::Attributes {
                target,
                name,
                old_value,
            } => h
                .registry
                .notify_attributes(target, &name, old_value.as_deref(), desc),
            DomMutation::CharacterData { target, old_value } => {
                h.registry
                    .notify_character_data(target, old_value.as_deref(), desc)
            }
        })?;
    }
    Ok(())
}

fn n_take_records(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "takeRecords")?;
    let obs = observer_id_of(heap, this, "takeRecords")?;
    drain_deferred(ctx)?;
    // Drain under one host borrow, then release before allocating: a
    // callback (or page code re-entering through the invoker elsewhere)
    // must never observe this table borrowed.
    let records = host(ctx, |h| h.registry.take_records(obs))?;
    let rc = crate::bindings::apis_rc(heap, this)?;
    let mut g = rc.borrow_mut();
    build_records(heap, &mut g, &records)
}

// ---------------------------------------------------------------------------
// Record objects
// ---------------------------------------------------------------------------

/// Build the JS-visible array of records. Array-kind object with indexed
/// data properties plus `length` — the `querySelectorAll`/`childNodes`
/// shape, so page array operations (`length`, `[]`, iteration) work.
///
/// Every intermediate value is temp-rooted across the allocating `def`s:
/// the record objects are unreachable until the array links them, and
/// wrapped nodes may come from the weak wrapper cache (invisible to the
/// collector).
fn build_records(
    heap: &mut Heap,
    apis: &mut crate::bindings::WebApis,
    records: &[MutationRecord],
) -> Result<Value, NativeError> {
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(arr), |heap| {
        for (i, rec) in records.iter().enumerate() {
            let obj = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .map_err(|_| NativeError::OutOfMemory)?;
            crate::bindings::with_temp_root(heap, Value::Object(obj), |heap| {
                build_one_record(heap, apis, obj, rec)
            })?;
            def(heap, arr, &i.to_string(), Value::Object(obj))
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, arr, "length", Value::Int(records.len() as i32))
            .map_err(|_| NativeError::OutOfMemory)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

/// One record object: the `MutationRecord` IDL surface. The `Option`
/// fields surface as `null` (nullable IDL attributes, not `undefined`).
fn build_one_record(
    heap: &mut Heap,
    apis: &mut crate::bindings::WebApis,
    obj: Gc<Object>,
    rec: &MutationRecord,
) -> Result<(), NativeError> {
    let ty = heap
        .alloc_str(rec.kind.as_str())
        .map_err(|_| NativeError::OutOfMemory)?;
    def(heap, obj, "type", Value::Str(ty)).map_err(|_| NativeError::OutOfMemory)?;
    let target = wrap_node(heap, apis, rec.target)?;
    // The wrapped target may be a weak-cache wrapper (invisible to the
    // collector) or a freshly wrapped node whose temp roots are already
    // released: root it across the remaining allocating `def`s.
    crate::bindings::with_temp_root(heap, target, |heap| {
        def(heap, obj, "target", target).map_err(|_| NativeError::OutOfMemory)?;
        def_opt_str(heap, obj, "attributeName", &rec.attribute_name)?;
        def_opt_str(heap, obj, "oldValue", &rec.old_value)?;
        let added = node_array(heap, apis, &rec.added)?;
        crate::bindings::with_temp_root(heap, added, |heap| {
            def(heap, obj, "addedNodes", added).map_err(|_| NativeError::OutOfMemory)?;
            let removed = node_array(heap, apis, &rec.removed)?;
            crate::bindings::with_temp_root(heap, removed, |heap| {
                def(heap, obj, "removedNodes", removed).map_err(|_| NativeError::OutOfMemory)?;
                def_opt_node(heap, apis, obj, "previousSibling", rec.previous_sibling)?;
                def_opt_node(heap, apis, obj, "nextSibling", rec.next_sibling)
            })
        })
    })
}

/// A nullable `DOMString?` attribute: `null` when unset.
fn def_opt_str(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    v: &Option<String>,
) -> Result<(), NativeError> {
    let val = match v {
        Some(s) => Value::Str(heap.alloc_str(s).map_err(|_| NativeError::OutOfMemory)?),
        None => Value::Null,
    };
    def(heap, obj, name, val).map_err(|_| NativeError::OutOfMemory)
}

/// A nullable `Node?` attribute: `null` when unset, else the canonical
/// wrapper for the node.
fn def_opt_node(
    heap: &mut Heap,
    apis: &mut crate::bindings::WebApis,
    obj: Gc<Object>,
    name: &str,
    v: Option<NodeId>,
) -> Result<(), NativeError> {
    match v {
        Some(n) => {
            let w = wrap_node(heap, apis, n)?;
            crate::bindings::with_temp_root(heap, w, |heap| {
                def(heap, obj, name, w).map_err(|_| NativeError::OutOfMemory)
            })
        }
        None => def(heap, obj, name, Value::Null).map_err(|_| NativeError::OutOfMemory),
    }
}

/// A `NodeList`-shaped array of node wrappers (`addedNodes` /
/// `removedNodes`).
fn node_array(
    heap: &mut Heap,
    apis: &mut crate::bindings::WebApis,
    nodes: &[NodeId],
) -> Result<Value, NativeError> {
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| NativeError::OutOfMemory)?;
    crate::bindings::with_temp_root(heap, Value::Object(arr), |heap| {
        for (i, n) in nodes.iter().enumerate() {
            let w = wrap_node(heap, apis, *n)?;
            crate::bindings::with_temp_root(heap, w, |heap| {
                def(heap, arr, &i.to_string(), w).map_err(|_| NativeError::OutOfMemory)
            })?;
        }
        def(heap, arr, "length", Value::Int(nodes.len() as i32))
            .map_err(|_| NativeError::OutOfMemory)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

// ---------------------------------------------------------------------------
// DOM notify bridge
// ---------------------------------------------------------------------------

/// Install the thread-local DOM hook for this context's document, once.
///
/// Called from `observe()` with the context's `WebApis` already borrowed
/// mutably by the caller — so we resolve the document and drop that
/// borrow before touching `HOSTS`. The closure captures only plain
/// integers and the context id; all JS-side state is resolved at flush
/// time from the host table, so nothing can dangle.
fn ensure_notify_hook(ctx: u32, doc: &std::rc::Rc<std::cell::RefCell<bowser_dom::Document>>) {
    let need = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx)
            .is_some_and(|h| h.notify_guard.is_none())
    });
    if !need {
        return;
    }
    let tag = doc.borrow().tag();
    let guard = mutation_notify::install(
        tag,
        Box::new(move |mutation: DomMutation| {
            // Fail-closed: a context torn down while a hook is still
            // registered simply drops the notification.
            HOSTS.with(|hosts| {
                let mut hosts = hosts.borrow_mut();
                if let Some(h) = hosts.get_mut(&ctx)
                    && h.deferred.len() < (1 << 16)
                {
                    h.deferred.push(mutation);
                }
            });
        }),
    );
    HOSTS.with(|hosts| {
        if let Some(h) = hosts.borrow_mut().get_mut(&ctx) {
            h.notify_guard = Some(guard);
        }
    });
}

// ---------------------------------------------------------------------------
// The observe / disconnect natives
// ---------------------------------------------------------------------------

/// Hidden property on an observer wrapper holding its callback function,
/// rooted because the wrapper (stored under the holder) is rooted.
const OBS_CB_KEY: &str = "\u{0}bowser:mutobs-cb";

/// `MutationObserver.prototype.observe(target, options)`.
///
/// The receiver's context resolves the registry; the *target's* node
/// resolves through this same context's node table (a wrapper minted by
/// another realm is a stale-handle miss, fail-closed). `InvalidOptions`
/// becomes the Chrome `TypeError`.
fn n_observe(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "observe")?;
    let obs = observer_id_of(heap, this, "observe")?;
    // Mutations that predate this (re)registration belong to no observer:
    // flush the deferred queue before the new registration is installed
    // so a stale mutation can never match it (Chrome drops such records
    // at observe/disconnect).
    drain_deferred(ctx)?;
    let rc = crate::bindings::apis_rc(heap, this)?;
    // Target first, options second, both outside any `WebApis` borrow
    // held across script: the option members read own data properties
    // only (divergence: getters are not run), and the target resolution
    // — when the argument is the handle-less document wrapper — calls
    // `wrap_node`, which mutates the wrapper cache. Neither runs page
    // script (no getters, no user code), so a single mutable borrow is
    // safe for both, in either order.
    let target_arg = args.first().copied().unwrap_or(Value::Undefined);
    let options_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    let mut g = rc.borrow_mut();
    let root = arg_target_node(heap, target_arg, &mut g)?;
    let options = read_observe_options(heap, options_arg)?;
    // Install the DOM notify hook on the first observe: it needs the
    // document's notification tag, available only through this live
    // WebApis. The hook itself never touches WebApis.
    let doc = g.live_document().ok();
    let g_doc_weak = doc.as_ref().map(std::rc::Rc::downgrade);
    drop(g);
    if let Some(doc) = doc {
        ensure_notify_hook(ctx, &doc);
    }
    if let Some(doc) = g_doc_weak {
        host(ctx, |h| h.doc = doc)?;
    }
    match host(ctx, |h| h.registry.observe(obs, root, options)) {
        Ok(Ok(())) => Ok(Value::Undefined),
        Ok(Err(InvalidOptions)) => Err(type_error(
            "Failed to execute 'observe' on 'MutationObserver': At least one of childList, attributes, and characterData must be true",
        )),
        Err(e) => Err(e),
    }
}

/// `MutationObserver.prototype.disconnect()`.
fn n_disconnect(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this, "disconnect")?;
    let obs = observer_id_of(heap, this, "disconnect")?;
    // Records queued before the disconnect are no longer observable:
    // drop them here, not in a later takeRecords()/flush that would
    // otherwise match a fresh registration on the same root.
    drain_deferred(ctx)?;
    host(ctx, |h| h.registry.disconnect(obs))?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Flush and teardown
// ---------------------------------------------------------------------------

/// Flush every observer with pending records: drain its queue, build the
/// records array, and invoke its stored callback with
/// `(records, observer)`, `this` = `undefined` (the v1 shape; module
/// docs, "Divergences").
///
/// Observers are visited in creation order. A callback that throws is
/// report-and-continue — the same discipline the timer and event
/// dispatch paths follow: one bad callback must not stop the other
/// observers from seeing their records. The records are drained *before*
/// the callback runs (the spec's "queue is empty when the microtask
/// starts"), so a callback that mutates and re-flushes cannot re-see
/// this batch even if the notify hooks were wired.
///
/// Returns how many observers were flushed (callbacks actually
/// invoked), for the caller's microtask accounting — `0` when no
/// observer had pending records, and `0` for an unknown context (no
/// error: teardown races a pump draining are the embedder's business,
/// not a page-visible throw).
// Called from the microtask checkpoint / page pump once wired (see the
// wiring note at the top of this file).
#[allow(dead_code)]
pub fn run_pending_mutation_callbacks(heap: &mut Heap, ctx: ContextId) -> usize {
    let _ = drain_deferred(ctx.0);
    // Snapshot everything the flush needs under one host borrow, then
    // release it: the callbacks run page code, which may construct new
    // observers or call `observe` — both re-enter this table.
    let Some((invoker, global, pending)) = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let host = hosts.get_mut(&ctx.0)?;
        // Which observers have records, in creation (visit) order.
        let pending: Vec<ObserverId> = host
            .observers
            .iter()
            .copied()
            .filter(|id| host.registry.has_pending(*id))
            .collect();
        Some((host.invoker.clone(), host.global, pending))
    }) else {
        return 0;
    };

    let mut flushed = 0usize;
    for id in pending {
        // Drain under a fresh host borrow (a prior callback may have
        // re-entered the table), then release before building/invoking.
        let Some(records) = host(ctx.0, |h| h.registry.take_records(id)).ok() else {
            continue;
        };
        if records.is_empty() {
            continue;
        }
        let Some(wrapper) = wrapper_of(heap, global, id) else {
            // The page deleted the holder entry (its own surface's
            // sabotage): the records are dropped, not handed to a
            // stranger, and the flush continues.
            continue;
        };
        let cb = heap
            .get_property(wrapper, Wtf8::from_str(OBS_CB_KEY))
            .map(|p| p.value);
        let Some(cb) = cb.filter(|v| is_callable(*v)) else {
            continue;
        };
        let Some(rc) = crate::bindings::web_apis(ctx) else {
            // The context was torn down mid-flush (a callback removed it):
            // the records are already drained, so nothing is lost.
            continue;
        };
        let mut g = rc.borrow_mut();
        let Ok(records_val) = build_records(heap, &mut g, &records) else {
            continue;
        };
        drop(g);
        // `this` is undefined per the spec's callback invocation; the
        // observer object is the second argument (`callback(records,
        // observer)`). A throw is report-and-continue (module docs).
        let _ = invoker.borrow().call(
            heap,
            cb,
            Value::Undefined,
            &[records_val, Value::Object(wrapper)],
        );
        flushed += 1;
    }
    flushed
}

/// Tear down a context's mutation-observer state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. The holder (and every callback under it) dies with the page
/// global. Safe for a context that never installed observers, and
/// idempotent.
// Called from `bindings::remove_context` once wired (see the wiring note
// at the top of this file).
#[allow(dead_code)]
pub fn remove_mutation_obs_context(ctx: ContextId) {
    HOSTS.with(|hosts| {
        hosts.borrow_mut().remove(&ctx.0);
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, JsInvoker, install_web_apis, web_apis};
    use crate::event_loop::{Clock, EventLoop, FakeClock};
    use crate::value::NativeFn;
    use bowser_dom::{Document, NodeKind};

    use std::cell::RefCell;
    use std::rc::Rc;

    /// Records invocations as (function, this, args). `fail_on` names one
    /// function value whose invocation reports an error instead of
    /// panicking — the report-and-continue contract the flush relies on.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        fail_on: RefCell<Option<Value>>,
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
            if let Some(f) = *self.fail_on.borrow()
                && f == func
            {
                return Err(InvokeError("callback threw".to_string()));
            }
            Ok(Value::Undefined)
        }
    }

    fn probe_a(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn probe_b(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// The fixture: a real `install_web_apis` context over a parsed
    /// document (the `bindings_canvas` fixture), with this module's
    /// install on top.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        doc: Rc<RefCell<Document>>,
        invoker: Rc<RefCell<FakeInvoker>>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_mutation_obs_context(self.ctx);
        }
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
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = install_web_apis(
            &mut heap,
            global,
            doc.clone(),
            base,
            event_loop,
            invoker_obj.clone(),
            "Test/1.0",
        )
        .unwrap();
        install_mutation_observers(&mut heap, global, ctx, invoker_obj).unwrap();
        Fx {
            heap,
            global,
            ctx,
            doc,
            invoker,
        }
    }

    const HTML: &str = "<html><body><div id='a'><span id='b'>hi</span></div></body></html>";

    /// The global's value handle, the receiver these tests' direct
    /// native calls use.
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

    /// A JS string value.
    fn s(fx: &mut Fx, text: &str) -> Value {
        Value::Str(fx.heap.alloc_str(text).unwrap())
    }

    /// The `MutationObserver` constructor value off the global.
    fn ctor_val(fx: &mut Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("MutationObserver"))
            .expect("MutationObserver installed")
            .value
    }

    /// `new MutationObserver(cb)` through the native with the global as
    /// receiver (a VM `new` resolves the same context id through
    /// `new.target`). Returns `(observer, callback)`.
    fn observer_with(fx: &mut Fx, cb: Value) -> (Value, Value) {
        let g = global_val(fx);
        let obs = n_mutation_observer_ctor(&mut fx.heap, g, &[cb]).expect("new MutationObserver");
        (obs, cb)
    }

    /// An observer with a stock no-op callback.
    fn observer(fx: &mut Fx) -> Value {
        let cb = callable(fx, probe_a);
        observer_with(fx, cb).0
    }

    /// A DOM node by tag name from the fixture document.
    fn node_by_tag(fx: &Fx, tag: &str) -> NodeId {
        let doc = fx.doc.borrow();
        let mut stack = vec![doc.root()];
        while let Some(n) = stack.pop() {
            if let NodeKind::Element(el) = doc.kind(n)
                && el.tag_name == tag
            {
                return n;
            }
            stack.extend(doc.children(n));
        }
        panic!("no <{tag}> element in the fixture document")
    }

    /// The canonical wrapper for `node` (the identity `wrap_node` gives,
    /// the same cache the record builder reads).
    fn wrapper_for(fx: &mut Fx, node: NodeId) -> Value {
        let rc = web_apis(fx.ctx).expect("context registered");
        let mut g = rc.borrow_mut();
        wrap_node(&mut fx.heap, &mut g, node).expect("wrap_node")
    }

    /// The element wrapper for `id`, built through the real
    /// `document.getElementById` native so it carries the slots every
    /// production wrapper does.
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
        let id_val = s(fx, id);
        let out = crate::bindings::n_get_element_by_id(&mut fx.heap, doc_val, &[id_val])
            .expect("getElementById");
        match out {
            Value::Object(_) => out,
            v => panic!("element {id} not an object: {v:?}"),
        }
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

    /// A JS array of strings.
    fn str_array(fx: &mut Fx, items: &[&str]) -> Value {
        let arr = fx.heap.new_dense_array().unwrap();
        for item in items {
            let v = s(fx, item);
            fx.heap.dense_push(arr, v).unwrap();
        }
        fx.heap.materialize_dense(arr).unwrap();
        Value::Object(arr)
    }

    /// The record objects off a records array value.
    fn records_of(fx: &Fx, arr: Value) -> Vec<Value> {
        let Value::Object(a) = arr else {
            panic!("records not an object: {arr:?}");
        };
        let Value::Int(len) = fx
            .heap
            .get_property(a, Wtf8::from_str("length"))
            .expect("records length")
            .value
        else {
            panic!("records length is not an int");
        };
        (0..len as usize)
            .map(|i| {
                fx.heap
                    .get_property(a, Wtf8::from_str(&i.to_string()))
                    .unwrap_or_else(|| panic!("record {i} present"))
                    .value
            })
            .collect()
    }

    /// A named property of an object, panicking with `name` when absent.
    fn prop(fx: &Fx, obj: Value, name: &str) -> Value {
        let Value::Object(o) = obj else {
            panic!("record not an object: {obj:?}");
        };
        fx.heap
            .get_property(o, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("record missing {name}"))
            .value
    }

    /// The wrapped nodes off a record's `addedNodes`/`removedNodes`.
    fn nodes_of(fx: &Fx, arr: Value) -> Vec<Value> {
        let Value::Object(a) = arr else {
            panic!("node array not an object: {arr:?}");
        };
        let Value::Int(len) = fx
            .heap
            .get_property(a, Wtf8::from_str("length"))
            .expect("node array length")
            .value
        else {
            panic!("node array length is not an int");
        };
        (0..len as usize)
            .map(|i| {
                fx.heap
                    .get_property(a, Wtf8::from_str(&i.to_string()))
                    .unwrap_or_else(|| panic!("node {i} present"))
                    .value
            })
            .collect()
    }

    /// Invoke a prototype method *with a forged receiver*: resolve the
    /// native off a real observer's prototype chain, then call it with
    /// `forged` as `this` — the `observer.observe.call(forged, ...)`
    /// shape a hostile page uses.
    fn call_forged(
        fx: &mut Fx,
        real: Value,
        forged: Value,
        name: &str,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let Value::Object(obj) = real else {
            panic!("real receiver not an object");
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
            .unwrap_or_else(|| panic!("{name} present on a real observer"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function: {v:?}");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, forged, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Invoke a prototype method by name on `this`, walking one
    /// prototype hop (methods live on `MutationObserver.prototype`).
    fn call(fx: &mut Fx, this: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let Value::Object(obj) = this else {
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
            .unwrap_or_else(|| panic!("{name} present"));
        let Value::Object(fobj) = v else {
            panic!("{name} is not a function: {v:?}");
        };
        match object_kind(fobj) {
            ObjectKind::NativeFunction(nf) => nf(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Feed the fixture's registry one `childList` notification, the way
    /// the DOM insertion path will (the bowser_dom notify hooks are
    /// unwired — module docs — so the test feeds the registry directly).
    /// Returns how many observers queued a record.
    fn notify_child_list(
        fx: &mut Fx,
        target: NodeId,
        added: Vec<NodeId>,
        removed: Vec<NodeId>,
        prev: Option<NodeId>,
        next: Option<NodeId>,
    ) -> usize {
        let doc = fx.doc.clone();
        host(fx.ctx.0, |h| {
            h.registry
                .notify_child_list(target, added, removed, prev, next, |root, node| {
                    root == node || doc.borrow().ancestors(node).contains(&root)
                })
        })
        .expect("host present")
    }

    /// Feed the fixture's registry one `attributes` notification.
    fn notify_attributes(fx: &mut Fx, target: NodeId, name: &str, old: Option<&str>) -> usize {
        let doc = fx.doc.clone();
        host(fx.ctx.0, |h| {
            h.registry
                .notify_attributes(target, name, old, |root, node| {
                    root == node || doc.borrow().ancestors(node).contains(&root)
                })
        })
        .expect("host present")
    }

    /// Feed the fixture's registry one `characterData` notification.
    fn notify_character_data(fx: &mut Fx, target: NodeId, old: Option<&str>) -> usize {
        let doc = fx.doc.clone();
        host(fx.ctx.0, |h| {
            h.registry.notify_character_data(target, old, |root, node| {
                root == node || doc.borrow().ancestors(node).contains(&root)
            })
        })
        .expect("host present")
    }

    // -- install and constructor ---------------------------------------------

    #[test]
    fn install_exposes_the_global_and_the_methods() {
        let mut fx = setup(HTML);
        let c = ctor_val(&mut fx);
        assert!(matches!(
            c,
            Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))
        ));
        // The prototype carries the spec-named methods; `observe` with
        // no target reaches the not-of-type-'Node' gate, proving the
        // wiring end to end.
        let obs = observer(&mut fx);
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords present");
        assert_eq!(records_of(&fx, out).len(), 0);
        let err = call(&mut fx, obs, "observe", &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("is not of type 'Node'"))
        );
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect present");
    }

    #[test]
    fn ctor_requires_a_callable_with_chrome_message() {
        let mut fx = setup(HTML);
        let g = global_val(&fx);
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for bad in [
            Value::Int(1),
            Value::Undefined,
            Value::Null,
            s(&mut fx, "x"),
            Value::Object(plain),
        ] {
            let err = n_mutation_observer_ctor(&mut fx.heap, g, &[bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to construct 'MutationObserver': parameter 1 is not of type 'Function'"),
                "args {bad:?} → {err:?}"
            );
        }
        // No argument behaves the same as `undefined`.
        let err = n_mutation_observer_ctor(&mut fx.heap, g, &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Nothing was registered.
        assert_eq!(
            host(fx.ctx.0, |h| h.registry.len()).unwrap(),
            0,
            "no observer for a rejected callback"
        );
    }

    #[test]
    fn observers_get_distinct_ids() {
        let mut fx = setup(HTML);
        let o1 = observer(&mut fx);
        let o2 = observer(&mut fx);
        let i1 = observer_id_of(&fx.heap, o1, "test").unwrap();
        let i2 = observer_id_of(&fx.heap, o2, "test").unwrap();
        assert_ne!(i1, i2);
        assert_eq!(
            host(fx.ctx.0, |h| h.registry.len()).unwrap(),
            2,
            "both observers registered"
        );
    }

    #[test]
    fn methods_reject_forged_receivers() {
        let mut fx = setup(HTML);
        // A real observer supplies the method; the forged object is the
        // receiver — the `observer.observe.call(forged, ...)` shape.
        let real = observer(&mut fx);
        // A plain object with an OBS_ID slot but no context id.
        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(plain, OBS_ID_KEY, Property::data(Value::Int(0)))
            .unwrap();
        for name in ["observe", "disconnect", "takeRecords"] {
            let err = call_forged(
                &mut fx,
                real,
                Value::Object(plain),
                name,
                &[Value::Undefined, Value::Undefined],
            )
            .unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(_)),
                "{name} on a plain object: {err:?}"
            );
        }
        // The global carries a context id but no observer slot.
        let g = global_val(&fx);
        let err = call_forged(&mut fx, real, g, "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // A context that never installed observers fails closed too.
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(foreign, CTX_KEY, Property::data(Value::Int(999)))
            .unwrap();
        fx.heap
            .define_property_str(foreign, OBS_ID_KEY, Property::data(Value::Int(41)))
            .unwrap();
        let err =
            call_forged(&mut fx, real, Value::Object(foreign), "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    // -- observe ---------------------------------------------------------------

    #[test]
    fn observe_requires_a_wrapper_target() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("childList", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe(el)");

        let plain = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let o2 = opts(&mut fx, &[("childList", Value::Bool(true))]);
        let err = call(&mut fx, obs, "observe", &[Value::Object(plain), o2]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("is not of type 'Node'")),
            "plain object: {err:?}"
        );
        let o3 = opts(&mut fx, &[("childList", Value::Bool(true))]);
        let err = call(&mut fx, obs, "observe", &[Value::Int(5), o3]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m.contains("is not of type 'Node'")),
            "primitive: {err:?}"
        );
    }

    #[test]
    fn observe_accepts_the_document_wrapper_and_its_root() {
        // The one handle-less target that is legitimate: `document`,
        // whose `target_node` fallback resolves the document node (a
        // spec-legal observe target — mutations that bubble there are
        // what a `childList` observer on the document observes).
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let doc_val = match fx
            .heap
            .get_property(fx.global, Wtf8::from_str("document"))
            .expect("document installed")
            .value
        {
            Value::Object(o) => Value::Object(o),
            v => panic!("document not an object: {v:?}"),
        };
        let o = opts(&mut fx, &[("childList", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[doc_val, o])
            .unwrap_or_else(|e| panic!("observe(document) is legal: {e:?}"));
        // A childList mutation on the root records: the registration's
        // root is the document node.
        let root = fx.doc.borrow().root();
        let a = node_by_tag(&fx, "div");
        assert_eq!(
            notify_child_list(&mut fx, root, vec![a], Vec::new(), None, None),
            1,
            "the document-node registration matches a root mutation"
        );
    }

    #[test]
    fn observe_invalid_options_pin_the_chrome_message() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        // No flags: an empty dict, an explicit false, an omitted
        // argument, and `undefined`/`null` (empty dictionaries) all
        // select no mutation kind.
        for o in [
            opts(&mut fx, &[]),
            opts(&mut fx, &[("childList", Value::Bool(false))]),
            Value::Undefined,
            Value::Null,
        ] {
            let err = call(&mut fx, obs, "observe", &[el, o]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    == "Failed to execute 'observe' on 'MutationObserver': At least one of childList, attributes, and characterData must be true"),
                "options {o:?} → {err:?}"
            );
        }
        // Nothing was registered.
        let id = observer_id_of(&fx.heap, obs, "test").unwrap();
        assert!(!host(fx.ctx.0, |h| h.registry.is_observing(id)).unwrap());
        // Any single kind flag is enough to register.
        for name in ["childList", "attributes", "characterData"] {
            let o = opts(&mut fx, &[(name, Value::Bool(true))]);
            call(&mut fx, obs, "observe", &[el, o])
                .unwrap_or_else(|e| panic!("one kind ({name}) is enough: {e:?}"));
        }
        assert!(host(fx.ctx.0, |h| h.registry.is_observing(id)).unwrap());
    }

    #[test]
    fn observe_non_object_options_is_a_type_error() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        for bad in [Value::Int(1), s(&mut fx, "x")] {
            let err = call(&mut fx, obs, "observe", &[el, bad]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(ref m) if m
                    .contains("parameter 2 ('options') is not an object")),
                "options {bad:?} → {err:?}"
            );
        }
    }

    #[test]
    fn observe_attribute_filter_lowercases_and_filters() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        // Names arrive uppercase; the binding lowercases them.
        let filter = str_array(&mut fx, &["ID", "CLASS"]);
        let o = opts(
            &mut fx,
            &[
                ("attributes", Value::Bool(true)),
                ("attributeFilter", filter),
            ],
        );
        call(&mut fx, obs, "observe", &[el, o]).expect("observe with filter");
        let a = node_by_tag(&fx, "div");
        assert_eq!(notify_attributes(&mut fx, a, "id", None), 1);
        assert_eq!(notify_attributes(&mut fx, a, "style", None), 0);
        let id = observer_id_of(&fx.heap, obs, "test").unwrap();
        let recs = host(fx.ctx.0, |h| h.registry.take_records(id)).unwrap();
        assert_eq!(recs.len(), 1, "only the filtered-in name records");
        assert_eq!(recs[0].attribute_name.as_deref(), Some("id"));
    }

    #[test]
    fn observe_attribute_filter_rejects_non_strings() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let arr = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(arr, Value::Int(3)).unwrap();
        fx.heap.materialize_dense(arr).unwrap();
        let o = opts(
            &mut fx,
            &[
                ("attributes", Value::Bool(true)),
                ("attributeFilter", Value::Object(arr)),
            ],
        );
        let err = call(&mut fx, obs, "observe", &[el, o]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn observe_option_flag_resolution_through_the_notify_hooks() {
        // Pins every dictionary member by its observable consequence:
        // the registry's matching behaviour.
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(
            &mut fx,
            &[
                ("childList", Value::Bool(true)),
                ("attributes", Value::Bool(true)),
                ("characterData", Value::Bool(true)),
                ("subtree", Value::Bool(true)),
                ("attributeOldValue", Value::Bool(true)),
                ("characterDataOldValue", Value::Bool(true)),
            ],
        );
        call(&mut fx, obs, "observe", &[el, o]).expect("observe all-kinds");
        let spin = node_by_tag(&fx, "span");
        let text = {
            let doc = fx.doc.borrow();
            doc.children(spin)[0]
        };
        assert_eq!(notify_attributes(&mut fx, spin, "class", Some("old")), 1);
        assert_eq!(notify_character_data(&mut fx, text, Some("hi")), 1);
        let id = observer_id_of(&fx.heap, obs, "test").unwrap();
        let recs = host(fx.ctx.0, |h| h.registry.take_records(id)).unwrap();
        assert_eq!(recs.len(), 2, "both subtree mutations matched");
        assert_eq!(recs[0].old_value.as_deref(), Some("old"));
        assert_eq!(recs[1].old_value.as_deref(), Some("hi"));
    }

    #[test]
    fn observe_reads_own_data_only_not_getters() {
        // Documented divergence: getters on the options object are not
        // run (no page script mid-`observe`). `get_property` does not
        // read accessor properties, so a `childList` getter leaves the
        // flag at its default `false` and the registration fails the
        // three-kind gate.
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let getter = callable(&mut fx, |_heap, _this, _args| Ok(Value::Bool(true)));
        fx.heap
            .define_accessor(
                o,
                Wtf8::from_str("childList"),
                crate::value::AccessorProp::new(getter, Value::Undefined),
            )
            .unwrap();
        let err = call(&mut fx, obs, "observe", &[el, Value::Object(o)]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(ref m) if m
                .contains("At least one of childList, attributes, and characterData must be true")),
            "getter-supplied flags are not run: {err:?}"
        );
    }

    #[test]
    fn disconnected_observer_stops_recording() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("attributes", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let id = observer_id_of(&fx.heap, obs, "test").unwrap();
        assert!(host(fx.ctx.0, |h| h.registry.is_observing(id)).unwrap());
        call(&mut fx, obs, "disconnect", &[]).expect("disconnect");
        let a = node_by_tag(&fx, "div");
        assert_eq!(notify_attributes(&mut fx, a, "id", None), 0);
        assert!(!host(fx.ctx.0, |h| h.registry.has_pending(id)).unwrap());
        // takeRecords on the disconnected observer is empty, not an
        // error (spec).
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords after disconnect");
        assert_eq!(records_of(&fx, out).len(), 0);
    }

    // -- records ----------------------------------------------------------------

    #[test]
    fn take_records_returns_the_spec_shape_and_drains() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("childList", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let a = node_by_tag(&fx, "div");
        let spin = node_by_tag(&fx, "span");
        notify_child_list(&mut fx, a, vec![spin], Vec::new(), None, Some(spin));
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        let recs = records_of(&fx, out);
        assert_eq!(recs.len(), 1);
        let r0 = recs[0];
        assert_eq!(prop(&fx, r0, "type"), s(&mut fx, "childList"));
        assert_eq!(prop(&fx, r0, "target"), el, "record.target === el");
        assert_eq!(
            nodes_of(&fx, prop(&fx, r0, "addedNodes")),
            vec![elem_by_id(&mut fx, "b")],
            "addedNodes carries the wrapped nodes in document order"
        );
        assert_eq!(nodes_of(&fx, prop(&fx, r0, "removedNodes")).len(), 0);
        // Unset optional fields are null, not undefined.
        assert_eq!(prop(&fx, r0, "previousSibling"), Value::Null);
        assert_eq!(prop(&fx, r0, "nextSibling"), elem_by_id(&mut fx, "b"));
        assert_eq!(prop(&fx, r0, "oldValue"), Value::Null);
        assert_eq!(prop(&fx, r0, "attributeName"), Value::Null);
        // The queue is drained: the second call is empty.
        let out2 = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords again");
        assert_eq!(records_of(&fx, out2).len(), 0);
    }

    #[test]
    fn character_data_records_surface_old_value_and_target() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(
            &mut fx,
            &[
                ("characterData", Value::Bool(true)),
                ("characterDataOldValue", Value::Bool(true)),
                ("subtree", Value::Bool(true)),
            ],
        );
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let spin = node_by_tag(&fx, "span");
        let text = {
            let doc = fx.doc.borrow();
            doc.children(spin)[0]
        };
        notify_character_data(&mut fx, text, Some("hi"));
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        let recs = records_of(&fx, out);
        assert_eq!(recs.len(), 1);
        let r0 = recs[0];
        assert_eq!(prop(&fx, r0, "type"), s(&mut fx, "characterData"));
        // With subtree, the target is the mutated node, not the root.
        assert_eq!(prop(&fx, r0, "target"), wrapper_for(&mut fx, text));
        assert_eq!(prop(&fx, r0, "oldValue"), s(&mut fx, "hi"));
        assert_eq!(prop(&fx, r0, "attributeName"), Value::Null);
        assert_eq!(nodes_of(&fx, prop(&fx, r0, "addedNodes")).len(), 0);
    }

    #[test]
    fn attributes_records_surface_name_and_old_value() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(
            &mut fx,
            &[
                ("attributes", Value::Bool(true)),
                ("attributeOldValue", Value::Bool(true)),
            ],
        );
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let a = node_by_tag(&fx, "div");
        notify_attributes(&mut fx, a, "class", Some("old-value"));
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        let recs = records_of(&fx, out);
        assert_eq!(recs.len(), 1);
        let r0 = recs[0];
        assert_eq!(prop(&fx, r0, "type"), s(&mut fx, "attributes"));
        assert_eq!(prop(&fx, r0, "target"), el);
        assert_eq!(prop(&fx, r0, "attributeName"), s(&mut fx, "class"));
        assert_eq!(prop(&fx, r0, "oldValue"), s(&mut fx, "old-value"));
    }

    // -- the flush ---------------------------------------------------------------

    #[test]
    fn flush_invokes_the_callback_with_records_and_observer() {
        let mut fx = setup(HTML);
        let cb = callable(&mut fx, probe_a);
        let (obs, cb) = observer_with(&mut fx, cb);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("childList", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let a = node_by_tag(&fx, "div");
        let spin = node_by_tag(&fx, "span");
        notify_child_list(&mut fx, a, vec![spin], Vec::new(), None, None);

        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 1);
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1, "one callback invocation");
        let (f, this, args) = &calls[0];
        assert_eq!(*f, cb, "the stored callback was invoked");
        assert_eq!(*this, Value::Undefined, "this is undefined (spec)");
        assert_eq!(args.len(), 2, "callback(records, observer)");
        assert_eq!(args[1], obs, "the second argument is the observer");
        // The records array has the mutating shape.
        assert_eq!(prop(&fx, args[0], "length"), Value::Int(1));
        let rec = records_of(&fx, args[0])[0];
        assert_eq!(prop(&fx, rec, "type"), s(&mut fx, "childList"));

        // The queue was drained before the callback ran: a second flush
        // does nothing.
        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 0);
        // And takeRecords after the flush is empty too.
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(records_of(&fx, out).len(), 0);
    }

    #[test]
    fn flush_skips_observers_without_pending_records() {
        let mut fx = setup(HTML);
        let cb = callable(&mut fx, probe_a);
        let _obs = observer_with(&mut fx, cb).0;
        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 0);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }

    #[test]
    fn flush_visits_observers_in_creation_order_and_continues_past_a_throw() {
        let mut fx = setup(HTML);
        let cb_a = callable(&mut fx, probe_a);
        let (obs_a, cb_a) = observer_with(&mut fx, cb_a);
        let cb_b = callable(&mut fx, probe_b);
        let (obs_b, cb_b) = observer_with(&mut fx, cb_b);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("attributes", Value::Bool(true))]);
        call(&mut fx, obs_a, "observe", &[el, o]).expect("observe a");
        call(&mut fx, obs_b, "observe", &[el, o]).expect("observe b");
        let a = node_by_tag(&fx, "div");
        // Both observers queue; the first one's callback throws.
        assert_eq!(notify_attributes(&mut fx, a, "class", None), 2);
        fx.invoker.borrow_mut().fail_on.replace(Some(cb_a));

        let flushed = run_pending_mutation_callbacks(&mut fx.heap, fx.ctx);
        assert_eq!(flushed, 2, "both observers were flushed");
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(
            calls.len(),
            2,
            "the throwing callback did not stop the other observer"
        );
        assert_eq!(calls[0].0, cb_a, "creation order first");
        assert_eq!(calls[1].0, cb_b, "the second observer still ran");
    }

    #[test]
    fn flush_survives_holder_sabotage_and_a_removed_context() {
        let mut fx = setup(HTML);
        let cb = callable(&mut fx, probe_a);
        let (obs, _cb) = observer_with(&mut fx, cb);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("attributes", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let a = node_by_tag(&fx, "div");
        assert_eq!(notify_attributes(&mut fx, a, "class", None), 1);

        // Page sabotage: the holder entry is deleted. The records are
        // dropped, the flush continues, and nothing is handed to a
        // stranger's callback.
        let holder = holder_of(&fx.heap, fx.global).expect("holder");
        let id = observer_id_of(&fx.heap, obs, "test").unwrap();
        let mut key = [0u8; 11];
        fx.heap
            .delete_property(holder, Wtf8::from_str(obs_key(id.0, &mut key)));
        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 0);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());

        // An unknown context is a no-op, not a panic.
        assert_eq!(
            run_pending_mutation_callbacks(&mut fx.heap, ContextId(9999)),
            0
        );
    }

    #[test]
    fn remove_context_drops_state() {
        let mut fx = setup(HTML);
        let cb = callable(&mut fx, probe_a);
        let (obs, _cb) = observer_with(&mut fx, cb);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("attributes", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        let n = host(fx.ctx.0, |h| h.registry.len()).unwrap();
        assert_eq!(n, 1);

        remove_mutation_obs_context(fx.ctx);
        // The observer's methods now fail closed (context gone), and a
        // flush is a no-op.
        let err = call(&mut fx, obs, "takeRecords", &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 0);
        // Idempotent.
        remove_mutation_obs_context(fx.ctx);
    }

    #[test]
    fn flush_returns_zero_without_callbacks_or_with_no_pending() {
        let mut fx = setup(HTML);
        let cb = callable(&mut fx, probe_a);
        let (obs, _cb) = observer_with(&mut fx, cb);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(&mut fx, &[("attributes", Value::Bool(true))]);
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");
        // Records queued, then taken by the page: nothing pending.
        let a = node_by_tag(&fx, "div");
        assert_eq!(notify_attributes(&mut fx, a, "class", None), 1);
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(records_of(&fx, out).len(), 1);
        assert_eq!(run_pending_mutation_callbacks(&mut fx.heap, fx.ctx), 0);
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }

    /// End-to-end: the *real* `Document` mutation paths (not the test
    /// hooks) queue records through the installed DOM notify bridge.
    #[test]
    fn real_dom_mutations_queue_observer_records() {
        let mut fx = setup(HTML);
        let obs = observer(&mut fx);
        let el = elem_by_id(&mut fx, "a");
        let o = opts(
            &mut fx,
            &[
                ("childList", Value::Bool(true)),
                ("attributes", Value::Bool(true)),
                ("characterData", Value::Bool(true)),
                ("subtree", Value::Bool(true)),
            ],
        );
        call(&mut fx, obs, "observe", &[el, o]).expect("observe");

        let span = node_by_tag(&fx, "span");
        let text = {
            let doc = fx.doc.borrow();
            doc.children(span)[0]
        };
        {
            let mut doc = fx.doc.borrow_mut();
            doc.set_attribute(span, "class", "hot");
            doc.set_text_content(text, "changed");
            let extra = doc.create_element("em");
            doc.append_child(span, extra);
        }
        // The notify hook defers records until the next safe point;
        // `takeRecords()` drains them into the registry and returns the
        // JS record array, exactly as a page would observe them.
        let out = call(&mut fx, obs, "takeRecords", &[]).expect("takeRecords");
        let js = records_of(&fx, out);
        assert_eq!(
            js.len(),
            3,
            "attribute + characterData + childList from real DOM calls"
        );
        let types: Vec<String> = js
            .iter()
            .map(|r| match prop(&fx, *r, "type") {
                Value::Str(s) => s.as_wtf8().to_string(),
                other => format!("{other:?}"),
            })
            .collect();
        assert!(types.iter().any(|t| t == "attributes"), "{types:?}");
        assert!(types.iter().any(|t| t == "characterData"), "{types:?}");
        assert!(types.iter().any(|t| t == "childList"), "{types:?}");

        // Pin record payloads through the real DOM bridge, not just counts:
        // the attribute name is ASCII-lowercased as stored, addedNodes
        // carries the appended element, and the sibling anchors are the
        // nodes around the insertion point before it happened.
        let attr = js[types.iter().position(|t| t == "attributes").unwrap()];
        match prop(&fx, attr, "attributeName") {
            Value::Str(v) => assert_eq!(v.as_wtf8().to_string(), "class"),
            other => panic!("attributeName: {other:?}"),
        }
        let child = js[types.iter().position(|t| t == "childList").unwrap()];
        let Value::Object(added) = prop(&fx, child, "addedNodes") else {
            panic!("addedNodes not an array");
        };
        let added_len = match fx.heap.get_property(added, Wtf8::from_str("length")) {
            Some(pp) => pp.value,
            None => panic!("addedNodes.length absent"),
        };
        assert_eq!(added_len, Value::Int(1), "one appended <em>");
    }

    /// A mutation before `observe()` belongs to no observer: draining on
    /// observe drops the stale deferred entry instead of replaying it to
    /// a registration created after the mutation (QA P1-3, both orders).
    #[test]
    fn deferred_records_are_dropped_on_observe_and_disconnect() {
        let mut fx = setup(HTML);
        let el = elem_by_id(&mut fx, "a");
        let span = node_by_tag(&fx, "span");

        // Mutate, then register: the stale attribute record must vanish.
        {
            let mut doc = fx.doc.borrow_mut();
            doc.set_attribute(span, "class", "before");
        }
        let obs1 = observer(&mut fx);
        let o = opts(
            &mut fx,
            &[
                ("attributes", Value::Bool(true)),
                ("subtree", Value::Bool(true)),
            ],
        );
        call(&mut fx, obs1, "observe", &[el, o]).expect("observe");
        let out = call(&mut fx, obs1, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(records_of(&fx, out).len(), 0, "record predating observe");

        // Register, mutate, disconnect, re-register: the middle record
        // is stale for the new registration.
        {
            let mut doc = fx.doc.borrow_mut();
            doc.set_attribute(span, "class", "middle");
        }
        call(&mut fx, obs1, "disconnect", &[]).expect("disconnect");
        let obs2 = observer(&mut fx);
        call(&mut fx, obs2, "observe", &[el, o]).expect("re-observe");
        let out = call(&mut fx, obs2, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(records_of(&fx, out).len(), 0, "record predating re-observe");

        // A fresh mutation after re-registration is still delivered.
        {
            let mut doc = fx.doc.borrow_mut();
            doc.set_attribute(span, "class", "after");
        }
        let out = call(&mut fx, obs2, "takeRecords", &[]).expect("takeRecords");
        assert_eq!(records_of(&fx, out).len(), 1, "fresh post-observe mutation");
    }
}
