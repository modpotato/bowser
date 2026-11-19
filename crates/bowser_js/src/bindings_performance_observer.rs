//! `PerformanceObserver` bindings over the User Timing entry stream.
//!
//! This is a file-island: it owns only `window.PerformanceObserver`.
//! `bindings_performance` snapshots each mark/measure and calls
//! [`user_timing_entry_added`] with a heap-free record; this module queues
//! those records per registered observer and delivers them on the shared
//! event-loop timer heap, so no JS allocation happens while the timing
//! host is borrowed.
//!
//! # Scope and divergences
//!
//! * Only `mark` and `measure` entries exist in this engine; a request for
//!   any other `entryType` is silently ignored. `buffered: true` replays
//!   the entries already retained by `performance.getEntries*`.
//! * The callback's first argument is a plain `PerformanceObserverEntryList`
//!   object carrying `getEntries`, `getEntriesByType` and `getEntriesByName`
//!   as own methods. Chrome puts them on a shared prototype; binning that
//!   distinction keeps this island independent of the private error/prototype
//!   intrinsics. Methods themselves behave per spec.
//! * Notifications ride a zero-delay timer rather than the spec's
//!   "performance observer task", so a callback runs after the current
//!   script turn but before later timers. This is the closest reachable
//!   scheduling primitive in `bowser_js`.
//! * `observe()`, `takeRecords()` and `disconnect()` are synchronous and
//!   tag-gated on hidden receiver slots, like the other observer islands.
//!
//! # Wiring
//!
//! Wiring is installed in `bindings.rs`: `install_performance_observer` in
//! `install_web_apis_inner` after `install_performance`,
//! `remove_performance_observer_context` in `remove_context`, and
//! `try_run_performance_observer_task` in `BindingRunner::try_run_task`'s
//! `FireTimer` chain.

use crate::bindings::{ApiError, CTX_KEY, ContextId, JsInvoker, def_native, with_temp_root};
use crate::bindings_performance::{
    PerformanceEntrySnapshot, mint_entry_snapshot, recorded_entries,
};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// Dispatch callback ids start above every other island's base.
pub const FIRST_PERFORMANCE_OBSERVER_CALLBACK_ID: u32 = 0xF600_0000;
const LAST_PERFORMANCE_OBSERVER_CALLBACK_ID: u32 =
    FIRST_PERFORMANCE_OBSERVER_CALLBACK_ID + 0x00FF_FFFF;

/// Hard caps: a page cannot pin unbounded snapshots or observers.
const MAX_OBSERVERS: usize = 256;
const MAX_PENDING_PER_OBSERVER: usize = 1024;
const MAX_ENTRY_TYPES: usize = 16;

const PO_HOLDER_KEY: &str = "\u{0}bowser:performance-observer-holder";
const PO_ID_KEY: &str = "\u{0}bowser:performance-observer:id";
const PO_CB_KEY: &str = "\u{0}bowser:performance-observer:callback";
const PO_TYPES_KEY: &str = "\u{0}bowser:performance-observer:types";
const PO_PENDING_KEY: &str = "\u{0}bowser:performance-observer:pending";
const PO_ENTRIES_KEY: &str = "\u{0}bowser:performance-observer:entries";

/// POD state kept in the host table; no `Gc` handles live here.
struct ObserverState {
    entry_types: Vec<String>,
    pending: Vec<PerformanceEntrySnapshot>,
    callback_id: u32,
    timer: Option<TimerId>,
}

struct PerformanceObserverHost {
    global: Gc<Object>,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    next_obs: u32,
    next_callback: u32,
    observers: std::collections::HashMap<u32, ObserverState>,
}

thread_local! {
    static HOSTS: RefCell<std::collections::HashMap<u32, PerformanceObserverHost>> =
        RefCell::new(std::collections::HashMap::new());
}

fn with_host<T>(ctx: u32, f: impl FnOnce(&mut PerformanceObserverHost) -> T) -> Option<T> {
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        hosts.get_mut(&ctx).map(f)
    })
}

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(value))
}

fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

// ---------------------------------------------------------------------------
// Hidden-slot helpers
// ---------------------------------------------------------------------------

fn ctx_of(heap: &Heap, this: Value) -> Result<(u32, Gc<Object>), NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(
            "PerformanceObserver method called on invalid receiver",
        ));
    };
    let id = match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(i)) if i >= 0 => i as u32,
        _ => {
            return Err(type_error(
                "PerformanceObserver method called on invalid receiver",
            ));
        }
    };
    Ok((id, obj))
}

fn observer_id(heap: &Heap, this: Value) -> Result<(u32, u32, Gc<Object>), NativeError> {
    let (ctx, obj) = ctx_of(heap, this)?;
    let id = match heap
        .get_property(obj, Wtf8::from_str(PO_ID_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(i)) if i >= 0 => i as u32,
        _ => {
            return Err(type_error(
                "PerformanceObserver method called on invalid receiver",
            ));
        }
    };
    Ok((ctx, id, obj))
}

fn object_prop(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<Value> {
    heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value)
}

fn dense_of(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<Gc<Object>> {
    match object_prop(heap, obj, key) {
        Some(Value::Object(o)) if matches!(object_kind(o), ObjectKind::Array) => Some(o),
        _ => None,
    }
}

fn dense_values(heap: &Heap, obj: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(arr) = dense_of(heap, obj, key) else {
        return Vec::new();
    };
    let len = heap.dense_len(arr);
    (0..len).filter_map(|i| heap.dense_get(arr, i)).collect()
}

/// Snapshot the dense side table of an array directly (the holder is
/// itself a dense array, so it has no hidden property key).
fn raw_dense_values(heap: &Heap, arr: Gc<Object>) -> Vec<Value> {
    let len = heap.dense_len(arr);
    (0..len).filter_map(|i| heap.dense_get(arr, i)).collect()
}

/// Read an array-like value from a page object. Page-built arrays expose
/// indexed properties rather than the engine's dense side table, so both
/// shapes are accepted (the Web Locks island hit the same distinction).
fn array_like(heap: &Heap, value: Value) -> Option<Vec<Value>> {
    let Value::Object(obj) = value else {
        return None;
    };
    if !matches!(object_kind(obj), ObjectKind::Array) {
        return None;
    }
    let len = match object_prop(heap, obj, "length") {
        Some(Value::Int(n)) if n >= 0 => n as u64,
        Some(Value::Float(n)) if n >= 0.0 && n.is_finite() => n as u64,
        _ => 0,
    };
    let len = len.min(MAX_ENTRY_TYPES as u64);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        let key = i.to_string();
        if let Some(v) = object_prop(heap, obj, &key) {
            out.push(v);
        }
    }
    Some(out)
}

fn new_dense(heap: &mut Heap) -> Result<Gc<Object>, NativeError> {
    heap.new_dense_array().map_err(|_| NativeError::OutOfMemory)
}

fn rewrite_dense(
    heap: &mut Heap,
    owner: Gc<Object>,
    key: &str,
    values: &[Value],
) -> Result<(), NativeError> {
    let fresh = new_dense(heap)?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for v in values {
            heap.dense_push(fresh, *v)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        def(heap, owner, key, Value::Object(fresh))?;
        Ok::<(), NativeError>(())
    })
}

fn holder_of(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    dense_of(heap, global, PO_HOLDER_KEY)
}

/// Find the canonical wrapper for an observer id by scanning the holder.
fn wrapper_of(heap: &Heap, global: Gc<Object>, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, global)?;
    let len = heap.dense_len(holder);
    for i in 0..len {
        if let Some(Value::Object(obj)) = heap.dense_get(holder, i)
            && matches!(object_prop(heap, obj, PO_ID_KEY), Some(Value::Int(n)) if n >= 0 && n as u32 == id)
        {
            return Some(obj);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Entry lists
// ---------------------------------------------------------------------------

fn mint_entry_list(
    heap: &mut Heap,
    snapshots: &[PerformanceEntrySnapshot],
) -> Result<Value, NativeError> {
    let arr = new_dense(heap)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for snapshot in snapshots {
            let entry = mint_entry_snapshot(heap, snapshot)?;
            heap.dense_push(arr, entry)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    let list = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(list), |heap| {
        def(heap, list, PO_ENTRIES_KEY, Value::Object(arr))?;
        def_native(heap, list, "getEntries", n_list_get_entries)?;
        def_native(heap, list, "getEntriesByType", n_list_get_entries_by_type)?;
        def_native(heap, list, "getEntriesByName", n_list_get_entries_by_name)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(list))
}

fn list_entries(heap: &Heap, this: Value) -> Result<Vec<Value>, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(
            "PerformanceObserverEntryList method called on invalid receiver",
        ));
    };
    Ok(dense_values(heap, obj, PO_ENTRIES_KEY))
}

fn n_list_get_entries(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let entries = list_entries(heap, this)?;
    let arr = new_dense(heap)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for entry in entries {
            heap.dense_push(arr, entry)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

fn n_list_get_entries_by_type(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ty = match args.first() {
        Some(v) => crate::bindings::arg_to_string(heap, *v)?,
        None => String::new(),
    };
    let entries: Vec<Value> = list_entries(heap, this)?
        .into_iter()
        .filter(|entry| {
            if let Value::Object(e) = entry {
                matches!(object_prop(heap, *e, "entryType"), Some(Value::Str(s)) if s.as_wtf8().as_bytes() == ty.as_bytes())
            } else {
                false
            }
        })
        .collect();
    let arr = new_dense(heap)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for entry in entries {
            heap.dense_push(arr, entry)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

fn n_list_get_entries_by_name(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let name = match args.first() {
        Some(v) => crate::bindings::arg_to_string(heap, *v)?,
        None => String::new(),
    };
    let entries: Vec<Value> = list_entries(heap, this)?
        .into_iter()
        .filter(|entry| {
            if let Value::Object(e) = entry {
                matches!(object_prop(heap, *e, "name"), Some(Value::Str(s)) if s.as_wtf8().as_bytes() == name.as_bytes())
            } else {
                false
            }
        })
        .collect();
    let arr = new_dense(heap)?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for entry in entries {
            heap.dense_push(arr, entry)
                .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

// ---------------------------------------------------------------------------
// Notification bridge and task dispatch
// ---------------------------------------------------------------------------

fn arm_in_host(host: &mut PerformanceObserverHost, id: u32) {
    let Some(state) = host.observers.get_mut(&id) else {
        return;
    };
    if state.timer.is_some() {
        return;
    }
    let callback = host.next_callback;
    host.next_callback = if callback >= LAST_PERFORMANCE_OBSERVER_CALLBACK_ID {
        FIRST_PERFORMANCE_OBSERVER_CALLBACK_ID
    } else {
        callback + 1
    };
    let timer = host.event_loop.set_timeout(callback, 0);
    state.callback_id = callback;
    state.timer = Some(timer);
}

fn arm(ctx: u32, id: u32) {
    let _ = with_host(ctx, |host| arm_in_host(host, id));
}

/// Called by `performance.mark`/`measure` once a snapshot is recorded.
/// The caller holds a borrow of the timing host; this function only
/// touches the observer host and clones POD records, never the heap.
pub fn user_timing_entry_added(ctx: ContextId, snapshot: &PerformanceEntrySnapshot) {
    let armed = with_host(ctx.0, |host| {
        let mut armed = Vec::new();
        for (id, state) in host.observers.iter_mut() {
            if !state.entry_types.iter().any(|ty| ty == snapshot.entry_type) {
                continue;
            }
            if state.pending.len() >= MAX_PENDING_PER_OBSERVER {
                state.pending.remove(0);
            }
            state.pending.push(snapshot.clone());
            if state.timer.is_none() {
                armed.push(*id);
            }
        }
        armed
    })
    .unwrap_or_default();
    for id in armed {
        arm(ctx.0, id);
    }
}

/// Consume one owned `FireTimer` task. Returns `false` for a foreign id,
/// letting the embedder's runner offer it to the next module.
pub fn try_run_performance_observer_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    if !(FIRST_PERFORMANCE_OBSERVER_CALLBACK_ID..=LAST_PERFORMANCE_OBSERVER_CALLBACK_ID)
        .contains(&callback)
    {
        return false;
    }
    let found = with_host(ctx.0, |host| {
        let id = host
            .observers
            .iter()
            .find(|(_, state)| state.timer.is_some() && state.callback_id == callback)
            .map(|(id, _)| *id)?;
        host.observers.get_mut(&id)?.timer = None;
        Some((id, host.global, host.invoker.clone()))
    })
    .flatten();
    let Some((id, global, invoker)) = found else {
        return false;
    };
    let Some(wrapper) = wrapper_of(heap, global, id) else {
        return true;
    };
    let cb = object_prop(heap, wrapper, PO_CB_KEY);
    if !cb.is_some_and(is_callable) {
        return true;
    }
    let pending = with_host(ctx.0, |host| {
        host.observers
            .get_mut(&id)
            .map(|state| std::mem::take(&mut state.pending))
    })
    .flatten()
    .unwrap_or_default();
    let Ok(list) = mint_entry_list(heap, &pending) else {
        return true;
    };
    let _ = invoker.borrow().call(
        heap,
        cb.unwrap(),
        Value::Object(wrapper),
        &[list, Value::Object(wrapper)],
    );
    true
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/// `observe(options)`: replaces this observer's type filter; `buffered`
/// replays entries already retained by the timing host.
fn n_observe(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id, _) = observer_id(heap, this)?;
    let Some(options) = args
        .first()
        .copied()
        .filter(|v| matches!(v, Value::Object(_)))
    else {
        return Err(type_error(
            "Failed to execute 'observe' on 'PerformanceObserver': 1 argument required",
        ));
    };
    let Value::Object(options) = options else {
        unreachable!()
    };
    let entry_types_value = object_prop(heap, options, "entryTypes");
    let single_type = object_prop(heap, options, "type");
    let mut entry_types: Vec<String> = Vec::new();
    match (entry_types_value, single_type) {
        (Some(types), None) => {
            let Some(values) = array_like(heap, types) else {
                return Err(type_error("entryTypes must be a sequence of DOMString"));
            };
            for value in values {
                let name = crate::bindings::arg_to_string(heap, value)?;
                // The engine records only User Timing entries; unsupported
                // names are ignored rather than throwing (Chrome parity).
                if (name == "mark" || name == "measure") && !entry_types.contains(&name) {
                    entry_types.push(name.clone());
                }
            }
        }
        (None, Some(ty)) => {
            let name = crate::bindings::arg_to_string(heap, ty)?;
            if name == "mark" || name == "measure" {
                entry_types.push(name.clone());
            }
        }
        (None, None) => {
            return Err(type_error(
                "Failed to execute 'observe' on 'PerformanceObserver': entryTypes or type required",
            ));
        }
        (Some(_), Some(_)) => {
            return Err(type_error(
                "Failed to execute 'observe' on 'PerformanceObserver': entryTypes and type cannot both be provided",
            ));
        }
    }
    if object_prop(heap, options, "buffered").is_some_and(|v| v.is_truthy()) {
        // `buffered` is valid with both the `type` and `entryTypes` forms
        // (Chrome accepts either); replay every retained entry matching the
        // resolved filter, in insertion order.
        let seeded = recorded_entries(ContextId(ctx), None)
            .into_iter()
            .filter(|snapshot| entry_types.iter().any(|t| t == snapshot.entry_type))
            .collect::<Vec<_>>();
        let _ = with_host(ctx, |host| {
            if let Some(state) = host.observers.get_mut(&id) {
                for snapshot in seeded {
                    if state.pending.len() >= MAX_PENDING_PER_OBSERVER {
                        state.pending.remove(0);
                    }
                    state.pending.push(snapshot);
                }
            }
        });
    }
    let _ = with_host(ctx, |host| {
        if let Some(state) = host.observers.get_mut(&id) {
            state.entry_types = entry_types;
        }
    });
    let needs_arm = with_host(ctx, |host| {
        host.observers
            .get(&id)
            .is_some_and(|state| !state.pending.is_empty() && state.timer.is_none())
    })
    .unwrap_or(false);
    if needs_arm {
        arm(ctx, id);
    }
    Ok(Value::Undefined)
}

/// `takeRecords()`: drain pending snapshots synchronously without invoking
/// the callback. Returns a `PerformanceObserverEntryList`.
fn n_take_records(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id, _) = observer_id(heap, this)?;
    let pending = with_host(ctx, |host| {
        host.observers
            .get_mut(&id)
            .map(|state| std::mem::take(&mut state.pending))
    })
    .flatten()
    .unwrap_or_default();
    let list = mint_entry_list(heap, &pending)?;
    // No records remain queued, so an armed delivery has nothing to do.
    let timer = with_host(ctx, |host| {
        let state = host.observers.get_mut(&id)?;
        state.timer.take()
    })
    .flatten();
    if let Some(timer) = timer
        && let Some(host) = HOSTS.with(|h| h.borrow().get(&ctx).map(|h| h.event_loop.clone()))
    {
        host.clear_timeout(timer);
    }
    Ok(list)
}

/// `disconnect()`: drop pending records, cancel delivery, unroot wrapper.
fn n_disconnect(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id, wrapper) = observer_id(heap, this)?;
    let timer = with_host(ctx, |host| {
        host.observers.remove(&id).and_then(|state| state.timer)
    })
    .flatten();
    if let Some(timer) = timer
        && let Some(loop_ref) = HOSTS.with(|h| h.borrow().get(&ctx).map(|h| h.event_loop.clone()))
    {
        loop_ref.clear_timeout(timer);
    }
    if let Some(global) = HOSTS.with(|h| h.borrow().get(&ctx).map(|h| h.global))
        && let Some(holder) = holder_of(heap, global)
    {
        let keep: Vec<Value> = raw_dense_values(heap, holder)
            .into_iter()
            .filter(|v| {
                !matches!(v, Value::Object(o) if *o == wrapper && object_prop(heap, *o, PO_ID_KEY) == Some(Value::Int(id as i32)))
            })
            .collect();
        // The holder is itself the dense array: overwrite the property that
        // roots it on the global, not an empty-named property *on* the array
        // (an empty index never addresses dense storage; see `dense_index_key`).
        // `holder_of` re-reads this property from the global on every call.
        let _ = rewrite_dense(heap, global, PO_HOLDER_KEY, &keep);
    }
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Constructor and lifecycle
// ---------------------------------------------------------------------------

/// `new PerformanceObserver(callback)`. The prototype and realm are
/// resolved from `new.target` when constructed by the VM, with the
/// installed constructor on the global as the direct-native fallback
/// (the `ResizeObserver` precedent).
fn n_performance_observer_ctor(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str(CTX_KEY))
        && let Value::Int(i) = p.value
    {
        i as u32
    } else {
        match this {
            Value::Object(o) => heap
                .get_property(o, Wtf8::from_str(CTX_KEY))
                .and_then(|p| match p.value {
                    Value::Int(i) if i >= 0 => Some(i as u32),
                    _ => None,
                }),
            _ => None,
        }
        .ok_or_else(|| type_error("PerformanceObserver: no context"))?
    };
    let cb = args.first().copied().unwrap_or(Value::Undefined);
    if !is_callable(cb) {
        return Err(type_error(
            "Failed to construct 'PerformanceObserver': parameter 1 is not of type 'Function'",
        ));
    }
    let (id, global) = with_host(ctx, |host| {
        if host.observers.len() >= MAX_OBSERVERS {
            return None;
        }
        host.next_obs = host.next_obs.wrapping_add(1);
        if host.next_obs == 0 {
            host.next_obs = 1;
        }
        Some((host.next_obs, host.global))
    })
    .flatten()
    .ok_or_else(|| type_error("PerformanceObserver: too many observers in this context"))?;

    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        let proto = if let Some(Value::Object(ctor)) = crate::vm::active_new_target() {
            heap.get_property(ctor, Wtf8::from_str("prototype"))
                .map(|p| p.value)
        } else {
            None
        };
        match proto {
            Some(v @ Value::Object(_)) => heap.set_prototype(obj, v),
            _ => {
                if let Some(Value::Object(ctor)) = object_prop(heap, global, "PerformanceObserver")
                    && let Some(pp) = object_prop(heap, ctor, "prototype")
                    && matches!(pp, Value::Object(_))
                {
                    heap.set_prototype(obj, pp);
                }
            }
        }
        def(heap, obj, CTX_KEY, Value::Int(ctx as i32))?;
        def(heap, obj, PO_ID_KEY, Value::Int(id as i32))?;
        def(heap, obj, PO_CB_KEY, cb)?;
        let entries = new_dense(heap)?;
        def(heap, obj, PO_TYPES_KEY, Value::Object(entries))?;
        let pending = new_dense(heap)?;
        def(heap, obj, PO_PENDING_KEY, Value::Object(pending))?;
        let holder = holder_of(heap, global).ok_or(NativeError::OutOfMemory)?;
        heap.dense_push(holder, Value::Object(obj))
            .map_err(|_| NativeError::OutOfMemory)?;
        let _ = with_host(ctx, |host| {
            host.observers.insert(
                id,
                ObserverState {
                    callback_id: 0,
                    timer: None,
                    entry_types: Vec::new(),
                    pending: Vec::new(),
                },
            );
        });
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

/// Install `window.PerformanceObserver` on a page global.
pub fn install_performance_observer(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    let holder = new_dense(heap).map_err(|_| ApiError::OutOfMemory)?;
    def(heap, global, PO_HOLDER_KEY, Value::Object(holder))?;
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(
        n_performance_observer_ctor,
    )))?;
    heap.mark_native_constructor(n_performance_observer_ctor);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .map_err(|_| NativeError::OutOfMemory)?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def_native(heap, proto, "observe", n_observe)?;
            def_native(heap, proto, "disconnect", n_disconnect)?;
            def_native(heap, proto, "takeRecords", n_take_records)?;
            def(heap, proto, "constructor", Value::Object(ctor))?;
            Ok::<(), NativeError>(())
        })?;
        def(heap, ctor, "prototype", Value::Object(proto))?;
        let supported = new_dense(heap)?;
        let mark = Value::Str(heap.alloc_str("mark")?);
        let measure = Value::Str(heap.alloc_str("measure")?);
        heap.dense_push(supported, mark)?;
        heap.dense_push(supported, measure)?;
        def(heap, ctor, "supportedEntryTypes", Value::Object(supported))?;
        def(heap, ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, global, "PerformanceObserver", Value::Object(ctor))?;
        Ok::<(), NativeError>(())
    })
    .map_err(|_| ApiError::OutOfMemory)?;
    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            PerformanceObserverHost {
                event_loop,
                invoker,
                global,
                next_obs: 0,
                next_callback: FIRST_PERFORMANCE_OBSERVER_CALLBACK_ID,
                observers: HashMap::new(),
            },
        );
    });
    Ok(())
}

/// Tear down one context: cancel every armed task, drop wrapper roots and
/// forget the host. Called from `bindings::remove_context`.
pub fn remove_performance_observer_context(ctx: ContextId) {
    if let Some(host) = HOSTS.with(|h| h.borrow_mut().remove(&ctx.0)) {
        for state in host.observers.into_values() {
            if let Some(timer) = state.timer {
                host.event_loop.clear_timeout(timer);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    const CTX: u32 = 1970;
    use crate::bindings::InvokeError;
    use crate::bindings_performance::{install_performance, remove_performance_context};
    use crate::builtin_object_array::call_function;
    use crate::event_loop::TaskRunner;

    /// Native function object wrapper for tests.
    fn native_object(heap: &mut Heap, name: &str, f: crate::value::NativeFn) -> Gc<Object> {
        crate::builtin_string_number::new_native_function(heap, name, f, 0).unwrap()
    }

    /// Invoker that records calls and executes ordinary natives directly.
    #[derive(Default)]
    struct RecordingInvoker;

    thread_local! {
        static INVOKED: RefCell<Vec<(Value, Value, Vec<Value>)>> = const { RefCell::new(Vec::new()) };
    }

    impl JsInvoker for RecordingInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            INVOKED.with(|v| v.borrow_mut().push((func, this, args.to_vec())));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = heap.get(o).kind
            {
                return f(heap, this, args).map_err(|e| InvokeError(format!("{e:?}")));
            }
            Ok(Value::Undefined)
        }
    }

    /// Install the observer surface and a native callback object. The caller
    /// passes the callback explicitly so tests can inspect recorded calls.
    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(CTX as i32)))
            .unwrap();
        let perf = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(perf, CTX_KEY, Property::data(Value::Int(CTX as i32)))
            .unwrap();
        heap.define_property_str(global, "performance", Property::data(Value::Object(perf)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(RecordingInvoker));
        let event_loop = Rc::new(EventLoop::new());
        install_performance(&mut heap, global, ContextId(CTX)).unwrap();
        install_performance_observer(
            &mut heap,
            global,
            ContextId(CTX),
            event_loop.clone(),
            invoker,
        )
        .unwrap();
        Fx {
            heap,
            global,
            ctx: ContextId(CTX),
            event_loop,
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_performance_context(self.ctx);
            remove_performance_observer_context(self.ctx);
        }
    }

    // Native callback: records its arguments in a thread-local slot.
    thread_local! {
        static CALLS: RefCell<Vec<(Value, Vec<Value>)>> = const { RefCell::new(Vec::new()) };
    }

    fn recording_callback(heap: &mut Heap) -> Value {
        let f = native_object(heap, "observerCallback", |_heap, _this, args| {
            CALLS.with(|c| c.borrow_mut().push((args[0], args.to_vec())));
            Ok(Value::Undefined)
        });
        Value::Object(f)
    }

    fn take_calls() -> Vec<(Value, Vec<Value>)> {
        CALLS.with(|c| std::mem::take(&mut *c.borrow_mut()))
    }

    /// Call a method by name on a JS object, coercing errors into test panics.
    fn invoke(fx: &mut Fx, obj: Gc<Object>, name: &str, args: &[Value]) -> Value {
        let callee = fn_named(fx, obj, name);
        call_function(&mut fx.heap, callee, Value::Object(obj), args).unwrap()
    }

    fn ctor(fx: &Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("PerformanceObserver"))
            .unwrap()
            .value
    }

    /// Construct via the native ctor directly (the VM's `new` protocol hands
    /// natives `this = undefined`; the ctor mints its own instance).
    fn make_observer(fx: &mut Fx, callback: Value) -> Gc<Object> {
        let ctor = ctor(fx);
        let inst =
            call_function(&mut fx.heap, ctor, Value::Object(fx.global), &[callback]).unwrap();
        let Value::Object(obj) = inst else {
            panic!("observer ctor did not mint an object");
        };
        let Value::Object(ctor_obj) = ctor else {
            unreachable!()
        };
        let proto = fx
            .heap
            .get_property(ctor_obj, Wtf8::from_str("prototype"))
            .unwrap()
            .value;
        if let Value::Object(_) = proto {
            fx.heap.set_prototype(obj, proto);
        }
        obj
    }

    fn add_entry(fx: &mut Fx, name: &str) {
        // A native `performance.mark` call writes the timing host and notifies
        // the observer bridge exactly as page script would.
        let perf = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("performance"))
            .unwrap()
            .value;
        let Value::Object(perf) = perf else {
            panic!("no performance instance");
        };
        let value = str_val(fx, name);
        let _ = invoke(fx, perf, "mark", &[value]);
    }

    fn str_val(fx: &mut Fx, s: &str) -> Value {
        Value::Str(fx.heap.alloc_str(s).unwrap())
    }

    fn num_field(fx: &Fx, obj: Value, name: &str) -> f64 {
        let Value::Object(o) = obj else {
            panic!("not an object");
        };
        match fx.heap.get_property(o, Wtf8::from_str(name)).unwrap().value {
            Value::Float(v) => v,
            Value::Int(v) => v as f64,
            other => panic!("{name} was {other:?}"),
        }
    }

    #[test]
    fn surface_is_installed_once_with_supported_types() {
        let mut fx = setup();
        let ctor = ctor(&fx);
        assert!(matches!(ctor, Value::Object(_)));
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        let Value::Object(proto) = fx.heap.get(obs).prototype else {
            panic!("observer has no prototype")
        };
        for name in ["observe", "disconnect", "takeRecords"] {
            assert!(
                fx.heap.get_property(proto, Wtf8::from_str(name)).is_some(),
                "{name} missing from prototype"
            );
        }
        let supported = fx
            .heap
            .get_property(ctor_object(&fx), Wtf8::from_str("supportedEntryTypes"))
            .unwrap()
            .value;
        let Value::Object(arr) = supported else {
            panic!("supportedEntryTypes is not an array");
        };
        assert!(fx.heap.get_property(arr, Wtf8::from_str("0")).is_some());
    }

    fn ctor_object(fx: &Fx) -> Gc<Object> {
        let Value::Object(o) = ctor(fx) else {
            unreachable!()
        };
        o
    }

    #[test]
    fn observe_requires_options_and_rejects_conflicting_types() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        let observe_fn = fn_named(&fx, obs, "observe");
        let missing = call_function(&mut fx.heap, observe_fn, Value::Object(obs), &[]);
        assert!(missing.is_err(), "observe() with no options must throw");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let entry_types = array_of(&mut fx, &["mark", "measure"]);
        fx.heap
            .define_property_str(opts, "entryTypes", Property::data(entry_types))
            .unwrap();
        let type_value = str_val(&mut fx, "mark");
        fx.heap
            .define_property_str(opts, "type", Property::data(type_value))
            .unwrap();
        let observe_fn = fn_named(&fx, obs, "observe");
        let conflict = call_function(
            &mut fx.heap,
            observe_fn,
            Value::Object(obs),
            &[Value::Object(opts)],
        );
        assert!(conflict.is_err(), "entryTypes + type must throw");
    }

    fn fn_named(fx: &Fx, obj: Gc<Object>, name: &str) -> Value {
        let key = Wtf8::from_str(name);
        if let Some(p) = fx.heap.get_property(obj, key) {
            return p.value;
        }
        let mut proto = fx.heap.get(obj).prototype;
        for _ in 0..16 {
            let Value::Object(p) = proto else {
                break;
            };
            if let Some(found) = fx.heap.get_property(p, key) {
                return found.value;
            }
            proto = fx.heap.get(p).prototype;
        }
        panic!("{name} missing from object and prototype chain")
    }

    fn array_of(fx: &mut Fx, items: &[&str]) -> Value {
        let arr = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Array))
            .unwrap();
        fx.heap
            .define_property_str(
                arr,
                "length",
                Property::data(Value::Int(items.len() as i32)),
            )
            .unwrap();
        for (i, item) in items.iter().enumerate() {
            let value = Value::Str(fx.heap.alloc_str(item).unwrap());
            fx.heap
                .define_property_str(arr, &i.to_string(), Property::data(value))
                .unwrap();
        }
        Value::Object(arr)
    }
    /// Minimal runner that only recognizes this module's timer tasks. The
    /// event loop asserts a task was consumed by a runner; a `false` from the
    /// observer hook leaves the task for the embedder's main runner.
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_performance_observer_task(self.heap, self.ctx, &task);
        }
    }

    fn pump(fx: &mut Fx, max_tasks: usize) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        let _ = fx.event_loop.run_with_task_budget(&mut runner, max_tasks);
    }

    fn observe(fx: &mut Fx, obs: Gc<Object>, types: &[&str]) {
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let arr = array_of(fx, types);
        fx.heap
            .define_property_str(opts, "entryTypes", Property::data(arr))
            .unwrap();
        invoke(fx, obs, "observe", &[Value::Object(opts)]);
    }

    #[test]
    fn mark_delivers_one_entry_to_the_callback() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        observe(&mut fx, obs, &["mark"]);
        let _ = take_calls();
        add_entry(&mut fx, "first");
        assert!(take_calls().is_empty(), "delivery is asynchronous");
        pump(&mut fx, 8);
        let calls = take_calls();
        assert_eq!(calls.len(), 1, "one callback invocation per batch");
        assert_eq!(calls[0].1.len(), 2, "callback receives (list, observer)");
        let list = match calls[0].1[0] {
            Value::Object(o) => o,
            other => panic!("list was {other:?}"),
        };
        let entries = list_entries(&mut fx, list);
        assert_eq!(entries.len(), 1);
        let entry = entries[0];
        assert_eq!(
            fx.heap
                .get_property(value_object(entry), Wtf8::from_str("name"))
                .unwrap()
                .value,
            Value::Str(fx.heap.alloc_str("first").unwrap())
        );
        assert_eq!(num_field(&fx, entry, "duration"), 0.0);
    }

    fn value_object(v: Value) -> Gc<Object> {
        match v {
            Value::Object(o) => o,
            other => panic!("expected object, got {other:?}"),
        }
    }

    /// The delivery argument is a `PerformanceObserverEntryList`; its entries
    /// are exposed through `getEntries()` rather than as indexed properties.
    fn list_entries(fx: &mut Fx, list: Gc<Object>) -> Vec<Value> {
        let get = fn_named(fx, list, "getEntries");
        let raw = call_function(&mut fx.heap, get, Value::Object(list), &[]).unwrap();
        array_like(&fx.heap, raw).expect("getEntries() must return an array-like")
    }

    #[test]
    fn batched_marks_reach_the_callback_in_one_delivery() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        observe(&mut fx, obs, &["mark"]);
        let _ = take_calls();
        add_entry(&mut fx, "a");
        add_entry(&mut fx, "b");
        pump(&mut fx, 8);
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        let list = value_object(calls[0].1[0]);
        assert_eq!(list_entries(&mut fx, list).len(), 2);
    }

    #[test]
    fn disconnect_cancels_pending_delivery_and_removes_the_observer() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        observe(&mut fx, obs, &["mark"]);
        let _ = take_calls();
        add_entry(&mut fx, "before");
        invoke(&mut fx, obs, "disconnect", &[]);
        pump(&mut fx, 8);
        assert!(take_calls().is_empty(), "disconnect drops queued records");
        add_entry(&mut fx, "after");
        pump(&mut fx, 8);
        assert!(
            take_calls().is_empty(),
            "disconnected observer stays silent"
        );
    }

    #[test]
    fn take_records_drains_without_invoking_the_callback() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        observe(&mut fx, obs, &["mark"]);
        let _ = take_calls();
        add_entry(&mut fx, "captured");
        let records = invoke(&mut fx, obs, "takeRecords", &[]);
        let records = value_object(records);
        assert_eq!(list_entries(&mut fx, records).len(), 1);
        pump(&mut fx, 8);
        assert!(take_calls().is_empty(), "drained timer must be cancelled");
    }

    #[test]
    fn buffered_option_replays_entries_recorded_before_observe() {
        let mut fx = setup();
        add_entry(&mut fx, "earlier");
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let arr = array_of(&mut fx, &["mark"]);
        fx.heap
            .define_property_str(opts, "entryTypes", Property::data(arr))
            .unwrap();
        fx.heap
            .define_property_str(opts, "buffered", Property::data(Value::Bool(true)))
            .unwrap();
        invoke(&mut fx, obs, "observe", &[Value::Object(opts)]);
        let _ = take_calls();
        pump(&mut fx, 8);
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(list_entries(&mut fx, value_object(calls[0].1[0])).len(), 1);
    }

    #[test]
    fn observers_filter_by_entry_type_independently() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let marks = make_observer(&mut fx, cb);
        let measures = make_observer(&mut fx, cb);
        observe(&mut fx, marks, &["mark"]);
        observe(&mut fx, measures, &["measure"]);
        let _ = take_calls();
        add_entry(&mut fx, "only-mark");
        pump(&mut fx, 8);
        assert_eq!(take_calls().len(), 1, "measure observer must not fire");
    }

    #[test]
    fn foreign_receiver_methods_throw_type_error() {
        let mut fx = setup();
        let cb = recording_callback(&mut fx.heap);
        let obs = make_observer(&mut fx, cb);
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let observe_fn = fn_named(&fx, obs, "observe");
        let opts = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let arr = array_of(&mut fx, &["mark"]);
        fx.heap
            .define_property_str(opts, "entryTypes", Property::data(arr))
            .unwrap();
        assert!(
            call_function(
                &mut fx.heap,
                observe_fn,
                Value::Object(foreign),
                &[Value::Object(opts)]
            )
            .is_err()
        );
    }

    #[test]
    fn non_callable_callback_fails_closed() {
        let mut fx = setup();
        let ctor = ctor(&fx);
        let err = call_function(
            &mut fx.heap,
            ctor,
            Value::Object(fx.global),
            &[Value::Int(42)],
        );
        assert!(err.is_err(), "non-callable callback must be rejected");
    }

    #[test]
    fn throwing_callback_does_not_block_other_observers() {
        let mut fx = setup();
        let good = recording_callback(&mut fx.heap);
        let bad = native_object(&mut fx.heap, "throwingCallback", |_h, _t, _a| {
            Err(NativeError::TypeError("callback threw".into()))
        });
        let bad_obs = make_observer(&mut fx, Value::Object(bad));
        let good_obs = make_observer(&mut fx, good);
        observe(&mut fx, bad_obs, &["mark"]);
        observe(&mut fx, good_obs, &["mark"]);
        let _ = take_calls();
        add_entry(&mut fx, "still-delivered");
        pump(&mut fx, 12);
        assert_eq!(take_calls().len(), 1, "second observer still delivered");
    }

    #[test]
    fn foreign_task_is_not_consumed() {
        let mut fx = setup();
        let foreign = Task::Script {
            source: "1 + 1".to_string(),
        };
        assert!(!try_run_performance_observer_task(
            &mut fx.heap,
            fx.ctx,
            &foreign
        ));
    }

    #[test]
    fn page_install_delivers_user_timing_entries_to_page_callbacks() {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = vm
            .install_page_web_apis(doc.clone(), base, "Test/1.0")
            .expect("install page web apis");
        let source = r#"globalThis.log = [];
globalThis.po = new PerformanceObserver(function (list) {
  log.push(list.getEntries()[0].name);
});
po.observe({ type: "mark" });
performance.mark("page-mark");
typeof PerformanceObserver"#;
        assert_eq!(
            vm.eval(source).expect("page script"),
            Value::Str(vm.heap_mut().alloc_str("function").unwrap())
        );
        crate::bindings::pump_page_event_loop(&mut vm, ctx);
        assert_eq!(
            vm.eval("log.join('|')").expect("read log"),
            Value::Str(vm.heap_mut().alloc_str("page-mark").unwrap())
        );
    }
}
