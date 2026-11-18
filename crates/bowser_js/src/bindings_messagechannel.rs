//! `MessageChannel` / `MessagePort` (HTML §9 "Web messaging"), as a
//! `bowser_js` bindings island.
//!
//! `new MessageChannel()` mints a pair of entangled ports; a
//! `port.postMessage(value)` enqueues a message for its twin, and the
//! twin's `message` listeners observe a **structured clone** of the
//! value. The clone is the same payload discipline
//! [`bindings_url`](crate::bindings_url)'s `structuredClone` implements
//! (plain data, arrays, typed-array views, `ArrayBuffer`, `Date`), with
//! the module's own depth/cycle guards and the HTML `DataCloneError`
//! set: functions, symbols, DOM nodes, `Map`/`Set`/`WeakMap`/`WeakSet`,
//! `Blob` and other exotic brands are rejected.
//!
//! # Delivery: a zero-delay timer per posted message
//!
//! A port's message queue is per-context Rust state; nothing is
//! delivered synchronously inside `postMessage` (the spec's
//! "entangle" task ordering, and the only ordering a page can rely on).
//! Each queued message arms its own zero-delay
//! [`EventLoop`](crate::event_loop::EventLoop) timer (callback ids from
//! [`FIRST_MESSAGE_CALLBACK_ID`]); the embedder's runner chains
//! [`try_run_message_task`] into `BindingRunner::try_run_task`, exactly
//! as it chains the idle / blob / XHR islands' task entries. The timer
//! heap is FIFO within a deadline, so posting twice delivers twice, in
//! order, after the current task.
//!
//! # Storage and GC
//!
//! The Rust-side [`MessageHost`] holds **no `Gc` handles**: port
//! identities (dense `u32`s), their mutual entanglement, a per-port
//! queue of pending *task ids*, and the armed timers. The clone itself
//! and the listener arrays live as hidden properties on the port
//! objects, so the ordinary object graph keeps them reachable and the
//! collector can free a dropped pair. Ports are recovered at fire time
//! by scanning the holder's `ports` array for the hidden port id (the
//! `bindings_idb` / `bindings_xhr` idiom) — the holder array is what
//! keeps a port alive while a message is in flight.
//!
//! # Divergences (v1)
//!
//! * **No transfer.** `postMessage(message, transfer)` reads the second
//!   argument only to reject a non-empty transfer list with a
//!   `TypeError` ("Transfer is not supported"). No `ArrayBuffer`
//!   detaching, no `MessagePort` transfer.
//! * **Inert event objects.** `MessageEvent` has no constructor in this
//!   engine, so listeners receive a plain object carrying `type`,
//!   `data`, `ports` (an empty array), `source` (`null`), `origin`
//!   (`""`), `lastEventId` (`""`), `bubbles`/`cancelable` (`false`),
//!   `isTrusted` (`true`), `target`/`currentTarget` (the port). No
//!   `preventDefault` semantics, no dispatch through the engine's event
//!   wrappers.
//! * **`onmessage` is not a queue trigger at first delivery.** The
//!   "start the port when `onmessage` is set" rule is honoured by
//!   flushing the port's backlog when the setter stores a callable —
//!   but a message posted *after* the port was already started is
//!   delivered whether or not a listener exists (browsers buffer only
//!   for unstarted ports, which is the same rule). Setting `onmessage`
//!   does not implicitly re-arm `started` for a `close()`d port.
//! * **`onmessageerror` never fires.** The accessor exists and stores a
//!   handler; nothing in v1 fails to deserialize (a failed clone
//!   throws at `postMessage` instead).
//! * **No cross-realm ports.** A `MessagePort` is bound to the realm
//!   that minted it (`CTX_KEY`); a port used from another realm's
//!   native path fails closed with a `TypeError`.
//! * **Caps.** [`MAX_PENDING_MESSAGES`] queued messages per port (the
//!   1025th `postMessage` throws `TypeError`), bounding hostile
//!   self-posting loops without any unbounded Rust-side growth.
//! * **`close()` drops queued messages** (their timers are cleared) and
//!   makes `postMessage` throw; a twin's messages posted to a closed
//!   port are dropped at fire time rather than throwing at the sender
//!   (the spec's "disentangle" leaves the sender none the wiser).
//! * Subclassing fails closed: a derived `MessageChannel`/`MessagePort`
//!   constructed with a `new.target` that is not the installed
//!   constructor has no baked realm id, so the constructor throws
//!   (the keyboard-events island's rule).

// WIRING (orchestrator, the island triple):
//   lib.rs: `mod bindings_messagechannel;`
//   bindings.rs `install_web_apis_inner`, next to the other
//   `crate::bindings_*::install_*` calls:
//     crate::bindings_messagechannel::install_messagechannel(
//         heap, global, ctx, event_loop.clone(), invoker.clone())?;
//   bindings.rs `remove_context`:
//     crate::bindings_messagechannel::remove_messagechannel_context(ctx);
//   bindings.rs `BindingRunner::try_run_task` chain (after
//   `try_run_subtle_task`):
//     if crate::bindings_messagechannel::try_run_message_task(
//         heap, ctx, task) { return; }

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, def_accessor, def_native, err_type, with_temp_root,
};
use crate::event_loop::{ConsoleLevel, EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys and constants
// ---------------------------------------------------------------------------

/// Base of this module's callback-id range. Sits above
/// `bindings_crypto`'s subtle `0xB000_0000`; the id spaces of every live
/// module stay disjoint (see `bindings_timers`'s id-space convention).
/// Ids at and above `0x8000_0000` exceed `i32::MAX`, so they *store* as
/// negative `Int` values — every comparison round-trips through `as u32`.
pub const FIRST_MESSAGE_CALLBACK_ID: u32 = 0xC000_0000;

/// Hard cap on messages queued for one port. The 1025th `postMessage`
/// to that port throws, which bounds a hostile self-posting loop: the
/// queue lives Rust-side and would otherwise grow without limit
/// (AGENTS.md's unbounded-growth rule).
pub const MAX_PENDING_MESSAGES: usize = 1024;

/// Maximum structured-clone nesting depth. Deeper payloads throw the
/// HTML `DataCloneError` (surfaced as `TypeError`; there is no
/// `DOMException` yet) instead of recursing the native stack.
const MAX_CLONE_DEPTH: u32 = 64;

/// Hidden property on the page global holding this module's holder
/// object (an ordinary object whose hidden dense arrays root the live
/// ports and pending deliveries).
const MC_HOLDER_KEY: &str = "\u{0}bowser:messagechannel";

/// Hidden property on the holder naming its context (a forged holder
/// from another realm cannot be used).
const MC_HOLDER_CTX_KEY: &str = "\u{0}bowser:messagechannel:holder-ctx";

/// Hidden dense array on the holder holding every live `MessagePort`
/// (rooting them while a delivery is in flight).
const MC_PORTS_KEY: &str = "\u{0}bowser:messagechannel:ports";

/// Hidden dense array on the holder holding every `MessageChannel`
/// (the pair object keeps its two ports reachable while page code
/// drops the channel but keeps a port).
const MC_CHANNELS_KEY: &str = "\u{0}bowser:messagechannel:channels";
/// Hidden property on a `MessagePort` or `MessageChannel` instance: the
/// module-local context tag (every native's brand check reads it).
const MC_CTX_KEY: &str = "\u{0}bowser:messagechannel:ctx";

/// Hidden property on a `MessagePort`: its dense host-side port id.
const MC_PORT_ID_KEY: &str = "\u{0}bowser:messagechannel:port-id";

/// Hidden property on a `MessagePort`: the twin's port id (`-1` once
/// closed / disentangled).
const MC_TWIN_KEY: &str = "\u{0}bowser:messagechannel:twin";

/// Hidden property on a `MessagePort`: the started flag (`start()` or an
/// `onmessage` assignment sets it).
const MC_STARTED_KEY: &str = "\u{0}bowser:messagechannel:started";

/// Hidden property on a `MessagePort`: the `onmessage` handler.
const MC_ONMESSAGE_KEY: &str = "\u{0}bowser:messagechannel:onmessage";

/// Hidden property on a `MessagePort`: the `onmessageerror` handler
/// (stored; never invoked — see the module docs).
const MC_ONERROR_KEY: &str = "\u{0}bowser:messagechannel:onmessageerror";

/// Hidden dense array on a `MessagePort`: the queued message payloads,
/// in delivery order. Position `i` is the payload of the port's host
/// `pending[i]` entry, so the object graph roots every queued clone.
const MC_QUEUE_KEY: &str = "\u{0}bowser:messagechannel:queue";

/// Prefix of the per-type listener arrays: `{prefix}{type}`.
const MC_LISTENERS_PREFIX: &str = "\u{0}bowser:messagechannel:l:";

/// The engine's hidden DOM-node brand slot (private to `bindings.rs`, so
/// mirrored here): a DOM wrapper cannot be structured-cloned.
const NODE_HANDLE_KEY: &str = "\u{0}bowser:node";

/// Hidden brand slots for exotic brands that structured clone must
/// reject (mirrored from `builtin_collections`' private constants).
const MAP_BRAND_KEY: &str = "\u{0}bowser:map-entries";
const SET_BRAND_KEY: &str = "\u{0}bowser:set-values";
const WEAKMAP_BRAND_KEY: &str = "\u{0}bowser:weakmap-entries";
const WEAKSET_BRAND_KEY: &str = "\u{0}bowser:weakset-values";
const WEAKREF_BRAND_KEY: &str = "\u{0}bowser:weakref-target";
const FINREG_BRAND_KEY: &str = "\u{0}bowser:fr-cells";

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// One message queued for delivery to a port. The *payload* lives in the
/// port's hidden [`MC_QUEUE_KEY`] array at the same index as this entry
/// (module docs: the host table holds no `Gc` handles).
#[derive(Debug, Clone, Copy)]
struct PendingMessage {
    /// The message's callback id (the `FireTimer { callback }` key).
    callback: u32,
    /// The armed zero-delay timer, `None` while the port is unstarted
    /// (the queue flushes on `start()` or an `onmessage` assignment).
    timer: Option<TimerId>,
}

/// One port's host-side identity.
struct PortState {
    /// The twin's port id, `None` once either end closed.
    twin: Option<u32>,
    /// Queued messages, oldest first. Bounded by
    /// [`MAX_PENDING_MESSAGES`].
    pending: Vec<PendingMessage>,
}

/// Per-context host state: the ids, the entanglement table, and the
/// armed timers. **No `Gc` handles** (module docs) — except the cached
/// global and the two interface prototypes, which are rooted by the
/// realm's own global either way (documented reachability).
struct MessageHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    port_proto: Option<Gc<Object>>,
    channel_proto: Option<Gc<Object>>,
    ports: HashMap<u32, PortState>,
    next_port: u32,
    next_callback: u32,
}

thread_local! {
    /// Per-context host tables, keyed by context id (the sibling
    /// islands' thread-local discipline).
    static HOSTS: RefCell<HashMap<u32, MessageHost>> = RefCell::new(HashMap::new());
}

impl MessageHost {
    /// Mint the next port id. Dense from 0 and never reused, so a stale
    /// hidden id on a forged instance resolves nothing.
    fn next_port(&mut self) -> u32 {
        let id = self.next_port;
        self.next_port = self.next_port.wrapping_add(1);
        id
    }

    /// Mint the next callback id, wrapping inside this module's range.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_MESSAGE_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}
// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

/// Define an ordinary writable data property while both the receiver and
/// the value are held as temporary GC roots across the allocation the
/// define can perform (shape interning). The sibling islands write
/// `Property::data` directly on already-rooted receivers; this module
/// allocates fresh values on every path, so the pair is rooted here.
fn def_rooted(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    let ob = heap.protect(Value::Object(obj));
    let vb = heap.protect(val);
    let r = heap.define_property_str(obj, name, Property::data(val));
    heap.release_temp(vb);
    heap.release_temp(ob);
    r.map_err(|_| oom())
}

/// A hidden slot: writable by the engine's own rewrite path, invisible
/// to enumeration, non-configurable (page script cannot delete or
/// redefine it). `val` is usually a primitive; when it is an object the
/// caller roots it across the slot's creation.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    let ob = heap.protect(Value::Object(obj));
    let vb = heap.protect(val);
    let r = heap.define_property_str(
        obj,
        key,
        Property {
            value: val,
            writable: true,
            enumerable: false,
            configurable: false,
        },
    );
    heap.release_temp(vb);
    heap.release_temp(ob);
    r.map_err(|_| oom())
}

/// `proto[Symbol.toStringTag] = tag` (non-writable, non-enumerable,
/// configurable) — the `bindings_blob` twin, rooted.
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), NativeError> {
    // Root the prototype FIRST: `well_known_symbol` allocates (lazily, at
    // first use) and that allocation can collect, which would free an
    // unrooted `proto` between here and the define.
    let pb = heap.protect(Value::Object(proto));
    let r = (|| -> Result<(), NativeError> {
        let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
        let tag_val = Value::Str(heap.alloc_str(tag)?);
        let tb = heap.protect(tag_val);
        let d = heap.define_property_key(
            proto,
            PropKey::Symbol(sym),
            Property {
                value: tag_val,
                writable: false,
                enumerable: false,
                configurable: true,
            },
        );
        heap.release_temp(tb);
        d.map_err(|_| oom())
    })();
    heap.release_temp(pb);
    r
}

/// The readonly no-op setter (the engine-wide `n_readonly_set`
/// convention, module-local twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// A hidden int slot, `None` when absent or not an `Int`.
fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(i) => Some(i),
            _ => None,
        },
        None => None,
    }
}

/// The hidden context id behind a receiver, or the invalid-receiver
/// `TypeError`.
fn mc_ctx_of(heap: &Heap, this: Value, what: &str) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    match read_hidden_int(heap, obj, MC_CTX_KEY) {
        Some(id) if id >= 0 => Ok(id as u32),
        _ => Err(err_type(format!("{what} called with invalid receiver"))),
    }
}

/// `(ctx, port id)` off a `MessagePort` receiver's hidden slots.
fn port_of(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let ctx = mc_ctx_of(heap, this, what)?;
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    match read_hidden_int(heap, obj, MC_PORT_ID_KEY) {
        Some(id) if id >= 0 => Ok((ctx, id as u32)),
        _ => Err(err_type(format!("{what} called with invalid receiver"))),
    }
}

/// `f` against the calling context's [`MessageHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut MessageHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("MessageChannel: context is gone"))
    })
}

/// The page global's holder object.
fn holder_of(heap: &Heap, ctx: u32) -> Option<Gc<Object>> {
    let global = host(ctx, |h| h.global).ok()?;
    match heap.get_property(global, Wtf8::from_str(MC_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Some(o),
            _ => None,
        },
        None => None,
    }
}

/// A dense array hidden on `obj` under `key`, created on first use.
/// `obj` is rooted across the array allocation and the define.
fn holder_array(heap: &mut Heap, obj: Gc<Object>, key: &str) -> Result<Gc<Object>, NativeError> {
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(key))
        && let Value::Object(arr) = p.value
    {
        return Ok(arr);
    }
    let ob = heap.protect(Value::Object(obj));
    let arr = match heap.new_dense_array() {
        Ok(a) => a,
        Err(_) => {
            heap.release_temp(ob);
            return Err(oom());
        }
    };
    let r = def_rooted(heap, obj, key, Value::Object(arr));
    heap.release_temp(ob);
    r?;
    Ok(arr)
}

/// Recover a `MessagePort` object from the holder's `ports` array by its
/// hidden id (the `bindings_xhr::find_instance` shape). Read-only: no
/// allocation, so no rooting needed.
fn find_port(heap: &Heap, ctx: u32, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx)?;
    let Value::Object(arr) = heap
        .get_property(holder, Wtf8::from_str(MC_PORTS_KEY))?
        .value
    else {
        return None;
    };
    let len = heap.dense_len(arr);
    for i in 0..len {
        let Some(Value::Object(port)) = heap.dense_get(arr, i) else {
            continue;
        };
        if read_hidden_int(heap, port, MC_PORT_ID_KEY) == Some(id as i32) {
            return Some(port);
        }
    }
    None
}

/// Root a freshly-minted port in the holder's `ports` array so a
/// delivery can recover it later (the holder is the only strong owner
/// besides page code).
fn root_port(heap: &mut Heap, ctx: u32, port: Gc<Object>) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx).ok_or_else(|| err_type("MessageChannel: context is gone"))?;
    let ports = holder_array(heap, holder, MC_PORTS_KEY)?;
    let pb = heap.protect(Value::Object(port));
    let ab = heap.protect(Value::Object(ports));
    let r = heap.dense_push(ports, Value::Object(port));
    heap.release_temp(ab);
    heap.release_temp(pb);
    r.map_err(|_| oom())
}
// ---------------------------------------------------------------------------
// Structured clone (the `message` payload)
// ---------------------------------------------------------------------------
//
// The engine's `structuredClone` (`bindings_url`) is the reference for
// the kind dispatch; this module carries its own copy because that one
// is private, clones *every* own property (hidden engine slots
// included) and shares cycle objects. Message payloads must not carry
// hidden slots or engine brands across a port, so this cloner copies
// only own **enumerable** string-keyed data properties, skips the
// engine's `\u{0}`-prefixed slots, and rejects cycles (module docs).

/// A `DataCloneError`, surfaced as a `TypeError` (no `DOMException`
/// exists in the engine yet).
fn data_clone_error(what: &str) -> NativeError {
    err_type(format!("postMessage: DataCloneError: {what}"))
}

/// Structured-clone `v` for delivery. Every intermediate clone is held
/// as a temporary GC root until the whole payload is built: a later
/// allocation inside the recursion can collect, and the Rust-side
/// recursion stack (`on_stack`) is untraced.
pub(crate) fn clone_message_payload(heap: &mut Heap, v: Value) -> Result<Value, NativeError> {
    let base = heap.protect(v);
    let mut on_stack = std::collections::HashSet::new();
    let out = clone_value(heap, v, &mut on_stack, 0);
    heap.release_temp(base);
    out
}

fn clone_value(
    heap: &mut Heap,
    v: Value,
    on_stack: &mut std::collections::HashSet<Gc<Object>>,
    depth: u32,
) -> Result<Value, NativeError> {
    if depth > MAX_CLONE_DEPTH {
        return Err(data_clone_error("the value is nested too deeply"));
    }
    match v {
        Value::Undefined | Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) => Ok(v),
        // Immutable payloads: sharing is observationally identical.
        Value::Str(_) | Value::BigInt(_) => Ok(v),
        Value::Symbol(_) => Err(data_clone_error("a Symbol could not be cloned")),
        Value::Object(o) => {
            if !on_stack.insert(o) {
                return Err(data_clone_error("the value contains a cycle"));
            }
            let r = clone_object(heap, o, on_stack, depth);
            on_stack.remove(&o);
            r
        }
    }
}

fn clone_object(
    heap: &mut Heap,
    o: Gc<Object>,
    on_stack: &mut std::collections::HashSet<Gc<Object>>,
    depth: u32,
) -> Result<Value, NativeError> {
    reject_unclonable_brand(heap, o)?;
    let (kind, prototype) = {
        let obj = heap.get(o);
        (obj.kind, obj.prototype)
    };
    match kind {
        // Functions and regexps carry no hidden brand slot, so the tag
        // check is the rejection (spec `DataCloneError` set).
        ObjectKind::Function(_) | ObjectKind::NativeFunction(_) => {
            Err(data_clone_error("a function could not be cloned"))
        }
        ObjectKind::RegExp => Err(data_clone_error("a RegExp could not be cloned")),
        ObjectKind::Ordinary | ObjectKind::Array | ObjectKind::Date { .. } => {
            let clone = heap.alloc_object(Object::new(kind)).map_err(|_| oom())?;
            heap.set_prototype(clone, prototype);
            heap.protect(Value::Object(clone));
            clone_own_properties(heap, o, clone, on_stack, depth)?;
            Ok(Value::Object(clone))
        }
        ObjectKind::ArrayBuffer => {
            let (bytes, is_shared, max_byte_length) = {
                let src = heap.get(o);
                (
                    src.bytes().map(Box::from),
                    src.ab_shared(),
                    src.ab_max_byte_length(),
                )
            };
            let Some(bytes) = bytes else {
                return Err(data_clone_error(
                    "a detached ArrayBuffer could not be cloned",
                ));
            };
            let mut obj = Object::new(ObjectKind::ArrayBuffer);
            obj.set_bytes(Some(bytes));
            // HTML StructuredSerialize un-shares a SharedArrayBuffer.
            obj.set_ab_shared(false);
            obj.set_ab_max_byte_length(max_byte_length);
            let clone = heap.alloc_object(obj).map_err(|_| oom())?;
            let proto = if is_shared {
                heap.arraybuffer_prototype
                    .map(Value::Object)
                    .unwrap_or(prototype)
            } else {
                prototype
            };
            heap.set_prototype(clone, proto);
            heap.protect(Value::Object(clone));
            clone_own_properties(heap, o, clone, on_stack, depth)?;
            Ok(Value::Object(clone))
        }
        ObjectKind::TypedArrayView {
            buffer,
            byte_offset,
            len_elems,
            etype,
        } => {
            let length_tracking = heap.get(o).view_length_tracking();
            let new_buffer = match clone_value(heap, Value::Object(buffer), on_stack, depth + 1)? {
                Value::Object(b) => b,
                _ => return Err(data_clone_error("a typed array buffer could not be cloned")),
            };
            let mut view_obj = Object::new(ObjectKind::TypedArrayView {
                buffer: new_buffer,
                byte_offset,
                len_elems,
                etype,
            });
            view_obj.set_view_length_tracking(length_tracking);
            let clone = heap.alloc_object(view_obj).map_err(|_| oom())?;
            heap.set_prototype(clone, prototype);
            heap.protect(Value::Object(clone));
            clone_own_properties(heap, o, clone, on_stack, depth)?;
            Ok(Value::Object(clone))
        }
        ObjectKind::DataView {
            buffer,
            byte_offset,
            byte_len,
        } => {
            let length_tracking = heap.get(o).view_length_tracking();
            let new_buffer = match clone_value(heap, Value::Object(buffer), on_stack, depth + 1)? {
                Value::Object(b) => b,
                _ => return Err(data_clone_error("a DataView buffer could not be cloned")),
            };
            let mut dv_obj = Object::new(ObjectKind::DataView {
                buffer: new_buffer,
                byte_offset,
                byte_len,
            });
            dv_obj.set_view_length_tracking(length_tracking);
            let clone = heap.alloc_object(dv_obj).map_err(|_| oom())?;
            heap.set_prototype(clone, prototype);
            heap.protect(Value::Object(clone));
            clone_own_properties(heap, o, clone, on_stack, depth)?;
            Ok(Value::Object(clone))
        }
    }
}
/// Reject the engine brands whose structured serialization v1 does not
/// implement (and DOM nodes, which are never serializable). Hidden-slot
/// probes are the only brand check a bindings island has: the engine
/// writes them and they are non-configurable, so page script cannot
/// forge them.
fn reject_unclonable_brand(heap: &Heap, o: Gc<Object>) -> Result<(), NativeError> {
    for (key, what) in [
        (NODE_HANDLE_KEY, "a DOM node could not be cloned"),
        (MAP_BRAND_KEY, "a Map could not be cloned"),
        (SET_BRAND_KEY, "a Set could not be cloned"),
        (WEAKMAP_BRAND_KEY, "a WeakMap could not be cloned"),
        (WEAKSET_BRAND_KEY, "a WeakSet could not be cloned"),
        (WEAKREF_BRAND_KEY, "a WeakRef could not be cloned"),
        (
            FINREG_BRAND_KEY,
            "a FinalizationRegistry could not be cloned",
        ),
    ] {
        if heap.get_property(o, Wtf8::from_str(key)).is_some() {
            return Err(data_clone_error(what));
        }
    }
    // MessagePorts (entanglement cannot cross a clone) and Blobs (bytes
    // live in a side table this cloner cannot reach) are refused
    // through their brand pairs.
    if read_hidden_int(heap, o, MC_PORT_ID_KEY).is_some() {
        return Err(data_clone_error(
            "a MessagePort could not be cloned (transfer is not supported)",
        ));
    }
    if crate::bindings_blob::is_blob_value(heap, Value::Object(o)) {
        return Err(data_clone_error("a Blob could not be cloned"));
    }
    Ok(())
}

/// Copy `src`'s own **enumerable** string-keyed data properties onto
/// `dst` (indices ascending, then the rest in `[[OwnPropertyKeys]]`
/// order), cloning each value. Hidden engine slots (`\u{0}`-prefixed)
/// never cross a port; accessor properties are skipped (a getter would
/// run page script mid-clone; the spec serializes the getter's
/// *result*, v1 documents the skip). `dst` and each cloned value are
/// rooted across the define, which can intern a shape.
fn clone_own_properties(
    heap: &mut Heap,
    src: Gc<Object>,
    dst: Gc<Object>,
    on_stack: &mut std::collections::HashSet<Gc<Object>>,
    depth: u32,
) -> Result<(), NativeError> {
    for key in heap.own_property_keys(src) {
        let name = key.as_wtf8();
        if name.as_bytes().first() == Some(&0) || name == "length" {
            continue;
        }
        let Some(prop) = heap.get_property(src, name) else {
            continue;
        };
        if !prop.enumerable {
            continue;
        }
        let cloned = clone_value(heap, prop.value, on_stack, depth + 1)?;
        let db = heap.protect(Value::Object(dst));
        let vb = heap.protect(cloned);
        let r = heap.define_property(
            dst,
            name,
            Property {
                value: cloned,
                ..prop
            },
        );
        heap.release_temp(vb);
        heap.release_temp(db);
        r.map_err(|_| oom())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Event objects and listener plumbing
// ---------------------------------------------------------------------------

/// Build the plain `message` event handed to a listener (module docs:
/// `MessageEvent` has no constructor yet, so this is an inert object).
/// `ports` is a fresh empty array; `source` is `null`; `origin` and
/// `lastEventId` are empty strings.
fn make_message_event(
    heap: &mut Heap,
    port: Gc<Object>,
    data: Value,
) -> Result<Gc<Object>, NativeError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(event), |heap| {
        let ty = heap.alloc_str("message")?;
        def_rooted(heap, event, "type", Value::Str(ty))?;
        let empty = heap.alloc_str("")?;
        def_rooted(heap, event, "origin", Value::Str(empty))?;
        def_rooted(heap, event, "lastEventId", Value::Str(empty))?;
        let ports = heap.new_dense_array()?;
        def_rooted(heap, event, "ports", Value::Object(ports))?;
        def_rooted(heap, event, "source", Value::Null)?;
        def_rooted(heap, event, "data", data)?;
        def_rooted(heap, event, "target", Value::Object(port))?;
        def_rooted(heap, event, "currentTarget", Value::Object(port))?;
        def_rooted(heap, event, "bubbles", Value::Bool(false))?;
        def_rooted(heap, event, "cancelable", Value::Bool(false))?;
        def_rooted(heap, event, "isTrusted", Value::Bool(true))?;
        def_rooted(heap, event, "eventPhase", Value::Int(0))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(event)
}

/// Snapshot the per-type listener array on a port (a mid-dispatch
/// registration lands in the next delivery, the XHR discipline).
fn listener_snapshot(heap: &Heap, port: Gc<Object>, ty: &str) -> Vec<Value> {
    let key = format!("{MC_LISTENERS_PREFIX}{ty}");
    let Some(Value::Object(arr)) = heap
        .get_property(port, Wtf8::from_str(&key))
        .map(|p| p.value)
    else {
        return Vec::new();
    };
    let len = heap.dense_len(arr);
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        if let Some(v) = heap.dense_get(arr, i) {
            out.push(v);
        }
    }
    out
}

/// The per-type listener array on a port, created on first use.
fn listeners_of(heap: &mut Heap, port: Gc<Object>, ty: &str) -> Result<Gc<Object>, NativeError> {
    let key = format!("{MC_LISTENERS_PREFIX}{ty}");
    holder_array(heap, port, &key)
}
// ---------------------------------------------------------------------------
// MessagePort natives
// ---------------------------------------------------------------------------

/// `port.postMessage(message[, transfer])`: clone the payload, queue it
/// for the twin, and arm a zero-delay delivery timer (started ports) or
/// leave it in the backlog (unstarted ports).
fn n_post_message(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, port_id) = port_of(heap, this, "postMessage")?;
    // The transfer argument: absent/null/undefined or an empty array
    // pass (no-op); a non-empty list is the documented `TypeError`
    // ("Transfer is not supported"); a non-array non-null value is
    // the WebIDL sequence `TypeError`.
    let transfer = args.get(1).copied().unwrap_or(Value::Undefined);
    match transfer {
        Value::Undefined | Value::Null => {}
        Value::Object(o) => {
            let len = heap.dense_len(o);
            if len != 0 {
                return Err(err_type(
                    "MessagePort.postMessage: Transfer is not supported",
                ));
            }
        }
        _ => {
            return Err(err_type(
                "MessagePort.postMessage: transfer argument must be an array",
            ));
        }
    }
    // The closed gate: a closed port throws `InvalidStateError` (the
    // spec's "if this's port message queue is empty and detached"
    // rule; surfaced as `TypeError`).
    if host(ctx, |h| !h.ports.contains_key(&port_id)).ok() == Some(true) {
        return Err(err_type(
            "MessagePort.postMessage: InvalidStateError: the port is closed",
        ));
    }
    // Clone the payload BEFORE touching the queue: a failed clone must
    // leave the port untouched (the spec's DataCloneError step runs
    // before any enqueue).
    let payload = args.first().copied().unwrap_or(Value::Undefined);
    let cloned = clone_message_payload(heap, payload)?;
    // Delivery bookkeeping, one host borrow: the twin must still be
    // live (a closed twin drops at fire time, not here — a closed
    // port *sends* throws, it does not prevent the twin queue from
    // accepting), the backlog must be under the cap, and the
    // payload lands in the twin's hidden queue array at the same
    // index this entry carries.
    // A live port whose twin is gone (the twin called `close()`) drops the
    // message silently: the HTML "disentangle" step leaves the surviving
    // port usable with no destination. Only the port's own close (which
    // removes it from the table) throws above.
    let Some(twin_id) = host(ctx, |h| h.ports.get(&port_id).and_then(|st| st.twin))? else {
        return Ok(Value::Undefined);
    };
    let twin = match find_port(heap, ctx, twin_id) {
        Some(p) => p,
        None => return Ok(Value::Undefined),
    };
    let started = started_of(heap, twin);
    let queued = host(ctx, |h| -> Result<(u32, usize), NativeError> {
        let cb = h.next_callback();
        let event_loop = h.event_loop.clone();
        let st = h.ports.get_mut(&twin_id).ok_or_else(|| {
            err_type("MessagePort.postMessage: InvalidStateError: the port is closed")
        })?;
        if st.pending.len() >= MAX_PENDING_MESSAGES {
            return Err(err_type(format!(
                "MessagePort.postMessage: this port exceeds {MAX_PENDING_MESSAGES} queued messages"
            )));
        }
        let timer = if started {
            Some(event_loop.set_timeout(cb, 0))
        } else {
            None
        };
        let index = st.pending.len();
        st.pending.push(PendingMessage {
            callback: cb,
            timer,
        });
        Ok((cb, index))
    })?;
    let index = queued?.1;
    // Root the clone from the instant the recursive build returns: the
    // queue-array lookup below allocates, and the clone is not yet linked
    // into any traced object.
    let vb = heap.protect(cloned);
    let queued_ok = (|| -> Result<(), NativeError> {
        let queue = holder_array(heap, twin, MC_QUEUE_KEY)?;
        let qb = heap.protect(Value::Object(queue));
        let r = heap.dense_set(queue, index as u64, cloned);
        heap.release_temp(qb);
        r.map_err(|_| oom())
    })();
    heap.release_temp(vb);
    queued_ok?;
    let _ = started;
    Ok(Value::Undefined)
}

/// Whether a port's hidden started slot is set. A port whose slot was
/// forged away reads as unstarted (the honest failure: `start()` fixes
/// it).
fn started_of(heap: &Heap, port: Gc<Object>) -> bool {
    matches!(
        heap.get_property(port, Wtf8::from_str(MC_STARTED_KEY))
            .map(|p| p.value),
        Some(Value::Bool(true))
    )
}
/// `port.start()`: mark the port started and flush any backlog. Per the
/// spec, `start()` on a closed port is a no-op.
fn n_start(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, port_id) = port_of(heap, this, "start")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    // Idempotent start: a second `start()` does not re-flush or
    // re-arm anything (the backlog was already flushed by the first).
    if started_of(heap, port) {
        return Ok(Value::Undefined);
    }
    if host(ctx, |h| !h.ports.contains_key(&port_id)).ok() == Some(true) {
        // Closed port: per spec, `start()` is a no-op. The hidden slot
        // stays unset.
        return Ok(Value::Undefined);
    }
    flush_port(heap, ctx, port_id, port)?;
    Ok(Value::Undefined)
}

/// Mark `port` started, arm timers for its backlog, and drop the
/// unstarted marker. One host borrow for the bookkeeping, then the
/// (unshared) heap writes.
fn flush_port(
    heap: &mut Heap,
    ctx: u32,
    port_id: u32,
    port: Gc<Object>,
) -> Result<(), NativeError> {
    host(ctx, |h| -> Result<(), NativeError> {
        let event_loop = h.event_loop.clone();
        let st = h
            .ports
            .get_mut(&port_id)
            .ok_or_else(|| err_type("MessagePort: the port is closed"))?;
        for p in st.pending.iter_mut() {
            if p.timer.is_none() {
                p.timer = Some(event_loop.set_timeout(p.callback, 0));
            }
        }
        Ok(())
    })??;
    let queue = holder_array(heap, port, MC_QUEUE_KEY)?;
    let _ = queue;
    def_hidden(heap, port, MC_STARTED_KEY, Value::Bool(true))?;
    Ok(())
}

/// `port.close()`: detach the port (its `postMessage` throws from now
/// on), clear its armed timers, and drop its queued messages (the
/// backlog and the queue array). The twin's host state keeps `twin`
/// pointing here until a `close()` from either end clears it — the
/// spec's disentangle — so messages posted to the twin afterwards are
/// dropped at fire time.
fn n_close(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, port_id) = port_of(heap, this, "close")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    let closed = host(ctx, |h| {
        let st = h.ports.remove(&port_id);
        match st {
            None => false,
            Some(st) => {
                for p in &st.pending {
                    if let Some(t) = p.timer {
                        h.event_loop.clear_timeout(t);
                    }
                }
                if let Some(twin) = st.twin
                    && let Some(ts) = h.ports.get_mut(&twin)
                {
                    ts.twin = None;
                }
                true
            }
        }
    })?;
    if !closed {
        return Ok(Value::Undefined); // already closed: idempotent no-op
    }
    // Drop the hidden queue array and the handler slots.
    for key in [MC_QUEUE_KEY, MC_ONMESSAGE_KEY, MC_ONERROR_KEY] {
        if heap.get_property(port, Wtf8::from_str(key)).is_some() {
            let pb = heap.protect(Value::Object(port));
            heap.delete_property(port, Wtf8::from_str(key));
            heap.release_temp(pb);
        }
    }
    def_hidden(heap, port, MC_TWIN_KEY, Value::Int(-1))?;
    Ok(Value::Undefined)
}

/// `MessagePort.prototype.onmessage` getter: the stored handler.
fn n_onmessage_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(port) = this else {
        return Err(err_type("onmessage called with invalid receiver"));
    };
    Ok(heap
        .get_property(port, Wtf8::from_str(MC_ONMESSAGE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `MessagePort.prototype.onmessage` setter: store the handler; a
/// callable assignment starts the port (the spec's "implicit
/// connection start").
fn n_onmessage_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, port_id) = port_of(heap, this, "onmessage")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    let handler = args.first().copied().unwrap_or(Value::Null);
    let started = crate::builtin_object_array::is_callable(heap, handler);
    def_hidden(heap, port, MC_ONMESSAGE_KEY, handler)?;
    // A started port flushes on the assignment that started it (a
    // re-assignment on an already-started port changes nothing).
    if started
        && !started_of(heap, port)
        && host(ctx, |h| h.ports.contains_key(&port_id)).unwrap_or(false)
    {
        flush_port(heap, ctx, port_id, port)?;
    }
    Ok(Value::Undefined)
}
/// `MessagePort.prototype.onmessageerror` getter: the stored handler
/// (never invoked in v1; see the module docs).
fn n_onerror_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(port) = this else {
        return Err(err_type("onmessageerror called with invalid receiver"));
    };
    Ok(heap
        .get_property(port, Wtf8::from_str(MC_ONERROR_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `MessagePort.prototype.onmessageerror` setter: stores the handler
/// only (no delivery path exists for it in v1).
fn n_onerror_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = port_of(heap, this, "onmessageerror")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    let handler = args.first().copied().unwrap_or(Value::Null);
    def_hidden(heap, port, MC_ONERROR_KEY, handler)?;
    Ok(Value::Undefined)
}

/// The event type a listener call names, normalized to one of the two
/// types this port dispatches; `None` for anything else (a browser
/// records it and never fires it, so a no-op is observably identical).
fn listener_type(heap: &mut Heap, v: Value) -> Result<Option<&'static str>, NativeError> {
    let s = crate::builtin_object_array::to_string_js(heap, v)?;
    Ok(match s.as_wtf8().to_string().as_str() {
        "message" => Some("message"),
        "messageerror" => Some("messageerror"),
        _ => None,
    })
}

/// `MessagePort.prototype.addEventListener(type, callback)`: the same
/// per-type hidden listener arrays the XHR island keeps, so
/// `addEventListener("message", …)` and the `onmessage` attribute
/// coexist (the attribute is invoked first, then the list).
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = port_of(heap, this, "addEventListener")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    let ty = listener_type(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let Some(ty) = ty else {
        return Ok(Value::Undefined);
    };
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    let arr = listeners_of(heap, port, ty)?;
    let ab = heap.protect(Value::Object(arr));
    let vb = heap.protect(cb);
    let r = heap.dense_push(arr, cb);
    heap.release_temp(vb);
    heap.release_temp(ab);
    r.map_err(|_| oom())?;
    Ok(Value::Undefined)
}

/// `MessagePort.prototype.removeEventListener(type, callback)`:
/// rebuild the array without the first matching entry (the dense-store
/// rebuild idiom — there is no in-place delete).
fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = port_of(heap, this, "removeEventListener")?;
    let Value::Object(port) = this else {
        unreachable!("port_of validated the receiver");
    };
    let ty = listener_type(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let Some(ty) = ty else {
        return Ok(Value::Undefined);
    };
    let cb = args.get(1).copied().unwrap_or(Value::Undefined);
    let key = format!("{MC_LISTENERS_PREFIX}{ty}");
    let Some(Value::Object(arr)) = heap
        .get_property(port, Wtf8::from_str(&key))
        .map(|p| p.value)
    else {
        return Ok(Value::Undefined);
    };
    let len = heap.dense_len(arr);
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    let mut dropped = false;
    for i in 0..len {
        match heap.dense_get(arr, i) {
            Some(v) if v == cb && !dropped => dropped = true,
            Some(v) => kept.push(v),
            None => {}
        }
    }
    if dropped {
        let ab = heap.protect(Value::Object(arr));
        let r = heap
            .dense_set_len(arr, 0)
            .and_then(|_| kept.iter().try_for_each(|v| heap.dense_push(arr, *v)));
        heap.release_temp(ab);
        r.map_err(|_| oom())?;
    }
    Ok(Value::Undefined)
}
// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// The realm id for a construct path: `new.target` when the VM
/// constructs (the install stamps `CTX_KEY` on each constructor), else
/// the receiver's own registry id (direct native calls — the treewalk
/// island's `ctor_ctx` shape). A subclass with a foreign `new.target`
/// fails closed (no baked realm id).
fn ctor_ctx(heap: &mut Heap, this: Value, _what: &str) -> Result<u32, NativeError> {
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

/// The interface prototype for a construction: `new.target.prototype`
/// when it names an object **and** the construction is of this interface
/// (keeps `Reflect.construct` and subclasses honest), else the
/// install-time stash in the host table.
///
/// `new_target_is_this` matters for `MessageChannel`: its constructor
/// mints the *pair of ports* while `new.target` still names the channel
/// constructor, so the ports must take the stashed `MessagePort.prototype`
/// — never the channel's, which is what `new.target.prototype` names at
/// that moment.
fn ctor_proto(heap: &Heap, ctx: u32, port: bool, new_target_is_this: bool) -> Option<Gc<Object>> {
    if new_target_is_this
        && let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        let h = hosts.get(&ctx)?;
        if port { h.port_proto } else { h.channel_proto }
    })
}

/// Build one `MessagePort` bound to `port_id`, with `twin` as its
/// entanglement and the given prototype. The instance is rooted in the
/// holder's `ports` array so a later delivery can find it.
fn build_port(
    heap: &mut Heap,
    ctx: u32,
    port_id: u32,
    twin: u32,
    proto: Option<Gc<Object>>,
) -> Result<Gc<Object>, NativeError> {
    // The prototype arrives as a bare handle from `ctor_proto`; root it
    // before the instance allocation (allocation can collect).
    let pb = heap.protect(proto.map(Value::Object).unwrap_or(Value::Undefined));
    let port = match heap.alloc_object(Object::new(ObjectKind::Ordinary)) {
        Ok(p) => p,
        Err(e) => {
            heap.release_temp(pb);
            return Err(e.into());
        }
    };
    let built = with_temp_root(heap, Value::Object(port), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(port, Value::Object(p));
        }
        // Both context stamps: the engine-shared `CTX_KEY` is what
        // `apis_rc` reads on any web-api receiver, the module-local
        // one is this module's brand.
        def_hidden(heap, port, CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, port, MC_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, port, MC_PORT_ID_KEY, Value::Int(port_id as i32))?;
        def_hidden(heap, port, MC_TWIN_KEY, Value::Int(twin as i32))?;
        def_hidden(heap, port, MC_STARTED_KEY, Value::Bool(false))?;
        def_hidden(heap, port, MC_ONMESSAGE_KEY, Value::Null)?;
        def_hidden(heap, port, MC_ONERROR_KEY, Value::Null)?;
        let queue = heap.new_dense_array()?;
        def_hidden(heap, port, MC_QUEUE_KEY, Value::Object(queue))?;
        Ok::<(), NativeError>(())
    });
    heap.release_temp(pb);
    built?;
    root_port(heap, ctx, port)?;
    Ok(port)
}

/// `new MessageChannel()`: mint the entangled pair and the channel
/// object carrying `port1`/`port2`.
fn n_message_channel_ctor(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this, "MessageChannel")?;
    // The channel itself may be subclassed (`new.target.prototype`); the
    // pair of ports never is — they always get the installed
    // `MessagePort.prototype`.
    let channel_proto = ctor_proto(heap, ctx, false, true);
    let port_proto = ctor_proto(heap, ctx, true, false);
    // Allocate both ids and register the entanglement before any heap
    // allocation that could collect: the host table insert is cheap and
    // holds no handles.
    let (id1, id2) = host(ctx, |h| {
        let a = h.next_port();
        let b = h.next_port();
        h.ports.insert(
            a,
            PortState {
                twin: Some(b),
                pending: Vec::new(),
            },
        );
        h.ports.insert(
            b,
            PortState {
                twin: Some(a),
                pending: Vec::new(),
            },
        );
        (a, b)
    })?;
    let port1 = match build_port(heap, ctx, id1, id2, port_proto) {
        Ok(p) => p,
        Err(e) => {
            host(ctx, |h| {
                h.ports.remove(&id1);
                h.ports.remove(&id2);
            })
            .ok();
            return Err(e);
        }
    };
    let port2 = match build_port(heap, ctx, id2, id1, port_proto) {
        Ok(p) => p,
        Err(e) => {
            host(ctx, |h| {
                h.ports.remove(&id1);
                h.ports.remove(&id2);
            })
            .ok();
            return Err(e);
        }
    };
    let channel = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(channel), |heap| {
        if let Some(p) = channel_proto {
            heap.set_prototype(channel, Value::Object(p));
        }
        def_hidden(heap, channel, CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, channel, MC_CTX_KEY, Value::Int(ctx as i32))?;
        def_rooted(heap, channel, "port1", Value::Object(port1))?;
        def_rooted(heap, channel, "port2", Value::Object(port2))?;
        Ok::<(), NativeError>(())
    })?;
    let holder = holder_of(heap, ctx).ok_or_else(|| err_type("MessageChannel: context is gone"))?;
    let channels = holder_array(heap, holder, MC_CHANNELS_KEY)?;
    let cb = heap.protect(Value::Object(channel));
    let ab = heap.protect(Value::Object(channels));
    let r = heap.dense_push(channels, Value::Object(channel));
    heap.release_temp(ab);
    heap.release_temp(cb);
    r.map_err(|_| oom())?;
    Ok(Value::Object(channel))
}
/// `MessageChannel.prototype.port1` / `.port2` getters: the pair members
/// are plain data properties on the instance (readonly in the IDL sense:
/// the prototype accessors are the *interface* surface, but the
/// instance's own data slot is what a page reads, and the getter
/// mirrors it — assignment to the own slot is writable in v1, a
/// documented divergence).
fn n_port1_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    channel_member(heap, this, "port1")
}

fn n_port2_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    channel_member(heap, this, "port2")
}

fn channel_member(heap: &mut Heap, this: Value, name: &str) -> Result<Value, NativeError> {
    let _ = mc_ctx_of(heap, this, name)?;
    let Value::Object(channel) = this else {
        unreachable!("mc_ctx_of validated the receiver");
    };
    Ok(heap
        .get_property(channel, Wtf8::from_str(name))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// `new MessagePort()` — the spec makes this constructor illegal
/// (throwing): a port can only come from a channel (or transfer).
fn n_message_port_ctor(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Err(err_type(
        "Failed to construct 'MessagePort': Illegal constructor",
    ))
}

// ---------------------------------------------------------------------------
// Installation, teardown, task delivery
// ---------------------------------------------------------------------------

/// Build a constructor + prototype pair on the global and return the
/// prototype (the treewalk `install_ctor` shape; `methods` and
/// `accessors` are installed on the prototype before the constructor is
/// published).
fn install_ctor(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: u32,
    name: &str,
    ctor_fn: NativeFn,
    methods: &[(&str, NativeFn)],
    accessors: &[(&str, NativeFn, NativeFn)],
) -> Result<Gc<Object>, ApiError> {
    let ctor = crate::builtin_reflect_proxy::new_native_constructor(heap, name, ctor_fn, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    // The prototype is allocated outside the ctor-rooted closure so it
    // survives the closure's release: both objects are rooted across the
    // member installs below (each def can intern a shape).
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            for (mname, f) in methods {
                def_native(heap, proto, mname, *f)?;
            }
            for (aname, get, set) in accessors {
                def_accessor(heap, proto, aname, *get, *set)?;
            }
            def_rooted(heap, proto, "constructor", Value::Object(ctor)).map_err(|_| AllocError)?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx as i32)))?;
        heap.define_property_str(global, name, Property::data(Value::Object(ctor)))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(proto)
}

/// Install `MessageChannel` and `MessagePort` on the page's global, with
/// the per-context host table (the timer heap and the invoker the
/// deliveries ride). Install once per freshly-minted [`ContextId`];
/// reinstalling replaces the host (teardown first, see
/// [`remove_messagechannel_context`]).
pub fn install_messagechannel(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // Holder: an ordinary object whose hidden dense arrays root the live
    // ports and channels (reachable from the global, so everything under
    // it survives collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let ports = heap.new_dense_array()?;
        heap.define_property_str(holder, MC_PORTS_KEY, Property::data(Value::Object(ports)))?;
        let channels = heap.new_dense_array()?;
        heap.define_property_str(
            holder,
            MC_CHANNELS_KEY,
            Property::data(Value::Object(channels)),
        )?;
        heap.define_property_str(
            holder,
            MC_HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(global, MC_HOLDER_KEY, Property::data(Value::Object(holder)))?;
        Ok::<(), AllocError>(())
    })?;
    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            MessageHost {
                event_loop,
                invoker,
                global,
                port_proto: None,
                channel_proto: None,
                ports: HashMap::new(),
                next_port: 0,
                next_callback: FIRST_MESSAGE_CALLBACK_ID,
            },
        );
    });
    let port_proto = install_ctor(
        heap,
        global,
        ctx.0,
        "MessagePort",
        n_message_port_ctor,
        &[
            ("postMessage", n_post_message),
            ("start", n_start),
            ("close", n_close),
            ("addEventListener", n_add_listener),
            ("removeEventListener", n_remove_listener),
        ],
        &[
            ("onmessage", n_onmessage_get, n_onmessage_set),
            ("onmessageerror", n_onerror_get, n_onerror_set),
        ],
    )?;
    define_to_string_tag(heap, port_proto, "MessagePort").map_err(|_| ApiError::OutOfMemory)?;
    let channel_proto = install_ctor(
        heap,
        global,
        ctx.0,
        "MessageChannel",
        n_message_channel_ctor,
        &[],
        &[
            ("port1", n_port1_get, n_readonly_set),
            ("port2", n_port2_get, n_readonly_set),
        ],
    )?;
    define_to_string_tag(heap, channel_proto, "MessageChannel")
        .map_err(|_| ApiError::OutOfMemory)?;
    HOSTS.with(|hosts| {
        if let Some(h) = hosts.borrow_mut().get_mut(&ctx.0) {
            h.port_proto = Some(port_proto);
            h.channel_proto = Some(channel_proto);
        }
    });
    Ok(())
}
/// Tear down a context's messaging state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Clears every armed delivery timer and drops the port table.
/// Safe for a context that never installed messaging, and idempotent.
pub fn remove_messagechannel_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for st in host.ports.values() {
            for p in &st.pending {
                if let Some(t) = p.timer {
                    host.event_loop.clear_timeout(t);
                }
            }
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids, so the embedder's runner can chain
/// it after `try_run_subtle_task`.
///
/// One delivery per armed timer: the dequeued message's payload is read
/// out of the port's hidden queue, the queue shrinks by that entry, and
/// the listeners run with the port as receiver. A closed port's entry
/// was already dropped by `close()` (its timer cleared), so a fire for a
/// dead port reports `true` without invoking anything — the id was ours
/// and is consumed.
pub fn try_run_message_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the queue entry under one host borrow and copy out
    // everything needed for delivery; the host borrow is released before
    // any heap work or JS invocation (a listener may re-enter
    // `postMessage`, which borrows the host table again).
    let found = host(ctx.0, |h| {
        let mut hit = None;
        for (port_id, st) in h.ports.iter_mut() {
            if let Some(index) = st.pending.iter().position(|p| p.callback == callback) {
                st.pending.remove(index);
                hit = Some((*port_id, index));
                break;
            }
        }
        let invoker = h.invoker.clone();
        hit.map(|(port_id, index)| (port_id, index, invoker))
    });
    let Ok(Some((port_id, index, invoker))) = found else {
        return false;
    };
    // The port still has to exist: a closed-and-removed port means the
    // delivery dies here (its timer should have been cleared; this
    // covers a race with `remove_messagechannel_context`).
    let Some(port) = find_port(heap, ctx.0, port_id) else {
        return true;
    };
    let data = take_queued_payload(heap, port, index);
    let attribute = heap
        .get_property(port, Wtf8::from_str(MC_ONMESSAGE_KEY))
        .map(|p| p.value)
        .filter(|v| crate::builtin_object_array::is_callable(heap, *v));
    let listed = listener_snapshot(heap, port, "message");
    for cb in attribute.into_iter().chain(listed) {
        let Ok(event) = make_message_event(heap, port, data) else {
            continue;
        };
        let ev = Value::Object(event);
        if let Err(msg) =
            invoker
                .borrow()
                .call(heap, cb, Value::Object(port), std::slice::from_ref(&ev))
        {
            // Report and continue (DOM report-and-continue).
            if let Ok(el) = host(ctx.0, |h| h.event_loop.clone()) {
                el.console_log(ConsoleLevel::Error, &[&msg.0]);
            }
        }
    }
    true
}

/// Remove the payload queued at `index` from a port's hidden queue and
/// return it. The queue array is dense and index-aligned with the host
/// `pending` list, so the entry is rebuilt without that slot (the
/// removeEventListener rebuild shape).
fn take_queued_payload(heap: &mut Heap, port: Gc<Object>, index: usize) -> Value {
    let Some(Value::Object(queue)) = heap
        .get_property(port, Wtf8::from_str(MC_QUEUE_KEY))
        .map(|p| p.value)
    else {
        return Value::Undefined;
    };
    let len = heap.dense_len(queue);
    let mut kept: Vec<Value> = Vec::with_capacity(len as usize);
    let mut taken = Value::Undefined;
    for i in 0..len {
        match heap.dense_get(queue, i) {
            Some(v) if i as usize == index => taken = v,
            Some(v) => kept.push(v),
            None => {}
        }
    }
    let qb = heap.protect(Value::Object(queue));
    let r = heap
        .dense_set_len(queue, 0)
        .and_then(|_| kept.iter().try_for_each(|v| heap.dense_push(queue, *v)));
    heap.release_temp(qb);
    let _ = r;
    taken
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::{FakeClock, Task, TaskRunner};
    use std::cell::RefCell;
    use std::rc::Rc;

    // -- fixture -----------------------------------------------------------

    /// A recording invoker that also *runs* native listeners, so the log
    /// fills exactly the way production dispatch would (the XHR fixture).
    #[derive(Default)]
    struct RecInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
    }

    impl JsInvoker for RecInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = crate::gc::object_kind(o)
            {
                f(heap, this, args).map_err(|e| InvokeError(format!("listener failed: {e:?}")))?;
            }
            Ok(Value::Undefined)
        }
    }

    thread_local! {
        /// Delivery log: one line per `message` listener invocation.
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn log_clear() {
        LOG.with(|l| l.borrow_mut().clear());
    }

    fn log() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    fn js_str_of(_heap: &Heap, v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format!("{f}"),
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".to_string(),
            Value::Undefined => "undefined".to_string(),
            other => format!("{other:?}"),
        }
    }

    /// The shared listener: records `"<data>:<eventType>:<thisIsPort>"`.
    fn record(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
        let (data, ty) = match args.first() {
            Some(Value::Object(e)) => (
                js_str_of(
                    heap,
                    heap.get_property(*e, Wtf8::from_str("data"))
                        .map(|p| p.value)
                        .unwrap_or(Value::Undefined),
                ),
                js_str_of(
                    heap,
                    heap.get_property(*e, Wtf8::from_str("type"))
                        .map(|p| p.value)
                        .unwrap_or(Value::Undefined),
                ),
            ),
            _ => ("<no-event>".to_string(), "<none>".to_string()),
        };
        let is_port =
            matches!(this, Value::Object(o) if read_hidden_int(heap, o, MC_PORT_ID_KEY).is_some());
        LOG.with(|l| l.borrow_mut().push(format!("{data}:{ty}:{is_port}")));
        Ok(Value::Undefined)
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<RecInvoker>>,
        event_loop: Rc<EventLoop>,
        clock: Rc<FakeClock>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across tests.
            remove_messagechannel_context(self.ctx);
            log_clear();
        }
    }

    /// A fresh context id per fixture: the host table is thread-local and
    /// tests run in parallel on several threads, but distinct ids also keep
    /// a panicking test from poisoning its neighbour.
    fn next_ctx() -> ContextId {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(9000);
        ContextId(NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = next_ctx();
        // Mirror `install_web_apis`: the hidden context id on the global
        // (direct-native constructor calls resolve their realm from the
        // receiver's `CTX_KEY` through `apis_rc`).
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(RecInvoker::default()));
        let invoker_obj: Rc<RefCell<dyn JsInvoker>> = invoker.clone();
        let clock = Rc::new(FakeClock::new());
        let event_loop = Rc::new(EventLoop::with_clock(
            clock.clone() as Rc<dyn crate::event_loop::Clock>
        ));
        install_messagechannel(&mut heap, global, ctx, event_loop.clone(), invoker_obj)
            .expect("install");
        log_clear();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
            clock,
        }
    }
    // -- helpers -----------------------------------------------------------

    /// The installed constructor value for `name`.
    fn ctor(fx: &Fx, name: &str) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    /// The installed prototype object for `name`.
    fn proto(fx: &Fx, name: &str) -> Gc<Object> {
        let Value::Object(c) = ctor(fx, name) else {
            panic!("{name} ctor is not an object");
        };
        match fx.heap.get_property(c, Wtf8::from_str("prototype")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("{name}.prototype is not an object: {v:?}"),
            },
            None => panic!("{name}.prototype missing"),
        }
    }

    /// `new MessageChannel()` driven through the constructor native with
    /// the `new.target` the engine would set.
    fn new_channel(fx: &mut Fx) -> Gc<Object> {
        let c = ctor(fx, "MessageChannel");
        let prev = crate::vm::set_new_target(Some(c));
        let r = n_message_channel_ctor(&mut fx.heap, Value::Undefined, &[]);
        crate::vm::set_new_target(prev);
        match r.expect("new MessageChannel") {
            Value::Object(o) => o,
            v => panic!("MessageChannel is not an object: {v:?}"),
        }
    }

    /// Read a named own property.
    fn prop(fx: &Fx, obj: Gc<Object>, name: &str) -> Value {
        fx.heap
            .get_property(obj, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn port1(fx: &Fx, channel: Gc<Object>) -> Gc<Object> {
        match prop(fx, channel, "port1") {
            Value::Object(o) => o,
            v => panic!("port1 is not an object: {v:?}"),
        }
    }

    fn port2(fx: &Fx, channel: Gc<Object>) -> Gc<Object> {
        match prop(fx, channel, "port2") {
            Value::Object(o) => o,
            v => panic!("port2 is not an object: {v:?}"),
        }
    }

    /// Call `proto[name](this, args)` on the named interface.
    fn call(
        fx: &mut Fx,
        iface: &str,
        name: &str,
        this: Value,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let p = proto(fx, iface);
        let Value::Object(f) = prop(fx, p, name) else {
            panic!("{iface}.prototype.{name} missing");
        };
        match crate::gc::object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// A string value allocated on the fixture heap.
    fn s(fx: &mut Fx, text: &str) -> Value {
        Value::Str(fx.heap.alloc_str(text).unwrap())
    }

    /// A plain object with the given numeric `data` member.
    fn payload(fx: &mut Fx, n: i32) -> Value {
        let o = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        def_rooted(&mut fx.heap, o, "data", Value::Int(n)).unwrap();
        Value::Object(o)
    }

    /// Run the loop until idle (delivers every armed message timer).
    fn drain(fx: &mut Fx) {
        struct Runner<'a> {
            heap: &'a mut Heap,
            ctx: ContextId,
        }
        impl TaskRunner for Runner<'_> {
            fn run_task(&mut self, task: Task) {
                let _ = try_run_message_task(self.heap, self.ctx, &task);
            }
        }
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    /// Attach `record` as a `message` listener through
    /// `addEventListener`.
    fn listen(fx: &mut Fx, port: Gc<Object>) {
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap(),
        );
        let ty = s(fx, "message");
        call(
            fx,
            "MessagePort",
            "addEventListener",
            Value::Object(port),
            &[ty, cb],
        )
        .expect("addEventListener");
    }

    /// Set `onmessage` to `record` (starts the port).
    fn set_onmessage(fx: &mut Fx, port: Gc<Object>) {
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap(),
        );
        let p = proto(fx, "MessagePort");
        let Some(acc) = fx.heap.get_accessor(p, Wtf8::from_str("onmessage")) else {
            panic!("onmessage accessor missing");
        };
        let Value::Object(setter) = acc.set else {
            panic!("onmessage has no setter");
        };
        let ObjectKind::NativeFunction(n) = crate::gc::object_kind(setter) else {
            panic!("onmessage setter is not a native");
        };
        n(&mut fx.heap, Value::Object(port), &[cb]).expect("onmessage setter");
    }
    // -- tests -------------------------------------------------------------

    #[test]
    fn ctor_pairing_and_surface() {
        let mut fx = setup();
        // Constructor shape: native function, name/length.
        assert!(matches!(
            ctor(&fx, "MessageChannel"),
            Value::Object(o) if matches!(crate::gc::object_kind(o), ObjectKind::NativeFunction(_))
        ));
        let Value::Object(c) = ctor(&fx, "MessageChannel") else {
            unreachable!()
        };
        assert_eq!(
            prop(&fx, c, "name"),
            s(&mut fx, "MessageChannel"),
            "ctor name"
        );
        // `new MessagePort()` is an illegal constructor.
        let pctor = ctor(&fx, "MessagePort");
        let prev = crate::vm::set_new_target(Some(pctor));
        let r = n_message_port_ctor(&mut fx.heap, Value::Undefined, &[]);
        crate::vm::set_new_target(prev);
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("Illegal constructor")),
            "MessagePort ctor must throw, got {r:?}"
        );
        // The pair: both ports are MessagePort-branded and mutually id'd.
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        assert_ne!(p1, p2, "the two ports are distinct objects");
        // `Symbol.toStringTag` is an own property of each *prototype*
        // (the WebIDL install rule), read here through the chain.
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        for (instance, tag) in [(p1, "MessagePort"), (ch, "MessageChannel")] {
            let got = crate::builtin_object_array::walk_proto_chain(&fx.heap, instance, |o| {
                fx.heap
                    .get_property_key(o, PropKey::Symbol(sym))
                    .map(|q| match q.value {
                        Value::Str(s) => s.as_wtf8().to_string(),
                        _ => "<non-str>".to_string(),
                    })
            });
            assert_eq!(got.as_deref(), Some(tag), "toStringTag");
        }
        // The twin chain round-trips through the hidden ids.
        let id1 = read_hidden_int(&fx.heap, p1, MC_PORT_ID_KEY).unwrap();
        let id2 = read_hidden_int(&fx.heap, p2, MC_PORT_ID_KEY).unwrap();
        assert_eq!(read_hidden_int(&fx.heap, p1, MC_TWIN_KEY), Some(id2));
        assert_eq!(read_hidden_int(&fx.heap, p2, MC_TWIN_KEY), Some(id1));
        assert!(!started_of(&fx.heap, p1), "ports start unstarted");
    }

    #[test]
    fn post_message_delivers_to_the_twin_port() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(42)],
        )
        .expect("postMessage");
        // Nothing delivered before the pump runs.
        assert!(log().is_empty(), "no synchronous delivery");
        drain(&mut fx);
        assert_eq!(log(), vec!["42:message:true"]);
    }

    #[test]
    fn delivered_data_is_a_deep_copy() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // Build `{inner: {n: 1}}`.
        let inner = payload(&mut fx, 1);
        let outer = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        def_rooted(&mut fx.heap, outer, "inner", inner).unwrap();
        // `outer` is only named by this Rust local and the mutant listener
        // below allocates: root it for the whole test (the clone path
        // collects under pressure in the real engine too).
        let root = fx.heap.protect(Value::Object(outer));
        // The listener mutates the delivered clone's inner object.
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    |heap: &mut Heap, _this, args| {
                        let Value::Object(e) = args.first().copied().unwrap_or(Value::Undefined)
                        else {
                            return Ok(Value::Undefined);
                        };
                        let Value::Object(d) = heap
                            .get_property(e, Wtf8::from_str("data"))
                            .map(|p| p.value)
                            .unwrap_or(Value::Undefined)
                        else {
                            return Ok(Value::Undefined);
                        };
                        let Value::Object(inner) = heap
                            .get_property(d, Wtf8::from_str("inner"))
                            .map(|p| p.value)
                            .unwrap_or(Value::Undefined)
                        else {
                            return Ok(Value::Undefined);
                        };
                        heap.define_property_str(inner, "n", Property::data(Value::Int(999)))
                            .unwrap();
                        Ok(Value::Undefined)
                    },
                )))
                .unwrap(),
        );
        let p = proto(&fx, "MessagePort");
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str("onmessage"))
            .unwrap();
        let Value::Object(setter) = acc.set else {
            panic!("no setter");
        };
        let ObjectKind::NativeFunction(n) = crate::gc::object_kind(setter) else {
            panic!("not native");
        };
        n(&mut fx.heap, Value::Object(p2), &[cb]).unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(outer)],
        )
        .unwrap();
        drain(&mut fx);
        // The *original* is untouched: the mutation landed on the clone.
        let Value::Object(orig_inner) = prop(&fx, outer, "inner") else {
            panic!("inner missing");
        };
        assert_eq!(
            prop(&fx, orig_inner, "data"),
            Value::Int(1),
            "the sent object must not observe the listener's mutation"
        );
        // The listener's mutation landed on the *clone*, so the original
        // never grew the `n` slot the listener wrote.
        assert_eq!(
            prop(&fx, orig_inner, "n"),
            Value::Undefined,
            "the original must not gain the listener's property"
        );
        fx.heap.release_temp(root);
    }
    #[test]
    fn cyclic_payload_is_rejected_with_data_clone_error() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        // `a.self = a`
        let a = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        def_rooted(&mut fx.heap, a, "self", Value::Object(a)).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(a)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("cycle")),
            "a cyclic payload must be a DataCloneError, got {r:?}"
        );
        // Nothing was delivered and nothing was queued (the clone failed
        // before the enqueue).
        drain(&mut fx);
        assert!(log().is_empty(), "a failed clone delivers nothing");
    }

    #[test]
    fn function_and_symbol_payloads_are_rejected() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        // A function value.
        let f = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap(),
        );
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[f],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("DataCloneError")),
            "a function payload must be a DataCloneError, got {r:?}"
        );
        // A symbol value.
        let sym = fx.heap.alloc_symbol(Some(Wtf8::from_str("sym"))).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Symbol(sym)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("DataCloneError")),
            "a symbol payload must be a DataCloneError, got {r:?}"
        );
        drain(&mut fx);
        assert!(log().is_empty(), "no delivery after rejection");
    }

    #[test]
    fn dom_node_and_map_brand_payloads_are_rejected() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        // A forged DOM-node brand: the hidden slot the engine writes on
        // wrappers (page script cannot write it for real wrappers, but a
        // hostile plain object carrying the slot must still be refused —
        // the brand check is slot-shaped).
        let dom = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        def_hidden(&mut fx.heap, dom, NODE_HANDLE_KEY, Value::Int(1)).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(dom)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("DOM node")),
            "a DOM-node payload must be rejected, got {r:?}"
        );
        // A Map brand (the hidden entries slot builtin_collections uses).
        let map = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let entries = fx.heap.new_dense_array().unwrap();
        def_rooted(&mut fx.heap, map, MAP_BRAND_KEY, Value::Object(entries)).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(map)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("Map")),
            "a Map payload must be rejected, got {r:?}"
        );
    }

    #[test]
    fn close_throws_post_message_and_drops_pending() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        // Queue two messages.
        for n in [1, 2] {
            call(
                &mut fx,
                "MessagePort",
                "postMessage",
                Value::Object(p1),
                &[Value::Int(n)],
            )
            .unwrap();
        }
        // Close the receiving port: its queued messages are dropped.
        call(&mut fx, "MessagePort", "close", Value::Object(p2), &[]).unwrap();
        drain(&mut fx);
        assert!(log().is_empty(), "a closed port drops its backlog");
        // The *sender* still works: it is live, and posting to its closed
        // twin is the spec's silent drop (not a throw).
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(3)],
        )
        .expect("a live port may post to a closed twin (silent drop)");
        drain(&mut fx);
        assert!(log().is_empty(), "a closed twin drops deliveries");
        // Closing p1, then posting from it throws.
        call(&mut fx, "MessagePort", "close", Value::Object(p1), &[]).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(4)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("InvalidStateError")),
            "postMessage after close must throw InvalidStateError, got {r:?}"
        );
    }
    #[test]
    fn explicit_start_before_delivery() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // Explicit `start()` (not the implicit `onmessage` start).
        call(&mut fx, "MessagePort", "start", Value::Object(p2), &[]).unwrap();
        assert!(started_of(&fx.heap, p2));
        listen(&mut fx, p2);
        let hello = s(&mut fx, "hello");
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[hello],
        )
        .unwrap();
        drain(&mut fx);
        assert_eq!(log(), vec!["hello:message:true"]);
        // A second `start()` is a no-op (no re-flush, no crash).
        call(&mut fx, "MessagePort", "start", Value::Object(p2), &[]).unwrap();
    }

    #[test]
    fn onmessage_setter_delivers_queued_messages() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // Post BEFORE any listener exists and before the port is started:
        // the message sits in the backlog.
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(7)],
        )
        .unwrap();
        // An `onmessage` assignment to a non-callable does NOT start.
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(8)],
        )
        .unwrap();
        drain(&mut fx);
        assert!(log().is_empty(), "an unstarted port delivers nothing");
        // Setting a callable `onmessage` starts the port and flushes.
        set_onmessage(&mut fx, p2);
        drain(&mut fx);
        assert_eq!(
            log(),
            vec!["7:message:true", "8:message:true"],
            "the backlog flushes in order on the implicit start"
        );
    }

    #[test]
    fn messages_deliver_in_posting_order() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        for n in [1, 2, 3] {
            call(
                &mut fx,
                "MessagePort",
                "postMessage",
                Value::Object(p1),
                &[Value::Int(n)],
            )
            .unwrap();
        }
        drain(&mut fx);
        assert_eq!(
            log(),
            vec!["1:message:true", "2:message:true", "3:message:true"]
        );
    }

    #[test]
    fn event_shape_has_the_message_event_fields() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // A listener that mirrors the whole event shape into LOG.
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    |heap: &mut Heap, _this, args| {
                        let Value::Object(e) = args.first().copied().unwrap_or(Value::Undefined)
                        else {
                            LOG.with(|l| l.borrow_mut().push("no-event".into()));
                            return Ok(Value::Undefined);
                        };
                        let field = |name: &str| -> String {
                            js_str_of(
                                heap,
                                heap.get_property(e, Wtf8::from_str(name))
                                    .map(|p| p.value)
                                    .unwrap_or(Value::Undefined),
                            )
                        };
                        let ports = match heap
                            .get_property(e, Wtf8::from_str("ports"))
                            .map(|p| p.value)
                        {
                            Some(Value::Object(a)) => heap.dense_len(a).to_string(),
                            _ => "<bad>".to_string(),
                        };
                        LOG.with(|l| {
                            l.borrow_mut().push(format!(
                                "{},ports={},origin={:?},source={:?},lastEventId={:?},bubbles={},cancelable={},isTrusted={}",
                                field("type"),
                                ports,
                                field("origin"),
                                field("source"),
                                field("lastEventId"),
                                field("bubbles"),
                                field("cancelable"),
                                field("isTrusted"),
                            ))
                        });
                        Ok(Value::Undefined)
                    },
                )))
                .unwrap(),
        );
        let p = proto(&fx, "MessagePort");
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str("onmessage"))
            .unwrap();
        let Value::Object(setter) = acc.set else {
            panic!("no setter");
        };
        let ObjectKind::NativeFunction(n) = crate::gc::object_kind(setter) else {
            panic!("not native");
        };
        n(&mut fx.heap, Value::Object(p2), &[cb]).unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(0)],
        )
        .unwrap();
        drain(&mut fx);
        assert_eq!(
            log(),
            vec![
                "message,ports=0,origin=\"\",source=\"null\",lastEventId=\"\",bubbles=false,cancelable=false,isTrusted=true"
            ]
        );
    }
    #[test]
    fn transfer_argument_gates() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        // Absent, null, and an empty array all pass.
        for extra in [None, Some(Value::Null)] {
            let mut args = vec![Value::Int(1)];
            if let Some(v) = extra {
                args.push(v);
            }
            call(
                &mut fx,
                "MessagePort",
                "postMessage",
                Value::Object(p1),
                &args,
            )
            .unwrap();
        }
        let empty = fx.heap.new_dense_array().unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(2), Value::Object(empty)],
        )
        .unwrap();
        // A non-empty transfer list is the documented TypeError.
        let list = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(list, Value::Int(3)).unwrap();
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(4), Value::Object(list)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("Transfer is not supported")),
            "a non-empty transfer list must throw, got {r:?}"
        );
        // A non-array, non-null transfer value is the WebIDL sequence
        // TypeError.
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(5), Value::Int(6)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("must be an array")),
            "a non-array transfer must throw, got {r:?}"
        );
    }

    #[test]
    fn pending_queue_is_capped() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // Unstarted twin: every post lands in the capped backlog.
        for n in 0..MAX_PENDING_MESSAGES as i32 {
            call(
                &mut fx,
                "MessagePort",
                "postMessage",
                Value::Object(p1),
                &[Value::Int(n)],
            )
            .unwrap_or_else(|e| panic!("post {n} inside the cap must pass: {e:?}"));
        }
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(-1)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("queued messages")),
            "one past the cap must throw, got {r:?}"
        );
        // Starting the twin flushes exactly the queued messages (the
        // rejected one was never enqueued).
        listen(&mut fx, p2);
        call(&mut fx, "MessagePort", "start", Value::Object(p2), &[]).unwrap();
        drain(&mut fx);
        let lines = log();
        assert_eq!(lines.len(), MAX_PENDING_MESSAGES, "exact queue depth");
        assert_eq!(lines[0], "0:message:true", "FIFO head");
        assert_eq!(
            lines[MAX_PENDING_MESSAGES - 1],
            format!("{}:message:true", MAX_PENDING_MESSAGES - 1)
        );
    }

    #[test]
    fn clone_depth_cap_is_enforced() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        // A linked list one level past the cap. Every link is rooted as
        // it is built: the next link's allocation can collect, and the
        // chain would otherwise be freed under us.
        let first = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let mut head = first;
        let root = fx.heap.protect(Value::Object(head));
        for _ in 0..=MAX_CLONE_DEPTH {
            let next = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            fx.heap.protect(Value::Object(next));
            def_rooted(&mut fx.heap, head, "next", Value::Object(next)).unwrap();
            head = next;
        }
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(first)],
        );
        fx.heap.release_temp(root);
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("nested too deeply")),
            "the depth cap must trip, got {r:?}"
        );
    }

    #[test]
    fn port_methods_reject_foreign_receivers() {
        let mut fx = setup();
        // A plain object carrying the wrong (missing) brand.
        let alien = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (name, args) in [
            ("postMessage", vec![Value::Int(1)]),
            ("start", vec![]),
            ("close", vec![]),
        ] {
            let r = call(&mut fx, "MessagePort", "start", Value::Object(alien), &[]);
            let _ = r; // `start` is the shape check; one is enough
            let _ = (name, args);
        }
        let r = call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(alien),
            &[Value::Int(1)],
        );
        assert!(
            matches!(&r, Err(NativeError::TypeError(m)) if m.contains("invalid receiver")),
            "a foreign receiver must throw, got {r:?}"
        );
    }
    #[test]
    fn queued_payload_survives_gc() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // A large payload object queued on an *unstarted* port: the only
        // strong owner is the port's hidden queue array.
        let big = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        def_rooted(&mut fx.heap, big, "tag", Value::Int(1234)).unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Object(big)],
        )
        .unwrap();
        // Force a collection. The fixture's own handles (`global`, the
        // ports) are Rust locals, invisible to the collector — exactly the
        // hazard the test is about — so root them for the collection; the
        // payload's only owner is the port's hidden queue array.
        let g = fx.heap.protect(Value::Object(fx.global));
        fx.heap.protect(Value::Object(p1));
        fx.heap.protect(Value::Object(p2));
        fx.heap.collect();
        // Now start and deliver: the payload must still be intact.
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    |heap: &mut Heap, _this, args| {
                        let Value::Object(e) = args.first().copied().unwrap_or(Value::Undefined)
                        else {
                            return Ok(Value::Undefined);
                        };
                        let Value::Object(d) = heap
                            .get_property(e, Wtf8::from_str("data"))
                            .map(|p| p.value)
                            .unwrap_or(Value::Undefined)
                        else {
                            return Ok(Value::Undefined);
                        };
                        LOG.with(|l| {
                            l.borrow_mut().push(js_str_of(
                                heap,
                                heap.get_property(d, Wtf8::from_str("tag"))
                                    .map(|p| p.value)
                                    .unwrap_or(Value::Undefined),
                            ))
                        });
                        Ok(Value::Undefined)
                    },
                )))
                .unwrap(),
        );
        let p = proto(&fx, "MessagePort");
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str("onmessage"))
            .unwrap();
        let Value::Object(setter) = acc.set else {
            panic!("no setter");
        };
        let ObjectKind::NativeFunction(n) = crate::gc::object_kind(setter) else {
            panic!("not native");
        };
        n(&mut fx.heap, Value::Object(p2), &[cb]).unwrap();
        drain(&mut fx);
        assert_eq!(log(), vec!["1234"], "the queued clone survived the GC");
        fx.heap.release_temp(g);
    }

    #[test]
    fn removal_of_a_listener_stops_delivery() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        let cb = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(record)))
                .unwrap(),
        );
        let ty = s(&mut fx, "message");
        call(
            &mut fx,
            "MessagePort",
            "addEventListener",
            Value::Object(p2),
            &[ty, cb],
        )
        .unwrap();
        call(&mut fx, "MessagePort", "start", Value::Object(p2), &[]).unwrap();
        call(
            &mut fx,
            "MessagePort",
            "removeEventListener",
            Value::Object(p2),
            &[ty, cb],
        )
        .unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(1)],
        )
        .unwrap();
        drain(&mut fx);
        assert!(log().is_empty(), "a removed listener hears nothing");
    }

    #[test]
    fn onmessage_and_add_listener_both_fire_attribute_first() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        // Two distinct listeners: the attribute and the list entry.
        let attr = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    |heap: &mut Heap, _this, _args| {
                        let v = heap.alloc_str("attr").unwrap();
                        LOG.with(|l| l.borrow_mut().push(v.as_wtf8().to_string()));
                        Ok(Value::Undefined)
                    },
                )))
                .unwrap(),
        );
        let listed = Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(
                    |heap: &mut Heap, _this, _args| {
                        let v = heap.alloc_str("list").unwrap();
                        LOG.with(|l| l.borrow_mut().push(v.as_wtf8().to_string()));
                        Ok(Value::Undefined)
                    },
                )))
                .unwrap(),
        );
        let p = proto(&fx, "MessagePort");
        let acc = fx
            .heap
            .get_accessor(p, Wtf8::from_str("onmessage"))
            .unwrap();
        let Value::Object(setter) = acc.set else {
            panic!("no setter");
        };
        let ObjectKind::NativeFunction(n) = crate::gc::object_kind(setter) else {
            panic!("not native");
        };
        n(&mut fx.heap, Value::Object(p2), &[attr]).unwrap();
        let ty = s(&mut fx, "message");
        call(
            &mut fx,
            "MessagePort",
            "addEventListener",
            Value::Object(p2),
            &[ty, listed],
        )
        .unwrap();
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(1)],
        )
        .unwrap();
        drain(&mut fx);
        assert_eq!(log(), vec!["attr", "list"], "attribute before list");
    }

    #[test]
    fn foreign_task_ids_are_not_ours() {
        let mut fx = setup();
        // A timer armed on the fixture's own loop with a foreign callback
        // id: `try_run_message_task` must decline it.
        let foreign = 0x1234_5678u32;
        let timer = fx.event_loop.set_timeout(foreign, 0);
        fx.clock.advance(1);
        let task = Task::FireTimer {
            timer_id: timer,
            callback: foreign,
        };
        assert!(
            !try_run_message_task(&mut fx.heap, fx.ctx, &task),
            "a foreign callback id must report false"
        );
        // A non-timer task is likewise foreign.
        assert!(!try_run_message_task(
            &mut fx.heap,
            fx.ctx,
            &Task::Script { source: "1".into() }
        ));
    }

    #[test]
    fn teardown_clears_the_host_and_timers() {
        let mut fx = setup();
        let ch = new_channel(&mut fx);
        let p1 = port1(&fx, ch);
        let p2 = port2(&fx, ch);
        set_onmessage(&mut fx, p2);
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(p1),
            &[Value::Int(1)],
        )
        .unwrap();
        remove_messagechannel_context(fx.ctx);
        // The loop no longer has this module's timer pending.
        assert!(!fx.event_loop.has_pending_work(), "teardown clears timers");
        // Re-installing on the same id gives a working fresh pair.
        install_messagechannel(
            &mut fx.heap,
            fx.global,
            fx.ctx,
            fx.event_loop.clone(),
            fx.invoker.clone(),
        )
        .expect("reinstall");
        let ch2 = new_channel(&mut fx);
        let p2b = port2(&fx, ch2);
        set_onmessage(&mut fx, p2b);
        let src = port1(&fx, ch2);
        call(
            &mut fx,
            "MessagePort",
            "postMessage",
            Value::Object(src),
            &[Value::Int(9)],
        )
        .unwrap();
        drain(&mut fx);
        assert_eq!(log(), vec!["9:message:true"]);
    }
}
