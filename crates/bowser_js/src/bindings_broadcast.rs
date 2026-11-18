//! `BroadcastChannel` (HTML §9 "Web messaging"), a `bowser_js`
//! bindings island.
//!
//! `new BroadcastChannel(name)` joins a named channel. `postMessage(v)`
//! sends a **structured clone** of `v` to every *other* live channel with
//! the same name in this context; the receivers observe a `message`
//! event on the next task. Cloning reuses the `MessageChannel` island's
//! payload discipline (plain data, arrays, typed-array views,
//! `ArrayBuffer`, `Date`; cycles/depth and uncloneable brands rejected).
//!
//! # Delivery
//!
//! Each posted message arms a zero-delay timer on the receiving
//! context's [`EventLoop`](crate::event_loop::EventLoop) (ids from
//! [`FIRST_BROADCAST_CALLBACK_ID`]). The embedder chains
//! [`try_run_broadcast_task`] into `BindingRunner::try_run_task`; a
//! delivery reads the clone from the receiver's hidden queue and
//! invokes `onmessage` then the `addEventListener("message", …)` list,
//! report-and-continue on throws.
//!
//! # Storage and GC
//!
//! The Rust-side [`BcHost`] holds only the global and prototype handles
//! (both reachable from the page's global), never a handle to a channel:
//! channel identities (dense `u32`s), pending task ids, and the page's
//! event loop / invoker are all plain data. Clones and listener arrays
//! live on the channel objects themselves; live channels are rooted by a
//! hidden dense array on the global, and recovered by scanning it for a
//! hidden id at fire time (the `bindings_idb` /
//! `bindings_messagechannel` idiom). `close()` removes its entry from
//! that array so a create/close loop cannot grow it without bound.
//!
//! # Divergences (v1)
//!
//! * **Same-context only.** The channel registry is keyed by
//!   `(ContextId, name)`. Different contexts — and different tabs /
//!   worker realms — do not see each other's messages. Cross-realm
//!   delivery would require a shared handle to the other realm's heap,
//!   which this engine does not have (a `Gc<Object>` is heap-local).
//! * **Inert event objects.** There is no `MessageEvent` constructor in
//!   the engine, so listeners get an ordinary object with `data`,
//!   `type`, `target`, `currentTarget`, `origin` (the posting page's
//!   base URL, serialized), `lastEventId` (`""`), `source` (`null`),
//!   `ports` (empty), and the usual inert event flags.
//! * `onmessageerror` is stored but never fires (nothing fails to
//!   deserialize in v1; a failed clone throws at `postMessage`).
//! * `close()` is idempotent, drops queued messages and unregisters the
//!   channel (including its root in the holder array); a closed channel's
//!   `postMessage` throws `InvalidStateError` as a `TypeError` (there is
//!   no `DOMException` in the engine yet). Its `name` remains readable.
//! * Subclassing fails closed for a foreign `new.target` (the
//!   messagechannel island's rule).
//! * Caps: [`MAX_CHANNELS_PER_CONTEXT`] live channels,
//!   [`MAX_PENDING_MESSAGES`] queued deliveries per receiver, and
//!   [`MAX_NAME_BYTES`] on a channel name.
//!
//! # Wiring (orchestrator)
//!
//! `lib.rs`: `mod bindings_broadcast;`
//! `bindings.rs install_web_apis_inner` (near `install_messagechannel`):
//! `crate::bindings_broadcast::install_broadcast(heap, global, ctx,
//! event_loop.clone(), invoker.clone())?;`
//! `bindings.rs remove_context`:
//! `crate::bindings_broadcast::remove_broadcast_context(ctx);`
//! `BindingRunner::try_run_task` (after `try_run_message_task`):
//! `if crate::bindings_broadcast::try_run_broadcast_task(heap, ctx, task)
//! { return; }`

// Unwired island: the three orchestrator call sites are listed in the
// module docs above. Keep this until `bindings.rs` wiring lands.
#![allow(dead_code)]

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

/// Callback-id base, disjoint from every other island: messagechannel
/// owns `0xC000_0000`, ReadableStream `0xD000_0000`, File
/// `0xE100_0000`, Web Locks `0xF200_0000`, EventSource `0xF100_0000`.
pub const FIRST_BROADCAST_CALLBACK_ID: u32 = 0xF400_0000;

/// Live channels per context (bounds the registry and the holder array).
pub const MAX_CHANNELS_PER_CONTEXT: usize = 1024;

/// Queued messages per receiving channel.
pub const MAX_PENDING_MESSAGES: usize = 1024;

/// A channel name longer than this many UTF-8 bytes is rejected.
pub const MAX_NAME_BYTES: usize = 4096;

const BC_HOLDER_KEY: &str = "\u{0}bowser:broadcast";
const BC_HOLDER_CTX_KEY: &str = "\u{0}bowser:broadcast:holder-ctx";
const BC_CHANNELS_KEY: &str = "\u{0}bowser:broadcast:channels";
const BC_CTX_KEY: &str = "\u{0}bowser:broadcast:ctx";
const BC_ID_KEY: &str = "\u{0}bowser:broadcast:id";
const BC_NAME_KEY: &str = "\u{0}bowser:broadcast:name";
const BC_ORIGIN_KEY: &str = "\u{0}bowser:broadcast:origin";
const BC_QUEUE_KEY: &str = "\u{0}bowser:broadcast:queue";
const BC_ONMESSAGE_KEY: &str = "\u{0}bowser:broadcast:onmessage";
const BC_ONERROR_KEY: &str = "\u{0}bowser:broadcast:onmessageerror";
const BC_LISTENERS_PREFIX: &str = "\u{0}bowser:broadcast:l:";

/// One queued delivery. The clone itself lives in the receiver's hidden
/// queue at the same index (never a `Gc` handle in Rust state).
#[derive(Debug, Clone, Copy)]
struct PendingMessage {
    callback: u32,
    timer: TimerId,
}

struct ChannelState {
    pending: Vec<PendingMessage>,
}

struct BcHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    proto: Option<Gc<Object>>,
    channels: HashMap<u32, ChannelState>,
    next_channel: u32,
    next_callback: u32,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, BcHost>> = RefCell::new(HashMap::new());
    /// `(context, channel name) -> live channel ids`. Kept separate from
    /// `HOSTS` so `postMessage` can snapshot recipients without holding
    /// a borrow across heap work or JS invocation.
    static REGISTRY: RefCell<HashMap<(u32, String), Vec<u32>>> =
        RefCell::new(HashMap::new());
}

impl BcHost {
    fn next_channel(&mut self) -> u32 {
        let id = self.next_channel;
        self.next_channel = self.next_channel.wrapping_add(1);
        id
    }

    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_BROADCAST_CALLBACK_ID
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

fn def_rooted(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    let ob = heap.protect(Value::Object(obj));
    let vb = heap.protect(val);
    let r = heap.define_property_str(obj, name, Property::data(val));
    heap.release_temp(vb);
    heap.release_temp(ob);
    r.map_err(|_| oom())
}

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

fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(i) => Some(i),
            _ => None,
        },
        None => None,
    }
}

fn host<R>(ctx: u32, f: impl FnOnce(&mut BcHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("BroadcastChannel: context is gone"))
    })
}

fn holder_of(heap: &Heap, ctx: u32) -> Option<Gc<Object>> {
    let global = host(ctx, |h| h.global).ok()?;
    match heap.get_property(global, Wtf8::from_str(BC_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Some(o),
            _ => None,
        },
        None => None,
    }
}

fn holder_array(heap: &mut Heap, obj: Gc<Object>, key: &str) -> Result<Gc<Object>, NativeError> {
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(key))
        && let Value::Object(arr) = p.value
    {
        return Ok(arr);
    }
    let ob = heap.protect(Value::Object(obj));
    let arr = heap.new_dense_array().map_err(|_| oom());
    let arr = match arr {
        Ok(a) => a,
        Err(e) => {
            heap.release_temp(ob);
            return Err(e);
        }
    };
    let r = def_rooted(heap, obj, key, Value::Object(arr));
    heap.release_temp(ob);
    r?;
    Ok(arr)
}

fn find_channel(heap: &Heap, ctx: u32, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx)?;
    let Value::Object(arr) = heap
        .get_property(holder, Wtf8::from_str(BC_CHANNELS_KEY))?
        .value
    else {
        return None;
    };
    for i in 0..heap.dense_len(arr) {
        if let Some(Value::Object(obj)) = heap.dense_get(arr, i)
            && read_hidden_int(heap, obj, BC_ID_KEY) == Some(id as i32)
        {
            return Some(obj);
        }
    }
    None
}

fn root_channel(heap: &mut Heap, ctx: u32, channel: Gc<Object>) -> Result<(), NativeError> {
    let holder =
        holder_of(heap, ctx).ok_or_else(|| err_type("BroadcastChannel: context is gone"))?;
    let arr = holder_array(heap, holder, BC_CHANNELS_KEY)?;
    let cb = heap.protect(Value::Object(channel));
    let ab = heap.protect(Value::Object(arr));
    let r = heap.dense_push(arr, Value::Object(channel));
    heap.release_temp(ab);
    heap.release_temp(cb);
    r.map_err(|_| oom())
}

/// Remove a closed channel from the global holder array. The array is
/// rebuilt (rather than spliced) because dense arrays expose only push
/// and indexed writes; the channel is no longer registered by this point,
/// so nothing can observe a half-updated array.
fn unroot_channel(heap: &mut Heap, ctx: u32, id: u32) -> Result<(), NativeError> {
    let holder =
        holder_of(heap, ctx).ok_or_else(|| err_type("BroadcastChannel: context is gone"))?;
    let arr = match heap
        .get_property(holder, Wtf8::from_str(BC_CHANNELS_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(a)) => a,
        _ => return Ok(()),
    };
    let ab = heap.protect(Value::Object(arr));
    let kept: Vec<Value> = (0..heap.dense_len(arr))
        .filter_map(|i| heap.dense_get(arr, i))
        .filter(|v| match v {
            Value::Object(o) => read_hidden_int(heap, *o, BC_ID_KEY) != Some(id as i32),
            _ => true,
        })
        .collect();
    let fresh = heap.new_dense_array().map_err(|_| oom())?;
    let fb = heap.protect(Value::Object(fresh));
    let result = (|| -> Result<(), NativeError> {
        for v in kept {
            heap.dense_push(fresh, v).map_err(|_| oom())?;
        }
        def_rooted(heap, holder, BC_CHANNELS_KEY, Value::Object(fresh))
    })();
    heap.release_temp(fb);
    heap.release_temp(ab);
    result
}

/// Check only the hidden-slot brand. Used by accessors, `close()` and
/// listener registration, which must keep working on a closed channel.
fn channel_brand_of(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    let Some(ctx) = read_hidden_int(heap, obj, BC_CTX_KEY).filter(|i| *i >= 0) else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    let Some(id) = read_hidden_int(heap, obj, BC_ID_KEY).filter(|i| *i >= 0) else {
        return Err(err_type(format!("{what} called with invalid receiver")));
    };
    Ok((ctx as u32, id as u32))
}

/// Check the brand, liveness, and that the receiver *is* the registered
/// channel object. A forged object copying another channel's hidden slots
/// must not be able to post as that channel.
fn channel_of(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let (ctx, id) = channel_brand_of(heap, this, what)?;
    let Value::Object(obj) = this else {
        unreachable!("channel_brand_of requires an object")
    };
    let live = host(ctx, |h| h.channels.contains_key(&id)).unwrap_or(false)
        && find_channel(heap, ctx, id) == Some(obj);
    if live {
        Ok((ctx, id))
    } else {
        Err(err_type(format!("{what} called on a closed channel")))
    }
}

fn ctor_ctx(heap: &mut Heap, this: Value) -> Result<u32, NativeError> {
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

fn ctor_proto(heap: &Heap, ctx: u32) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    host(ctx, |h| h.proto).ok().flatten()
}

fn install_ctor(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: u32,
    methods: &[(&str, NativeFn)],
    accessors: &[(&str, NativeFn, NativeFn)],
) -> Result<Gc<Object>, ApiError> {
    let ctor = crate::builtin_reflect_proxy::new_native_constructor(
        heap,
        "BroadcastChannel",
        n_broadcast_ctor,
        1,
    )
    .map_err(|_| ApiError::OutOfMemory)?;
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            for (name, f) in methods {
                def_native(heap, proto, name, *f)?;
            }
            let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
            let tag_str = heap.alloc_str("[object BroadcastChannel]")?;
            heap.define_property_key(
                proto,
                PropKey::Symbol(sym),
                Property {
                    value: Value::Str(tag_str),
                    writable: false,
                    enumerable: false,
                    configurable: true,
                },
            )?;
            for (name, get, set) in accessors {
                def_accessor(heap, proto, name, *get, *set)?;
            }
            def_rooted(heap, proto, "constructor", Value::Object(ctor)).map_err(|_| AllocError)?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx as i32)))?;
        heap.define_property_str(
            global,
            "BroadcastChannel",
            Property::data(Value::Object(ctor)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(proto)
}

/// Install `BroadcastChannel` on a page global. Called once per context
/// from `install_web_apis_inner`; the invoker and clock are borrowed
/// from the page's `WebApis`.
pub fn install_broadcast(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    let holder = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        def_hidden(heap, global, BC_HOLDER_KEY, Value::Object(holder)).map_err(|_| AllocError)?;
        def_hidden(heap, holder, BC_HOLDER_CTX_KEY, Value::Int(ctx.0 as i32))
            .map_err(|_| AllocError)?;
        Ok::<(), AllocError>(())
    })?;
    let proto = install_ctor(
        heap,
        global,
        ctx.0,
        &[
            ("postMessage", n_post_message),
            ("close", n_close),
            ("addEventListener", n_add_listener),
            ("removeEventListener", n_remove_listener),
        ],
        &[
            ("name", n_name_get, n_readonly_set),
            ("onmessage", n_onmessage_get, n_onmessage_set),
            ("onmessageerror", n_onerror_get, n_onerror_set),
        ],
    )?;
    let pb = heap.protect(Value::Object(proto));
    let gb = heap.protect(Value::Object(global));
    let r = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        if hosts.contains_key(&ctx.0) {
            return Ok(());
        }
        hosts.insert(
            ctx.0,
            BcHost {
                event_loop,
                invoker,
                global,
                proto: Some(proto),
                channels: HashMap::new(),
                next_channel: 0,
                next_callback: FIRST_BROADCAST_CALLBACK_ID,
            },
        );
        Ok(())
    });
    heap.release_temp(gb);
    heap.release_temp(pb);
    r
}

/// Drop every channel registered for `ctx` and cancel pending
/// deliveries. Call from `remove_context`.
pub fn remove_broadcast_context(ctx: ContextId) {
    let ids = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let Some(h) = hosts.remove(&ctx.0) else {
            return Vec::new();
        };
        let mut ids = Vec::new();
        for (id, state) in h.channels {
            for p in state.pending {
                h.event_loop.clear_timeout(p.timer);
            }
            ids.push(id);
        }
        ids
    });
    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.retain(|(c, _), list| {
            if *c != ctx.0 {
                return true;
            }
            list.retain(|id| !ids.contains(id));
            !list.is_empty()
        });
    });
}

/// `new BroadcastChannel(name)`: mint the channel, register it under its
/// name, and root it on the global holder.
fn n_broadcast_ctor(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_ctx(heap, this)?;
    let Some(name) = args.first() else {
        return Err(err_type(
            "Failed to construct 'BroadcastChannel': 1 argument required",
        ));
    };
    let name = match name {
        Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
        Value::Undefined => "undefined".to_owned(),
        Value::Null => "null".to_owned(),
        _ => crate::builtin_object_array::to_string_js_str(heap, *name)?
            .as_wtf8()
            .to_utf8_lossy()
            .into_owned(),
    };
    if name.len() > MAX_NAME_BYTES {
        return Err(err_type("BroadcastChannel: channel name is too long"));
    }
    let origin = host(ctx, |h| {
        crate::bindings::apis_rc(heap, Value::Object(h.global))
            .ok()
            .map(|apis| apis.borrow().base_url.serialize())
            .unwrap_or_default()
    })?;
    let id = host(ctx, |h| {
        if h.channels.len() >= MAX_CHANNELS_PER_CONTEXT {
            return None;
        }
        let id = h.next_channel();
        h.channels.insert(
            id,
            ChannelState {
                pending: Vec::new(),
            },
        );
        Some(id)
    })?
    .ok_or_else(|| err_type("BroadcastChannel: too many live channels"))?;
    let proto = ctor_proto(heap, ctx);
    let pb = heap.protect(proto.map(Value::Object).unwrap_or(Value::Undefined));
    let channel = heap.alloc_object(Object::new(ObjectKind::Ordinary));
    let channel = match channel {
        Ok(c) => c,
        Err(e) => {
            heap.release_temp(pb);
            host(ctx, |h| {
                h.channels.remove(&id);
            })
            .ok();
            return Err(e.into());
        }
    };
    let built = with_temp_root(heap, Value::Object(channel), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(channel, Value::Object(p));
        }
        def_hidden(heap, channel, CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, channel, BC_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, channel, BC_ID_KEY, Value::Int(id as i32))?;
        let origin_val = def_str(heap, &origin)?;
        def_hidden(heap, channel, BC_ORIGIN_KEY, origin_val)?;
        let name_val = def_str(heap, &name)?;
        def_hidden(heap, channel, BC_NAME_KEY, name_val)?;
        def_hidden(heap, channel, BC_ONMESSAGE_KEY, Value::Null)?;
        def_hidden(heap, channel, BC_ONERROR_KEY, Value::Null)?;
        let queue = heap.new_dense_array()?;
        def_hidden(heap, channel, BC_QUEUE_KEY, Value::Object(queue))?;
        Ok::<(), NativeError>(())
    });
    heap.release_temp(pb);
    if let Err(e) = built {
        host(ctx, |h| {
            h.channels.remove(&id);
        })
        .ok();
        return Err(e);
    }
    if let Err(e) = root_channel(heap, ctx, channel) {
        host(ctx, |h| {
            h.channels.remove(&id);
        })
        .ok();
        return Err(e);
    }
    REGISTRY.with(|r| {
        r.borrow_mut().entry((ctx, name)).or_default().push(id);
    });
    Ok(Value::Object(channel))
}

fn def_str(heap: &mut Heap, s: &str) -> Result<Value, NativeError> {
    let text = heap.alloc_str(s)?;
    Ok(Value::Str(text))
}

fn n_name_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let _ = channel_brand_of(heap, this, "name")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    Ok(heap
        .get_property(obj, Wtf8::from_str(BC_NAME_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined))
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn n_onmessage_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("onmessage called with invalid receiver"));
    };
    Ok(heap
        .get_property(obj, Wtf8::from_str(BC_ONMESSAGE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

fn n_onerror_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("onmessageerror called with invalid receiver"));
    };
    Ok(heap
        .get_property(obj, Wtf8::from_str(BC_ONERROR_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

fn n_onmessage_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = channel_brand_of(heap, this, "onmessage")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    let mut v = args.first().copied().unwrap_or(Value::Null);
    // `[TreatNonObjectAsNull]`: assigning a non-callable clears the
    // handler rather than leaving a previous one armed.
    if !matches!(v, Value::Null | Value::Undefined)
        && !crate::builtin_object_array::is_callable(heap, v)
    {
        v = Value::Null;
    }
    def_rooted(heap, obj, BC_ONMESSAGE_KEY, v)?;
    Ok(Value::Undefined)
}

fn n_onerror_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = channel_brand_of(heap, this, "onmessageerror")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    let mut v = args.first().copied().unwrap_or(Value::Null);
    // `[TreatNonObjectAsNull]`: assigning a non-callable clears the
    // handler rather than leaving a previous one armed.
    if !matches!(v, Value::Null | Value::Undefined)
        && !crate::builtin_object_array::is_callable(heap, v)
    {
        v = Value::Null;
    }
    def_rooted(heap, obj, BC_ONERROR_KEY, v)?;
    Ok(Value::Undefined)
}

/// `BroadcastChannel.prototype.postMessage(message)`: clone `message`
/// and queue a `message` event on every other live channel with the
/// same name in this context.
fn n_post_message(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = channel_of(heap, this, "postMessage")?;
    let message = args.first().copied().unwrap_or(Value::Undefined);
    let recipients = REGISTRY.with(|r| {
        r.borrow().iter().find_map(|((c, name), ids)| {
            if *c == ctx && ids.contains(&id) {
                Some((name.clone(), ids.clone()))
            } else {
                None
            }
        })
    });
    let Some((_name, ids)) = recipients else {
        // Even with no recipients the message is serialized first, so an
        // uncloneable payload must still throw (Chrome parity).
        crate::bindings_messagechannel::clone_message_payload(heap, message)?;
        return Ok(Value::Undefined);
    };
    let targets: Vec<u32> = ids
        .into_iter()
        .filter(|other| *other != id && find_channel(heap, ctx, *other).is_some())
        .collect();
    // Every cloned payload is a heap-backed `Value` while the later clones
    // and events are allocated. Root them all up front; the receiver's
    // hidden queue takes over as their owner at delivery time.
    let msg_root = heap.protect(message);
    let mut clones = Vec::with_capacity(targets.len().max(1));
    let mut roots = Vec::with_capacity(targets.len().max(1));
    for _ in 0..targets.len().max(1) {
        let clone = match crate::bindings_messagechannel::clone_message_payload(heap, message) {
            Ok(v) => v,
            Err(e) => {
                for r in roots {
                    heap.release_temp(r);
                }
                heap.release_temp(msg_root);
                return Err(e);
            }
        };
        roots.push(heap.protect(clone));
        clones.push(clone);
    }
    // A clone per recipient (a shared object would let one receiver's
    // mutations leak into another's event, unlike the spec).
    let result = (|| -> Result<(), NativeError> {
        for (other, clone) in targets.into_iter().zip(clones) {
            let Some(target) = find_channel(heap, ctx, other) else {
                continue;
            };
            let cb = host(ctx, |h| h.next_callback())?;
            let queue = heap
                .get_property(target, Wtf8::from_str(BC_QUEUE_KEY))
                .and_then(|p| match p.value {
                    Value::Object(o) => Some(o),
                    _ => None,
                })
                .ok_or_else(|| err_type("BroadcastChannel: channel is closed"))?;
            let qb = heap.protect(Value::Object(queue));
            let timer = host(ctx, |h| h.event_loop.set_timeout(cb, 0))?;
            let recorded = host(ctx, |h| {
                let st = h.channels.get_mut(&other)?;
                if st.pending.len() >= MAX_PENDING_MESSAGES {
                    return None;
                }
                st.pending.push(PendingMessage {
                    callback: cb,
                    timer,
                });
                Some(())
            })?;
            heap.release_temp(qb);
            if recorded.is_none() {
                host(ctx, |h| h.event_loop.clear_timeout(timer)).ok();
                return Err(err_type("BroadcastChannel: too many queued messages"));
            }
            // The cloned payload is kept in the hidden queue, index-aligned
            // with `pending`. Rooted by the receiver's queue array.
            let push = heap.dense_push(queue, clone);
            if let Err(e) = push {
                host(ctx, |h| {
                    if let Some(st) = h.channels.get_mut(&other) {
                        st.pending.pop();
                    }
                    h.event_loop.clear_timeout(timer);
                })
                .ok();
                return Err(e);
            }
        }
        Ok(())
    })();
    for r in roots {
        heap.release_temp(r);
    }
    heap.release_temp(msg_root);
    result?;
    Ok(Value::Undefined)
}

/// `close()`: unregister the channel, drop its pending deliveries and
/// empty its queue. Further `postMessage` calls on the object throw.
fn n_close(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = channel_brand_of(heap, this, "close")?;
    let Value::Object(obj) = this else {
        unreachable!("channel_brand_of requires an object")
    };
    let found = find_channel(heap, ctx, id);
    if found.is_some() && found != Some(obj) {
        return Err(err_type("close called with invalid receiver"));
    }
    if found.is_none() {
        return Ok(Value::Undefined); // idempotent
    }
    let timers = host(ctx, |h| {
        let st = h.channels.remove(&id);
        st.map(|s| s.pending.into_iter().map(|p| p.timer).collect::<Vec<_>>())
            .unwrap_or_default()
    })?;
    for t in timers {
        host(ctx, |h| h.event_loop.clear_timeout(t)).ok();
    }
    REGISTRY.with(|r| {
        let mut r = r.borrow_mut();
        r.retain(|_, ids| {
            ids.retain(|i| *i != id);
            !ids.is_empty()
        });
    });
    unroot_channel(heap, ctx, id)?;
    if let Value::Object(obj) = this {
        let queue = heap
            .get_property(obj, Wtf8::from_str(BC_QUEUE_KEY))
            .and_then(|p| match p.value {
                Value::Object(q) => Some(q),
                _ => None,
            });
        if let Some(_q) = queue {
            let fresh = heap.new_dense_array();
            if let Ok(fresh) = fresh {
                let _ = def_rooted(heap, obj, BC_QUEUE_KEY, Value::Object(fresh));
            }
        }
    }
    Ok(Value::Undefined)
}

fn make_message_event(
    heap: &mut Heap,
    target: Gc<Object>,
    data: Value,
    origin: Value,
) -> Result<Gc<Object>, NativeError> {
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let eb = heap.protect(Value::Object(event));
    let db = heap.protect(data);
    let ob = heap.protect(origin);
    let result = with_temp_root(heap, Value::Object(event), |heap| {
        def_rooted(heap, event, "data", data)?;
        let type_val = def_str(heap, "message")?;
        def_rooted(heap, event, "type", type_val)?;
        def_rooted(heap, event, "target", Value::Object(target))?;
        def_rooted(heap, event, "currentTarget", Value::Object(target))?;
        def_rooted(heap, event, "origin", origin)?;
        let empty = def_str(heap, "")?;
        def_rooted(heap, event, "lastEventId", empty)?;
        def_rooted(heap, event, "source", Value::Null)?;
        let ports = heap.new_dense_array()?;
        def_rooted(heap, event, "ports", Value::Object(ports))?;
        def_rooted(heap, event, "bubbles", Value::Bool(false))?;
        def_rooted(heap, event, "cancelable", Value::Bool(false))?;
        def_rooted(heap, event, "defaultPrevented", Value::Bool(false))?;
        def_rooted(heap, event, "isTrusted", Value::Bool(true))?;
        def_rooted(heap, event, "eventPhase", Value::Int(0))?;
        let noop = native(heap, n_noop)?;
        def_rooted(heap, event, "preventDefault", noop)?;
        def_rooted(heap, event, "stopPropagation", noop)?;
        Ok::<(), NativeError>(())
    });
    heap.release_temp(ob);
    heap.release_temp(db);
    heap.release_temp(eb);
    result?;
    Ok(event)
}

fn native(heap: &mut Heap, f: NativeFn) -> Result<Value, NativeError> {
    let fn_obj = heap.alloc_object(Object::new(ObjectKind::NativeFunction(f)))?;
    Ok(Value::Object(fn_obj))
}

fn n_noop(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `addEventListener(type, callback)` — the `message` type is queued
/// alongside `onmessage`; unknown types are accepted and never fired.
fn n_add_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = channel_brand_of(heap, this, "addEventListener")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    let ty = args
        .first()
        .map(|v| crate::bindings::arg_to_string(heap, *v))
        .transpose()?
        .unwrap_or_default();
    if ty != "message" {
        return Ok(Value::Undefined);
    }
    let Some(cb) = args.get(1).copied() else {
        return Err(err_type("addEventListener: 2 arguments required"));
    };
    if !crate::builtin_object_array::is_callable(heap, cb) {
        return Ok(Value::Undefined);
    }
    let key = format!("{BC_LISTENERS_PREFIX}message");
    let arr = heap
        .get_property(obj, Wtf8::from_str(&key))
        .and_then(|p| match p.value {
            Value::Object(a) => Some(a),
            _ => None,
        });
    let arr = match arr {
        Some(a) => a,
        None => heap.new_dense_array().map_err(|_| oom())?,
    };
    let ab = heap.protect(Value::Object(arr));
    let mut present = false;
    for i in 0..heap.dense_len(arr) {
        if heap.dense_get(arr, i) == Some(cb) {
            present = true;
            break;
        }
    }
    if !present {
        heap.dense_push(arr, cb).map_err(|_| oom())?;
    }
    heap.release_temp(ab);
    let _ = def_rooted(heap, obj, &key, Value::Object(arr));
    Ok(Value::Undefined)
}

fn n_remove_listener(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = channel_brand_of(heap, this, "removeEventListener")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    let ty = args
        .first()
        .map(|v| crate::bindings::arg_to_string(heap, *v))
        .transpose()?
        .unwrap_or_default();
    if ty != "message" {
        return Ok(Value::Undefined);
    }
    let Some(cb) = args.get(1).copied() else {
        return Err(err_type("removeEventListener: 2 arguments required"));
    };
    let key = format!("{BC_LISTENERS_PREFIX}message");
    let Some(Value::Object(arr)) = heap
        .get_property(obj, Wtf8::from_str(&key))
        .map(|p| p.value)
    else {
        return Ok(Value::Undefined);
    };
    let ab = heap.protect(Value::Object(arr));
    let kept: Vec<Value> = (0..heap.dense_len(arr))
        .filter_map(|i| heap.dense_get(arr, i))
        .filter(|v| *v != cb)
        .collect();
    if let Ok(fresh) = heap.new_dense_array() {
        let fb = heap.protect(Value::Object(fresh));
        for v in kept {
            if heap.dense_push(fresh, v).is_err() {
                break;
            }
        }
        heap.release_temp(fb);
        let _ = def_rooted(heap, obj, &key, Value::Object(fresh));
    }
    heap.release_temp(ab);
    Ok(Value::Undefined)
}

/// Run one event-loop task if its callback id belongs to this module.
/// Chained from `BindingRunner::try_run_task` after
/// `try_run_message_task`. Returns `false` for foreign ids.
pub fn try_run_broadcast_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    let found = host(ctx.0, |h| {
        let mut hit = None;
        for (id, st) in h.channels.iter_mut() {
            if let Some(index) = st.pending.iter().position(|p| p.callback == callback) {
                st.pending.remove(index);
                hit = Some((*id, index, h.invoker.clone(), h.event_loop.clone()));
                break;
            }
        }
        hit
    });
    let Ok(Some((id, index, invoker, event_loop))) = found else {
        return false;
    };
    let Some(channel) = find_channel(heap, ctx.0, id) else {
        return true;
    };
    let Some(Value::Object(queue)) = heap
        .get_property(channel, Wtf8::from_str(BC_QUEUE_KEY))
        .map(|p| p.value)
    else {
        return true;
    };
    let len = heap.dense_len(queue);
    if index as u64 >= len {
        return true;
    }
    let mut data = Value::Undefined;
    let mut kept = Vec::with_capacity(len as usize);
    for i in 0..len {
        let v = heap.dense_get(queue, i).unwrap_or(Value::Undefined);
        if i == index as u64 {
            data = v;
        } else {
            kept.push(v);
        }
    }
    let fresh = match heap.new_dense_array() {
        Ok(f) => f,
        Err(_) => return true,
    };
    let fb = heap.protect(Value::Object(fresh));
    for v in kept {
        if heap.dense_push(fresh, v).is_err() {
            break;
        }
    }
    heap.release_temp(fb);
    let _ = def_rooted(heap, channel, BC_QUEUE_KEY, Value::Object(fresh));
    let db = heap.protect(data);
    let Ok(event) = make_message_event(
        heap,
        channel,
        data,
        heap.get_property(channel, Wtf8::from_str(BC_ORIGIN_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Null),
    ) else {
        heap.release_temp(db);
        return true;
    };
    let eb = heap.protect(Value::Object(event));
    let attribute = heap
        .get_property(channel, Wtf8::from_str(BC_ONMESSAGE_KEY))
        .map(|p| p.value)
        .filter(|v| crate::builtin_object_array::is_callable(heap, *v));
    let mut listed = Vec::new();
    let key = format!("{BC_LISTENERS_PREFIX}message");
    if let Some(Value::Object(arr)) = heap
        .get_property(channel, Wtf8::from_str(&key))
        .map(|p| p.value)
    {
        for i in 0..heap.dense_len(arr) {
            if let Some(v) = heap.dense_get(arr, i)
                && crate::builtin_object_array::is_callable(heap, v)
            {
                listed.push(v);
            }
        }
    }
    for cb in attribute.into_iter().chain(listed) {
        let ev = Value::Object(event);
        if let Err(msg) = invoker
            .borrow()
            .call(heap, cb, Value::Object(channel), &[ev])
        {
            event_loop.console_log(ConsoleLevel::Error, &[&msg.0]);
        }
    }
    heap.release_temp(eb);
    heap.release_temp(db);
    true
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;
    use crate::gc::object_kind;

    const CTX: u32 = 1966;

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_broadcast_context(self.ctx);
        }
    }

    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
    }

    impl JsInvoker for FakeInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            func: Value,
            this: Value,
            args: &[Value],
        ) -> Result<Value, InvokeError> {
            self.calls.borrow_mut().push((func, this, args.to_vec()));
            if let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = object_kind(o)
            {
                return f(heap, this, args).map_err(|e| InvokeError(format!("{e:?}")));
            }
            Ok(Value::Undefined)
        }
    }

    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            assert!(try_run_broadcast_task(self.heap, self.ctx, &task));
        }
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(CTX as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        let ctx = ContextId(CTX);
        install_broadcast(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    fn str_val(fx: &mut Fx, s: &str) -> Value {
        Value::Str(fx.heap.alloc_str(s).unwrap())
    }

    fn ctor(fx: &mut Fx) -> Gc<Object> {
        match fx
            .heap
            .get_property(fx.global, Wtf8::from_str("BroadcastChannel"))
        {
            Some(Property {
                value: Value::Object(o),
                ..
            }) => o,
            other => panic!("BroadcastChannel ctor missing: {other:?}"),
        }
    }

    fn new_channel(fx: &mut Fx, name: &str) -> Value {
        let ctor = ctor(fx);
        crate::vm::set_new_target(Some(Value::Object(ctor)));
        let ObjectKind::NativeFunction(f) = object_kind(ctor) else {
            panic!("ctor not native")
        };
        let name_val = str_val(fx, name);
        let result = f(&mut fx.heap, Value::Undefined, &[name_val]);
        crate::vm::set_new_target(None);
        result.unwrap()
    }

    fn call(fx: &mut Fx, channel: Value, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let Value::Object(o) = channel else {
            panic!("not an object")
        };
        let found = crate::builtin_object_array::walk_proto_chain(&fx.heap, o, |cur| {
            fx.heap
                .get_property(cur, Wtf8::from_str(name))
                .map(|p| p.value)
        });
        let Some(Value::Object(f)) = found else {
            panic!("{name} missing: {found:?}")
        };
        let ObjectKind::NativeFunction(f) = object_kind(f) else {
            panic!("{name} is not native");
        };
        f(&mut fx.heap, channel, args)
    }

    // Property resolution the way a page sees it: own data first, then
    // the prototype chain; accessors are invoked with the real receiver.
    fn prop(fx: &mut Fx, obj: Value, name: &str) -> Value {
        let Value::Object(o) = obj else {
            panic!("not an object")
        };
        if let Some(v) = crate::builtin_object_array::walk_proto_chain(&fx.heap, o, |cur| {
            fx.heap
                .get_property(cur, Wtf8::from_str(name))
                .map(|p| p.value)
        }) {
            return v;
        }
        if let Some(acc) = crate::builtin_object_array::walk_proto_chain(&fx.heap, o, |cur| {
            fx.heap.get_accessor(cur, Wtf8::from_str(name))
        }) {
            return crate::builtin_object_array::call_function(&mut fx.heap, acc.get, obj, &[])
                .unwrap_or(Value::Undefined);
        }
        Value::Undefined
    }

    fn set_prop(fx: &mut Fx, obj: Value, name: &str, value: Value) {
        let Value::Object(o) = obj else {
            panic!("not an object")
        };
        let acc = crate::builtin_object_array::walk_proto_chain(&fx.heap, o, |cur| {
            fx.heap.get_accessor(cur, Wtf8::from_str(name))
        })
        .unwrap_or_else(|| panic!("{name} accessor missing"));
        crate::builtin_object_array::call_function(&mut fx.heap, acc.set, obj, &[value]).unwrap();
    }

    fn drain(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    fn log(fx: &Fx) -> Vec<(Value, Value)> {
        fx.invoker
            .borrow()
            .calls
            .borrow()
            .iter()
            .map(|(_, this, args)| (*this, args.first().copied().unwrap_or(Value::Undefined)))
            .collect()
    }

    #[test]
    fn surface_and_name_reflection() {
        let mut fx = setup();
        let ch = new_channel(&mut fx, "news");
        let want_name = str_val(&mut fx, "news");
        assert_eq!(prop(&mut fx, ch, "name"), want_name);
        let ctor_val = prop(&mut fx, ch, "constructor");
        let want_ctor = str_val(&mut fx, "BroadcastChannel");
        assert_eq!(prop(&mut fx, ctor_val, "name"), want_ctor);
        assert!(matches!(prop(&mut fx, ch, "onmessage"), Value::Null));
        assert!(matches!(
            prop(&mut fx, ch, "addEventListener"),
            Value::Object(_)
        ));
    }

    #[test]
    fn non_callable_onmessage_clears_the_previous_handler() {
        let mut fx = setup();
        let ch = new_channel(&mut fx, "news");
        let handler = native(&mut fx.heap, |_h, _t, _a| Ok(Value::Undefined)).unwrap();
        set_prop(&mut fx, ch, "onmessage", handler);
        assert_eq!(prop(&mut fx, ch, "onmessage"), handler);
        set_prop(&mut fx, ch, "onmessage", Value::Int(7));
        assert_eq!(prop(&mut fx, ch, "onmessage"), Value::Null);
    }

    #[test]
    fn missing_name_is_a_type_error() {
        let mut fx = setup();
        let ctor = ctor(&mut fx);
        crate::vm::set_new_target(Some(Value::Object(ctor)));
        let ObjectKind::NativeFunction(f) = object_kind(ctor) else {
            panic!("ctor not native")
        };
        assert!(f(&mut fx.heap, Value::Undefined, &[]).is_err());
        crate::vm::set_new_target(None);
    }

    #[test]
    fn same_name_delivers_to_other_channels_only() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "news");
        let b = new_channel(&mut fx, "news");
        let c = new_channel(&mut fx, "other");
        let cb = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        for ch in [a, b, c] {
            let event_name = str_val(&mut fx, "message");
            call(
                &mut fx,
                ch,
                "addEventListener",
                &[event_name, Value::Object(cb)],
            )
            .unwrap();
        }
        call(&mut fx, a, "postMessage", &[Value::Int(42)]).unwrap();
        assert!(log(&fx).is_empty(), "delivery must be async");
        drain(&mut fx);
        let seen = log(&fx);
        assert_eq!(seen.len(), 1, "only one peer receives");
        assert_eq!(seen[0].0, b, "receiver is the other channel");
        assert_eq!(prop(&mut fx, seen[0].1, "data"), Value::Int(42));
        let want_type = str_val(&mut fx, "message");
        assert_eq!(prop(&mut fx, seen[0].1, "type"), want_type);
    }

    #[test]
    fn structured_clone_is_isolated_from_sender_mutation() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "n");
        let b = new_channel(&mut fx, "n");
        let cb = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        let event_name = str_val(&mut fx, "message");
        call(
            &mut fx,
            b,
            "addEventListener",
            &[event_name, Value::Object(cb)],
        )
        .unwrap();
        // A page-built array has ordinary enumerable index properties;
        // the cloner copies those (dense side-table entries are not
        // enumerable own properties).
        let payload = fx.heap.new_dense_array().unwrap();
        fx.heap
            .define_property_str(payload, "0", Property::data(Value::Int(1)))
            .unwrap();
        fx.heap
            .define_property_str(payload, "1", Property::data(Value::Int(2)))
            .unwrap();
        call(&mut fx, a, "postMessage", &[Value::Object(payload)]).unwrap();
        fx.heap
            .define_property_str(payload, "0", Property::data(Value::Int(9)))
            .unwrap();
        drain(&mut fx);
        let event = log(&fx)[0].1;
        let data = prop(&mut fx, event, "data");
        let Value::Object(arr) = data else {
            panic!("cloned data is not an array")
        };
        assert_eq!(prop(&mut fx, Value::Object(arr), "0"), Value::Int(1));
        assert_eq!(prop(&mut fx, Value::Object(arr), "1"), Value::Int(2));
    }

    #[test]
    fn onmessage_and_listeners_both_fire_in_order() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "n");
        let b = new_channel(&mut fx, "n");
        let cb = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        let event_name = str_val(&mut fx, "message");
        call(
            &mut fx,
            b,
            "addEventListener",
            &[event_name, Value::Object(cb)],
        )
        .unwrap();
        set_prop(&mut fx, b, "onmessage", Value::Object(cb));
        call(&mut fx, a, "postMessage", &[Value::Int(1)]).unwrap();
        drain(&mut fx);
        assert_eq!(log(&fx).len(), 2, "onmessage then addEventListener");
    }

    #[test]
    fn close_stops_delivery_and_later_posts_throw() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "n");
        let b = new_channel(&mut fx, "n");
        let cb = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        for ch in [a, b] {
            let event_name = str_val(&mut fx, "message");
            call(
                &mut fx,
                ch,
                "addEventListener",
                &[event_name, Value::Object(cb)],
            )
            .unwrap();
        }
        call(&mut fx, a, "postMessage", &[Value::Int(1)]).unwrap();
        call(&mut fx, b, "close", &[]).unwrap();
        drain(&mut fx);
        assert!(log(&fx).is_empty(), "closed channel receives nothing");
        assert!(call(&mut fx, b, "postMessage", &[Value::Int(2)]).is_err());
        assert!(
            call(&mut fx, b, "close", &[]).is_ok(),
            "close is idempotent"
        );
        assert_eq!(prop(&mut fx, b, "name"), str_val(&mut fx, "n"));
    }

    #[test]
    fn close_unroots_channel_from_the_holder() {
        let mut fx = setup();
        let live = new_channel(&mut fx, "live");
        let mut closed_ids = Vec::new();
        for _ in 0..3 {
            let ch = new_channel(&mut fx, "gone");
            let Value::Object(o) = ch else { unreachable!() };
            closed_ids.push(read_hidden_int(&fx.heap, o, BC_ID_KEY).unwrap() as u32);
            call(&mut fx, ch, "close", &[]).unwrap();
        }
        let holder = holder_of(&fx.heap, CTX).unwrap();
        let arr = match fx
            .heap
            .get_property(holder, Wtf8::from_str(BC_CHANNELS_KEY))
            .unwrap()
            .value
        {
            Value::Object(a) => a,
            v => panic!("holder array missing: {v:?}"),
        };
        assert_eq!(
            fx.heap.dense_len(arr),
            1,
            "closed channels must not accumulate"
        );
        for id in closed_ids {
            assert!(find_channel(&fx.heap, CTX, id).is_none());
        }
        assert!(call(&mut fx, live, "postMessage", &[Value::Int(1)]).is_ok());
    }

    #[test]
    fn post_message_validates_payload_without_recipients() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "solo");
        let func = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        assert!(call(&mut fx, a, "postMessage", &[Value::Object(func)]).is_err());
    }

    #[test]
    fn forged_receiver_cannot_post_as_another_channel() {
        let mut fx = setup();
        let live = new_channel(&mut fx, "n");
        let Value::Object(src) = live else {
            unreachable!()
        };
        let fake = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap.set_prototype(fake, fx.heap.get(src).prototype);
        for key in [BC_CTX_KEY, BC_ID_KEY] {
            let v = fx
                .heap
                .get_property(src, Wtf8::from_str(key))
                .unwrap()
                .value;
            fx.heap
                .define_property_str(fake, key, Property::data(v))
                .unwrap();
        }
        assert!(
            call(
                &mut fx,
                Value::Object(fake),
                "postMessage",
                &[Value::Int(1)]
            )
            .is_err()
        );
    }

    #[test]
    fn teardown_cancels_pending_delivery() {
        let mut fx = setup();
        let a = new_channel(&mut fx, "n");
        let b = new_channel(&mut fx, "n");
        let cb = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap();
        let event_name = str_val(&mut fx, "message");
        call(
            &mut fx,
            b,
            "addEventListener",
            &[event_name, Value::Object(cb)],
        )
        .unwrap();
        call(&mut fx, a, "postMessage", &[Value::Int(1)]).unwrap();
        remove_broadcast_context(fx.ctx);
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        assert!(log(&fx).is_empty());
    }
}
