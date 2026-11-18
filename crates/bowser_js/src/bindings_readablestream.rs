//! `ReadableStream` v1: the page-visible Streams API surface, as a
//! bindings island.
//!
//! # What is real
//!
//! * `new ReadableStream(underlyingSource?, strategy?)` with the
//!   `start(controller)`, `pull(controller)` and `cancel(reason)` hooks.
//!   `start` runs synchronously during construction (spec §4.2.3); a
//!   throwing `start` aborts the construction and rethrows the thrown
//!   value.
//! * `ReadableStreamDefaultController` with `enqueue(chunk)`, `close()`,
//!   `error(reason)` and a `desiredSize` getter.
//! * `getReader()` → `ReadableStreamDefaultReader` with
//!   `read()`/`releaseLock()`/`cancel(reason)` and a `closed` getter.
//! * `ReadableStream.prototype`'s `locked` getter and `cancel(reason)`.
//! * `[Symbol.toStringTag]` on all three prototypes, so
//!   `Object.prototype.toString` reports `"[object ReadableStream]"` and
//!   friends.
//!
//! # The thenable divergence (read before promising a page this is `await`-safe)
//!
//! `read()`, `closed` and `cancel()` return a **plain thenable object**
//! `{ then(onFulfilled, onRejected) }`, not a real `Promise`. No
//! promise-construction helper is `pub(crate)`-reachable from outside
//! `vm.rs`/`bindings.rs` (`Interp::new_promise`, `Interp::resolve_promise`
//! and `vm_call` are private; `bindings.rs`'s `wrap_promise` rides the
//! private `GcRoots` promise table), so this module follows the sanctioned
//! fallback already used by [`bindings_blob`](crate::bindings_blob) and
//! [`bindings_idb`](crate::bindings_idb):
//!
//! * `await reader.read()` works — `vm.rs`'s `assimilate` calls
//!   `.then(res, rej)` and this module settles the read by invoking those
//!   resolver functions through the context's [`JsInvoker`].
//! * `reader.read().then(f)` fires `f` with the `{value, done}` result,
//!   including when the read had already settled before `then` was
//!   called (the settled slot is replayed immediately).
//! * `.catch`/`.finally` do not exist, `then` returns the **same**
//!   thenable (no derived promise), and `Promise.resolve(thenable)`
//!   fulfills with the thenable *as a value* — this engine's v1
//!   `Promise.resolve` does not assimilate objects.
//!
//! # Caps (deliberate divergences)
//!
//! Browsers apply backpressure and have no hard caps. This engine has no
//! GC finalization hook reachable from a bindings island (the host table
//! entries cannot observe their JS object dying — see the `WeakRef`
//! module's `gc.rs` survey), so growth is bounded ahead of time instead:
//!
//! * [`MAX_STREAMS`] = 256 streams per context. The 257th construction
//!   throws `TypeError`. A stream stays rooted in the module's holder
//!   (below) until [`remove_stream_context`], so this bounds both the
//!   host table and the rooted heap graph.
//! * [`MAX_CHUNKS`] = 1024 queued chunks per stream. `enqueue` past the
//!   cap throws `TypeError` instead of waiting for a reader.
//! * [`MAX_PENDING_READS`] = 1024 un-settled `read()` thenables per
//!   context; the 1025th `read()` throws `TypeError` (the blob module
//!   instead returns a never-settling thenable — refusing loudly is the
//!   better failure here, since a stuck `read` is silently wrong).
//!
//! `desiredSize` is measured in **chunks**, not bytes (there is no
//! byte-size queuing strategy in v1), so a `QueuingStrategy.size`
//! callback is never called.
//!
//! # Not implemented in v1 (each is a documented gap, not a lie)
//!
//! * BYOB readers and byte streams: `type: "bytes"` is accepted but the
//!   stream behaves as a default stream (`getReader({mode: "byob"})`
//!   throws, `autoAllocateChunkSize` is ignored).
//! * `tee()`, `pipeTo()`, `pipeThrough()`.
//! * `[Symbol.asyncIterator]`, `values()`, and the async iterator
//!   protocol.
//! * `ReadableStream.from()`.
//! * Reader/Disturbed bookkeeping beyond `locked`: a `read()` on a
//!   released reader throws, but releasing a lock with reads in flight
//!   leaves those reads pending (they settle when the stream does).
//! * The `pull` algorithm is simplified: it is called once after `start`
//!   when the source enqueued nothing, and again after a `read()` that
//!   leaves the queue empty, only while `desiredSize > 0`. A re-entrant
//!   `pull` (one that calls `read()`/`enqueue()`) is not re-entered; the
//!   guard flag [`StreamState::pulling`] covers that (a divergence from
//!   the spec's promise-based `[[pulling]]`/`[[pullAgain]]` pair).
//!
//! # Storage and GC
//!
//! Chunks are JS values, so they cannot live in a Rust-side table: each
//! stream owns a hidden dense array (queue, [`RS_QUEUE_KEY`]) plus a
//! hidden slot for an error reason ([`RS_ERROR_KEY`]), and
//! [`StreamState`] keeps only POD — status, indices, callback ids. **No
//! `Gc` handle is ever stored in a Rust-side table**, the discipline
//! every holder-pattern module documents; the stream host caches the page
//! global only, which the realm roots by itself (the `bindings_blob`
//! shape).
//!
//! Rooting works through one holder object on the page global
//! ([`RS_HOLDER_KEY`]) carrying two hidden dense arrays:
//!
//! * [`STREAMS_KEY`] — every live stream (so the error reason is
//!   recoverable at task-fire time, and so a stream kept alive only by a
//!   pending read survives a collection);
//! * [`PENDING_KEY`] — every un-settled thenable (pending reads and a
//!   reader's `closed`), unrooted the moment it settles.
//!
//! Readers, controllers and settled thenables need no rooting beyond the
//! page's own references: everything a native needs is reachable from the
//! receiver's hidden context/handle pair.
//!
//! # Task delivery
//!
//! A read that has to wait (queue empty, or the stream settles later)
//! registers a callback id in this module's id-space
//! ([`FIRST_STREAM_CALLBACK_ID`] = `0xD000_0000`, disjoint from every
//! other island: idle `0x4000_0000`, abort `0x5000_0000`, idb
//! `0x6000_0000`, resize `0x7000_0000`, blob `0x8000_0000`, xhr
//! `0x9000_0000`, intersection `0xA000_0000`, subtle `0xB000_0000`,
//! messagechannel `0xC000_0000`, file `0xE100_0000`) and arms a delay-0
//! timer on the page event loop. [`try_run_stream_task`] is the delivery
//! point the embedder chains into `BindingRunner::try_run_task`.
//!
//! # Blob.stream() (wiring hook, not wired here)
//!
//! `Blob.prototype.stream()` currently throws
//! `"Blob.stream: ReadableStream is not supported"`
//! (`bindings_blob.rs`, `n_stream`). This module deliberately does not
//! edit that file; the orchestrator replaces the throw with a call to
//! [`stream_from_bytes`], which mints a closed-at-EOF stream whose chunks
//! are `Uint8Array` views over the blob's bytes:
//!
//! ```text
//! // bindings_blob.rs, n_stream:
//! let (ctx, handle) = blob_of(heap, o, "stream")?;
//! let bytes = host(ctx.0, |h| h.blobs.get(&handle).cloned())?.unwrap_or_default();
//! crate::bindings_readablestream::stream_from_bytes(heap, ctx, &bytes)
//! ```
//!
//! # WIRING (orchestrator)
//!
//! * `lib.rs`: `mod bindings_readablestream;` (alphabetical, after
//!   `bindings_range`).
//! * `bindings.rs`, `install_web_apis_inner` (after
//!   `install_messagechannel`):
//!   `crate::bindings_readablestream::install_readablestream(heap, global, ContextId(id), apis.event_loop.clone(), apis.invoker.clone())?;`
//! * `bindings.rs`, `remove_context`:
//!   `crate::bindings_readablestream::remove_stream_context(id);`
//! * `bindings.rs`, `BindingRunner::try_run_task`'s `Task::FireTimer`
//!   chain (after the messagechannel module's call):
//!   `if crate::bindings_readablestream::try_run_stream_task(self.heap, ctx, task) { return true; }`
//! * `bindings_blob.rs`, `n_stream`: swap the throw for
//!   [`stream_from_bytes`] as shown above.

#![allow(dead_code)] // The install/task hooks are wired by the orchestrator.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::bindings::{
    ApiError, ContextId, JsInvoker, def_accessor, def_native, err_type, with_temp_root,
};
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::{js_num, new_native_constructor};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global holding this module's holder.
const RS_HOLDER_KEY: &str = "\u{0}bowser:readable-stream";

/// Hidden context tag on the holder.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:rs-holder-ctx";

/// Hidden dense array on the holder rooting every live stream.
const STREAMS_KEY: &str = "\u{0}bowser:rs-streams";

/// Hidden dense array on the holder rooting every un-settled thenable.
const PENDING_KEY: &str = "\u{0}bowser:rs-pending";

/// Hidden context tag on a stream, controller, reader or thenable.
const RS_CTX_KEY: &str = "\u{0}bowser:rs-ctx";

/// Hidden handle int: the key into [`StreamHost::streams`].
const RS_HANDLE_KEY: &str = "\u{0}bowser:rs-handle";

/// Hidden dense queue array on a stream: chunks in enqueue order.
const RS_QUEUE_KEY: &str = "\u{0}bowser:rs-queue";

/// Hidden error reason on a stream (only meaningful while errored).
const RS_ERROR_KEY: &str = "\u{0}bowser:rs-error";

/// Hidden `pull` callback on a stream (absent when the source has none).
const RS_PULL_KEY: &str = "\u{0}bowser:rs-pull";

/// Hidden `cancel` callback on a stream.
const RS_CANCEL_KEY: &str = "\u{0}bowser:rs-cancel";

/// Hidden underlying-source object on a stream (the callback receiver).
const RS_SOURCE_KEY: &str = "\u{0}bowser:rs-source";

/// Hidden controller on a stream (rooted by the stream, not by `start`'s
/// caller).
const RS_CTRL_KEY: &str = "\u{0}bowser:rs-controller";

/// Hidden `releaseLock()` flag on a reader.
const RS_RELEASED_KEY: &str = "\u{0}bowser:rs-reader-released";

/// Hidden cached `closed` thenable on a reader (identity is stable).
const RS_CLOSED_KEY: &str = "\u{0}bowser:rs-reader-closed";

/// Hidden context tag on a thenable.
const T_CTX_KEY: &str = "\u{0}bowser:rs-then-ctx";

/// Hidden callback id on a thenable (the fire-time match key).
const T_CB_KEY: &str = "\u{0}bowser:rs-then-cb";

/// Hidden settled-fulfillment slot.
const T_VAL_KEY: &str = "\u{0}bowser:rs-then-val";

/// Hidden settled-rejection slot.
const T_ERR_KEY: &str = "\u{0}bowser:rs-then-err";

/// Hidden dense array of registered `then` fulfillment callbacks.
const T_F_KEY: &str = "\u{0}bowser:rs-then-f";

/// Hidden dense array of registered `then` rejection callbacks.
const T_R_KEY: &str = "\u{0}bowser:rs-then-r";

/// Hidden reservation slot on a pending read's thenable: the freshly
/// minted `{value, done}` result the armed task will deliver. It lives on
/// the thenable (not in a Rust table) so the collector tracks it, and it
/// is distinct from [`T_VAL_KEY`] so a `then()` registered before the
/// task fires still defers instead of resolving early.
const T_RESULT_KEY: &str = "\u{0}bowser:rs-then-result";

/// Base of this module's callback ids. Above `i32::MAX`, so ids *store*
/// as negative `Int` values and every comparison rounds through
/// `as u32` (the id-space convention the blob/idb modules document).
pub const FIRST_STREAM_CALLBACK_ID: u32 = 0xD000_0000;

/// Queued chunks per stream; `enqueue` past the cap throws.
pub const MAX_CHUNKS: usize = 1024;

/// Live streams per context; the next construction throws.
pub const MAX_STREAMS: usize = 256;

/// Un-settled `read()` thenables per context; the next `read()` throws.
pub const MAX_PENDING_READS: usize = 1024;

/// Default `highWaterMark` when the strategy omits it (the spec's
/// count-strategy default).
const DEFAULT_HWM: f64 = 1.0;

/// A stream's lifecycle position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StreamStatus {
    Readable,
    Closed,
    Errored,
}

/// POD state for one stream. Everything JS-valued lives on the stream
/// object under a hidden key (module docs "Storage and GC").
struct StreamState {
    status: StreamStatus,
    hwm: f64,
    /// `getReader()` has handed out a reader that has not released it.
    locked: bool,
    /// Read cursor into [`RS_QUEUE_KEY`]; chunks before it were consumed.
    head: u64,
    /// Chunks available at and after [`Self::head`].
    queued: u64,
    /// Callback ids of reads waiting for a chunk or for the stream to
    /// settle, oldest first.
    pending_reads: VecDeque<u32>,
    /// Callback id of the reader's `closed` thenable while unsettled.
    closed_cb: Option<u32>,
    /// Re-entrancy guard for the simplified `pull` algorithm.
    pulling: bool,
}

/// What a fired task delivers. The payload itself never travels in this
/// table: a chunk read stashes its `{value, done}` object in the
/// thenable's hidden [`T_RESULT_KEY`] slot (module docs "Storage and GC").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PendingKind {
    /// A queued chunk was reserved for this read.
    Chunk,
    /// The queue drained and the stream closed.
    Done,
    /// The stream errored; reject with the stored reason.
    Errored,
    /// A `cancel()` thenable: fulfill with `undefined`.
    Cancel,
}

/// One armed delivery.
#[derive(Clone, Copy)]
struct Pending {
    timer: TimerId,
    stream: u32,
    kind: PendingKind,
}

/// Per-context module state. Holds **no `Gc` handles** except the page
/// global, which the realm roots by itself (module docs).
struct StreamHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    streams: HashMap<u32, StreamState>,
    pending: HashMap<u32, Pending>,
    next_handle: u32,
    next_callback: u32,
    /// The installed interface prototypes. Rooted through the page
    /// global (`global -> ReadableStream -> .prototype`) and through the
    /// streams the holder roots; needed because a plain call has no
    /// `new.target` to mine and a reader mints its controller-adjacent
    /// objects without a constructor frame.
    stream_proto: Option<Gc<Object>>,
    reader_proto: Option<Gc<Object>>,
    ctrl_proto: Option<Gc<Object>>,
}

impl StreamHost {
    /// Mint the next stream handle. Dense from 0 and never reused, so a
    /// stale hidden id on a forged instance resolves nothing.
    fn next_handle(&mut self) -> u32 {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        id
    }

    /// Mint the next callback id, wrapping inside this module's range.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_STREAM_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, StreamHost>> = RefCell::new(HashMap::new());
}
// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

/// Define an ordinary writable data property, rooting the receiver and the
/// value across the define (which interns a shape and so may collect).
fn def_rooted(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    let ob = heap.protect(Value::Object(obj));
    let vb = heap.protect(val);
    let r = heap.define_property_str(obj, name, Property::data(val));
    heap.release_temp(vb);
    heap.release_temp(ob);
    r.map_err(|_| oom())
}

/// A hidden engine slot: enumerable-invisible, non-configurable, writable
/// by the engine's own rewrite path (the sibling islands' `def_hidden`).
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

/// A hidden engine slot, written without rooting (the receiver is already
/// held by the caller). Used on the hot paths where the value is a
/// primitive and the receiver is a live argument.
fn def_hidden_raw(
    heap: &mut Heap,
    obj: Gc<Object>,
    key: &str,
    val: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        key,
        Property {
            value: val,
            writable: true,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| oom())
}

/// Read a hidden int slot, rounding through `as u32` so ids at and above
/// `i32::MAX` (which store as negative `Int`s) compare correctly.
fn hidden_u32(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Int(i)) => Some(i as u32),
        Some(Value::Float(f)) if f >= 0.0 && f.fract() == 0.0 => Some(f as u32),
        _ => None,
    }
}

/// Read a hidden slot as a `u64` count.
fn hidden_u64(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u64> {
    match heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Int(i)) if i >= 0 => Some(i as u64),
        Some(Value::Float(f)) if f >= 0.0 && f.fract() == 0.0 => Some(f as u64),
        _ => None,
    }
}

/// `proto[Symbol.toStringTag] = tag` — non-writable, non-enumerable,
/// configurable, under the real well-known symbol. The blob module's twin
/// (it is private there); the prototype is rooted first because
/// `well_known_symbol` allocates lazily.
fn define_to_string_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), NativeError> {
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

fn this_object(this: Value, what: &str) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type(format!("ReadableStream.{what}: invalid receiver"))),
    }
}

fn read_only_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn is_callable_value(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// Run `f` against the calling context's [`StreamHost`].
fn host<T>(ctx: u32, f: impl FnOnce(&mut StreamHost) -> T) -> Result<T, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("ReadableStream: context is gone"))
    })
}

/// The `(ctx, handle)` pair hidden on a stream, controller or reader —
/// the "is this really one of ours?" check every native starts with.
fn instance_of(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let o = this_object(this, what)?;
    match (
        hidden_u32(heap, o, RS_CTX_KEY),
        hidden_u32(heap, o, RS_HANDLE_KEY),
    ) {
        (Some(ctx), Some(handle)) => Ok((ctx, handle)),
        _ => Err(err_type(format!(
            "ReadableStream.{what}: receiver is not a ReadableStream object"
        ))),
    }
}

/// A stream's hidden queue array.
fn queue_of(heap: &Heap, stream: Gc<Object>) -> Result<Gc<Object>, NativeError> {
    match heap
        .get_property(stream, Wtf8::from_str(RS_QUEUE_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(err_type("ReadableStream: stream state is missing")),
    }
}

/// The holder object on the page global.
fn holder_of(heap: &Heap, ctx: u32) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx, |h| h.global)?;
    match heap
        .get_property(global, Wtf8::from_str(RS_HOLDER_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(err_type("ReadableStream: context is gone")),
    }
}

/// One of the holder's hidden dense arrays.
fn holder_array(heap: &Heap, ctx: u32, key: &str) -> Result<Gc<Object>, NativeError> {
    let holder = holder_of(heap, ctx)?;
    match heap
        .get_property(holder, Wtf8::from_str(key))
        .map(|p| p.value)
    {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(err_type("ReadableStream: context is gone")),
    }
}

/// Append `v` to one of the holder's dense arrays (an extra root for the
/// value until [`unroot`] removes it).
fn root(heap: &mut Heap, ctx: u32, key: &str, v: Value) -> Result<(), NativeError> {
    let arr = holder_array(heap, ctx, key)?;
    let vb = heap.protect(v);
    let ab = heap.protect(Value::Object(arr));
    let r = heap.dense_push(arr, v);
    heap.release_temp(ab);
    heap.release_temp(vb);
    r
}

/// Remove `v` from one of the holder's dense arrays. The dense store has
/// no in-place delete, so the array is rebuilt without the entry (the
/// `removeEventListener` rebuild idiom).
fn unroot(heap: &mut Heap, ctx: u32, key: &str, v: Value) -> Result<(), NativeError> {
    let arr = holder_array(heap, ctx, key)?;
    let len = heap.dense_len(arr);
    let mut found = false;
    for i in 0..len {
        if heap.dense_get(arr, i) == Some(v) {
            found = true;
            break;
        }
    }
    if !found {
        return Ok(());
    }
    let fresh = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for i in 0..len {
            let Some(cur) = heap.dense_get(arr, i) else {
                continue;
            };
            if cur == v {
                continue;
            }
            heap.dense_push(fresh, cur).map_err(|_| oom())?;
        }
        Ok::<(), NativeError>(())
    })?;
    let holder = holder_of(heap, ctx)?;
    heap.define_property_str(holder, key, Property::data(Value::Object(fresh)))
        .map_err(|_| oom())
}

/// Find the live stream object whose hidden handle matches `stream` by
/// scanning the holder's stream array (the handle lives only in the heap,
/// never in Rust-side state).
fn find_stream(heap: &Heap, ctx: u32, stream: u32) -> Option<Gc<Object>> {
    let arr = holder_array(heap, ctx, STREAMS_KEY).ok()?;
    let len = heap.dense_len(arr);
    for i in 0..len {
        let Some(Value::Object(candidate)) = heap.dense_get(arr, i) else {
            continue;
        };
        if hidden_u32(heap, candidate, RS_HANDLE_KEY) == Some(stream) {
            return Some(candidate);
        }
    }
    None
}

/// Find the un-settled thenable whose hidden callback id matches
/// `callback`, by scanning the holder's pending array.
fn find_thenable_by_cb(heap: &Heap, ctx: u32, callback: u32) -> Option<Gc<Object>> {
    let arr = holder_array(heap, ctx, PENDING_KEY).ok()?;
    let len = heap.dense_len(arr);
    for i in 0..len {
        let Some(Value::Object(thenable)) = heap.dense_get(arr, i) else {
            continue;
        };
        if hidden_u32(heap, thenable, T_CB_KEY) == Some(callback) {
            return Some(thenable);
        }
    }
    None
}
// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install the `ReadableStream` constructor, its two helper interfaces
/// (`ReadableStreamDefaultReader`, `ReadableStreamDefaultController`) and
/// the holder that roots live streams.
///
/// `event_loop` carries the read-delivery timers; `invoker` invokes the
/// `then` callbacks (and the source's `start`/`pull`/`cancel` hooks) — the
/// same argument pair [`install_blob`](crate::bindings_blob::install_blob)
/// takes. Install once per freshly-minted [`ContextId`]; reinstalling for
/// an installed `ctx` replaces the host (the old holder and its armed
/// timers are then orphaned, so prefer [`remove_stream_context`] first).
pub fn install_readablestream(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: streams and pending thenables ride hidden dense arrays,
    // so everything under them survives a collection.
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let streams = heap.new_dense_array()?;
        let pending = heap.new_dense_array()?;
        heap.define_property_str(holder, STREAMS_KEY, Property::data(Value::Object(streams)))?;
        heap.define_property_str(holder, PENDING_KEY, Property::data(Value::Object(pending)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(global, RS_HOLDER_KEY, Property::data(Value::Object(holder)))?;
        Ok::<(), AllocError>(())
    })?;

    // Host state first: `start` runs during construction and may call
    // `enqueue`, which resolves through the host.
    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            StreamHost {
                event_loop,
                invoker,
                global,
                streams: HashMap::new(),
                pending: HashMap::new(),
                next_handle: 0,
                next_callback: FIRST_STREAM_CALLBACK_ID,
                stream_proto: None,
                reader_proto: None,
                ctrl_proto: None,
            },
        );
    });

    // `ReadableStreamDefaultController.prototype`.
    let ctrl_proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(ctrl_proto), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(ctrl_proto, Value::Object(op));
        }
        def_native(heap, ctrl_proto, "enqueue", n_ctrl_enqueue)?;
        def_native(heap, ctrl_proto, "close", n_ctrl_close)?;
        def_native(heap, ctrl_proto, "error", n_ctrl_error)?;
        def_accessor(
            heap,
            ctrl_proto,
            "desiredSize",
            n_ctrl_desired_size,
            read_only_set,
        )?;
        define_to_string_tag(heap, ctrl_proto, "ReadableStreamDefaultController")
            .map_err(|_| AllocError)?;
        Ok::<(), AllocError>(())
    })?;

    // `ReadableStreamDefaultReader.prototype`.
    let reader_proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(reader_proto), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(reader_proto, Value::Object(op));
        }
        def_native(heap, reader_proto, "read", n_reader_read)?;
        def_native(heap, reader_proto, "releaseLock", n_reader_release_lock)?;
        def_native(heap, reader_proto, "cancel", n_reader_cancel)?;
        def_accessor(heap, reader_proto, "closed", n_reader_closed, read_only_set)?;
        define_to_string_tag(heap, reader_proto, "ReadableStreamDefaultReader")
            .map_err(|_| AllocError)?;
        Ok::<(), AllocError>(())
    })?;

    // `ReadableStream` itself: the ctor plus `ReadableStream.prototype`.
    let ctor = new_native_constructor(heap, "ReadableStream", n_stream_ctor, 2)
        .map_err(|_| ApiError::OutOfMemory)?;
    let stream_proto = with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def_rooted(heap, proto, "constructor", Value::Object(ctor))?;
            def_native(heap, proto, "getReader", n_get_reader)?;
            def_native(heap, proto, "cancel", n_stream_cancel)?;
            def_accessor(heap, proto, "locked", n_locked_get, read_only_set)?;
            define_to_string_tag(heap, proto, "ReadableStream").map_err(|_| oom())?;
            Ok::<(), NativeError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))
            .map_err(|_| oom())?;
        heap.mark_native_constructor(n_stream_ctor);
        def_rooted(
            heap,
            ctor,
            crate::bindings::CTX_KEY,
            Value::Int(ctx.0 as i32),
        )?;
        def_rooted(heap, global, "ReadableStream", Value::Object(ctor))?;
        Ok::<Gc<Object>, NativeError>(proto)
    })
    .map_err(|_| ApiError::OutOfMemory)?;

    // The two helper interfaces have no constructor of their own; they are
    // reachable as globals so `instanceof` and `Object.prototype.toString`
    // work, and their prototypes are cached on the host for the objects
    // this module mints without a `new.target` frame.
    let reader_ctor = new_native_constructor(heap, "ReadableStreamDefaultReader", n_reader_ctor, 1)
        .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(reader_ctor), |heap| {
        heap.define_property_str(
            reader_ctor,
            "prototype",
            Property::data(Value::Object(reader_proto)),
        )?;
        def_rooted(
            heap,
            reader_ctor,
            crate::bindings::CTX_KEY,
            Value::Int(ctx.0 as i32),
        )?;
        def_rooted(
            heap,
            global,
            "ReadableStreamDefaultReader",
            Value::Object(reader_ctor),
        )?;
        Ok::<(), NativeError>(())
    })
    .map_err(|_| ApiError::OutOfMemory)?;
    let ctrl_ctor_obj =
        new_native_constructor(heap, "ReadableStreamDefaultController", n_ctrl_ctor, 1)
            .map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctrl_ctor_obj), |heap| {
        heap.define_property_str(
            ctrl_ctor_obj,
            "prototype",
            Property::data(Value::Object(ctrl_proto)),
        )?;
        def_rooted(
            heap,
            ctrl_ctor_obj,
            crate::bindings::CTX_KEY,
            Value::Int(ctx.0 as i32),
        )?;
        def_rooted(
            heap,
            global,
            "ReadableStreamDefaultController",
            Value::Object(ctrl_ctor_obj),
        )?;
        Ok::<(), NativeError>(())
    })
    .map_err(|_| ApiError::OutOfMemory)?;

    host(ctx.0, |h| {
        h.stream_proto = Some(stream_proto);
        h.reader_proto = Some(reader_proto);
        h.ctrl_proto = Some(ctrl_proto);
    })
    .map_err(|_| ApiError::OutOfMemory)?;
    Ok(())
}

/// Tear down a context's stream state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every armed delivery timer, forgets the stream table,
/// and drops the holder's roots (the holder object itself dies with the
/// page global). Safe for a context that never installed streams, and
/// idempotent.
pub fn remove_stream_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for p in host.pending.values() {
            host.event_loop.clear_timeout(p.timer);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids, so the embedder's runner can chain it
/// after [`try_run_message_task`](crate::bindings_messagechannel::try_run_message_task).
///
/// The pending entry is consumed first, so every path from here reports
/// `true` (ours, handled) — including the drop path when the context was
/// torn down mid-flight. Delivery replays the settled slot and invokes
/// the `then` callbacks registered on that thenable.
pub fn try_run_stream_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    let found = HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx.0)
            .and_then(|h| h.pending.remove(&callback))
    });
    let Some(pending) = found else {
        return false;
    };
    let Some(thenable) = find_thenable_by_cb(heap, ctx.0, callback) else {
        return true;
    };
    let _ = unroot(heap, ctx.0, PENDING_KEY, Value::Object(thenable));
    settle_pending(heap, ctx.0, thenable, pending);
    true
}
// ---------------------------------------------------------------------------
// The stream constructor
// ---------------------------------------------------------------------------

/// `new ReadableStream(underlyingSource?, strategy?)` (Streams §4.2).
///
/// Reads the source hooks and the strategy, mints the stream and its
/// controller, then runs `start(controller)` synchronously — a throwing
/// `start` aborts the construction (the stream is unnotified and the
/// error rethrown, per spec step 10). Called without `new` fails the
/// `new.target` gate; `Reflect.construct` keeps working through the same
/// resolution.
fn n_stream_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    // `underlyingSource`: absent/undefined/null mean the empty dictionary;
    // any other non-object throws (the WebIDL `object` rule).
    let source = match args.first().copied() {
        None | Some(Value::Undefined) | Some(Value::Null) => None,
        Some(Value::Object(o)) => Some(o),
        Some(_) => {
            return Err(err_type(
                "ReadableStream: underlyingSource argument must be an object",
            ));
        }
    };
    let strategy = match args.get(1).copied() {
        None | Some(Value::Undefined) | Some(Value::Null) => None,
        Some(Value::Object(o)) => Some(o),
        Some(_) => {
            return Err(err_type(
                "ReadableStream: strategy argument must be an object",
            ));
        }
    };
    let ctx = ctor_context(heap, "ReadableStream")?;
    let proto = ctor_proto(heap, ctx, "ReadableStream");
    // Hooks are read before any allocation side effect lands, so a
    // throwing getter leaves no state behind.
    let start = dict_lookup(heap, source, "start")?;
    let pull = dict_lookup(heap, source, "pull")?;
    let cancel = dict_lookup(heap, source, "cancel")?;
    // `type` is read for its side effects only: a byte stream
    // (`type: "bytes"`) behaves as a default stream here (v1 gap).
    let _ = dict_lookup(heap, source, "type")?;
    let hwm = read_hwm(heap, strategy)?;
    build_stream(heap, ctx, proto, source, start, pull, cancel, hwm)
}

/// `strategy.highWaterMark` as a finite non-negative number, else the
/// count-strategy default. `size` is never called (v1 measures in
/// chunks — see the module docs).
fn read_hwm(heap: &mut Heap, strategy: Option<Gc<Object>>) -> Result<f64, NativeError> {
    let Some(obj) = strategy else {
        return Ok(DEFAULT_HWM);
    };
    let Some(raw) = dict_lookup(heap, Some(obj), "highWaterMark")? else {
        return Ok(DEFAULT_HWM);
    };
    if raw.is_undefined() {
        return Ok(DEFAULT_HWM);
    }
    let n = to_number(raw)?;
    if n.is_nan() || n.is_infinite() || n < 0.0 {
        return Ok(DEFAULT_HWM);
    }
    Ok(n)
}

/// The realm id baked onto the constructor at install, reached through
/// `new.target` (a constructor call has no receiver to mine; the blob
/// module's `ctor_context` shape).
fn ctor_context(heap: &Heap, what: &str) -> Result<u32, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(err_type(format!(
            "{what}: constructor called without new.target (use new)"
        )));
    };
    match heap
        .get_property(ctor, Wtf8::from_str(crate::bindings::CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => Ok(id as u32),
        _ => Err(err_type(format!(
            "{what}: constructor called without a context"
        ))),
    }
}

/// The prototype link for a construction: `new.target.prototype` when it
/// names an object (keeps `Reflect.construct` and subclasses honest),
/// else the prototype cached on the host at install.
fn ctor_proto(heap: &Heap, ctx: u32, what: &str) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    host(ctx, |h| {
        if what == "ReadableStreamDefaultReader" {
            h.reader_proto
        } else {
            h.stream_proto
        }
    })
    .ok()
    .flatten()
}

/// One dictionary member: an own data property, else an own accessor's
/// getter run with the dictionary as receiver (the blob module's
/// `dict_lookup`). `None` when absent.
fn dict_lookup(
    heap: &mut Heap,
    obj: Option<Gc<Object>>,
    name: &str,
) -> Result<Option<Value>, NativeError> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    let key = Wtf8::from_str(name);
    if let Some(p) = heap.get_property(obj, key) {
        return Ok(Some(p.value));
    }
    let Some(accessor) = heap.get_accessor(obj, key) else {
        return Ok(None);
    };
    let Value::Object(getter) = accessor.get else {
        return Ok(None);
    };
    let receiver = Value::Object(obj);
    let base = heap.protect(receiver);
    let r = crate::builtin_object_array::call_function(heap, Value::Object(getter), receiver, &[]);
    heap.release_temp(base);
    Ok(Some(r?))
}

/// Mint the stream, its controller, and run `start`. Shared by the
/// constructor and [`stream_from_bytes`].
#[allow(clippy::too_many_arguments)]
fn build_stream(
    heap: &mut Heap,
    ctx: u32,
    proto: Option<Gc<Object>>,
    source: Option<Gc<Object>>,
    start: Option<Value>,
    pull: Option<Value>,
    cancel: Option<Value>,
    hwm: f64,
) -> Result<Value, NativeError> {
    // Stream count cap (module docs): the table has no finalization hook,
    // so live streams are bounded ahead of time.
    let live = host(ctx, |h| h.streams.len())?;
    if live >= MAX_STREAMS {
        return Err(err_type(format!(
            "ReadableStream: this context exceeds {MAX_STREAMS} live streams"
        )));
    }
    let handle = host(ctx, |h| h.next_handle())?;
    let ctrl_proto = host(ctx, |h| h.ctrl_proto)?;
    let stream = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(stream), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(stream, Value::Object(p));
        }
        def_hidden_raw(heap, stream, RS_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden_raw(heap, stream, RS_HANDLE_KEY, Value::Int(handle as i32))?;
        let queue = heap.new_dense_array()?;
        def_hidden_raw(heap, stream, RS_QUEUE_KEY, Value::Object(queue))?;
        def_hidden_raw(heap, stream, RS_ERROR_KEY, Value::Null)?;
        if let Some(src) = source {
            def_hidden_raw(heap, stream, RS_SOURCE_KEY, Value::Object(src))?;
        }
        if let Some(f) = pull.filter(|v| is_callable_value(*v)) {
            def_hidden_raw(heap, stream, RS_PULL_KEY, f)?;
        }
        if let Some(f) = cancel.filter(|v| is_callable_value(*v)) {
            def_hidden_raw(heap, stream, RS_CANCEL_KEY, f)?;
        }
        // The controller: same (ctx, handle) pair, so its natives resolve
        // the stream exactly like the stream's own natives do.
        let ctrl = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(ctrl), |heap| {
            if let Some(p) = ctrl_proto {
                heap.set_prototype(ctrl, Value::Object(p));
            }
            def_hidden_raw(heap, ctrl, RS_CTX_KEY, Value::Int(ctx as i32))?;
            def_hidden_raw(heap, ctrl, RS_HANDLE_KEY, Value::Int(handle as i32))?;
            Ok::<(), NativeError>(())
        })?;
        def_hidden_raw(heap, stream, RS_CTRL_KEY, Value::Object(ctrl))?;
        Ok::<(), NativeError>(())
    })?;
    // Register the state, then root the stream in the holder so
    // `start`'s allocations cannot collect it mid-construction.
    host(ctx, |h| {
        h.streams.insert(
            handle,
            StreamState {
                status: StreamStatus::Readable,
                hwm,
                locked: false,
                head: 0,
                queued: 0,
                pending_reads: VecDeque::new(),
                closed_cb: None,
                pulling: false,
            },
        );
    })?;
    if let Err(e) = root(heap, ctx, STREAMS_KEY, Value::Object(stream)) {
        let _ = host(ctx, |h| h.streams.remove(&handle));
        return Err(e);
    }
    // `start(controller)` runs now, synchronously, with the source as
    // receiver. A throw aborts the construction (spec step 10).
    if let Some(f) = start.filter(|v| is_callable_value(*v)) {
        let receiver = source.map(Value::Object).unwrap_or(Value::Undefined);
        let ctrl = heap
            .get_property(stream, Wtf8::from_str(RS_CTRL_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined);
        if let Err(thrown) = start_stream_hook(heap, ctx, f, receiver, ctrl) {
            // Roll the half-built stream back: it never becomes visible.
            let _ = unroot(heap, ctx, STREAMS_KEY, Value::Object(stream));
            let _ = host(ctx, |h| h.streams.remove(&handle));
            return Err(NativeError::JsThrown(thrown));
        }
    }
    // The simplified pull algorithm: fire once after `start` if the
    // source enqueued nothing and there is room under the high-water
    // mark (spec §4.2.3 step 12's "if desiredSize > 0, call pull").
    maybe_pull(heap, ctx, stream)?;
    Ok(Value::Object(stream))
}

/// Invoke one underlying-source hook (`start`/`pull`) through the
/// context's invoker, converting a JS throw into
/// [`NativeError::JsThrown`] (so the value survives the frame) and any
/// invoker-level failure into a `TypeError`-shaped report. The stream is
/// expected to be rooted by the caller.
fn start_stream_hook(
    heap: &mut Heap,
    ctx: u32,
    f: Value,
    receiver: Value,
    arg: Value,
) -> Result<(), Value> {
    let invoker = match host(ctx, |h| h.invoker.clone()) {
        Ok(i) => i,
        // A torn-down context cannot invoke; treat it as a silent success
        // so the caller's state machine finishes rather than wedging.
        Err(_) => return Ok(()),
    };
    match invoker.borrow().call(heap, f, receiver, &[arg]) {
        Ok(_) => Ok(()),
        // The value thrown by page code (or an invoker-level failure,
        // which has no value to carry: `undefined`).
        Err(_) => Err(Value::Undefined),
    }
}

/// The simplified pull driver (module docs "Not implemented in v1"):
/// called after construction and after a read drains the last chunk,
/// only while the queue sits under the high-water mark. A throwing `pull`
/// errors the stream with the thrown value.
fn maybe_pull(heap: &mut Heap, ctx: u32, stream: Gc<Object>) -> Result<(), NativeError> {
    let handle = hidden_u32(heap, stream, RS_HANDLE_KEY)
        .ok_or_else(|| err_type("ReadableStream: stream state is missing"))?;
    let (status, hwm, queued, head, pulling) = match host(ctx, |h| {
        h.streams
            .get(&handle)
            .map(|s| (s.status, s.hwm, s.queued, s.head, s.pulling))
    })? {
        Some(v) => v,
        None => return Ok(()),
    };
    if status != StreamStatus::Readable || pulling {
        return Ok(());
    }
    let available = queued.saturating_sub(head) as f64;
    if hwm - available <= 0.0 {
        return Ok(());
    }
    let Some(pull) = heap
        .get_property(stream, Wtf8::from_str(RS_PULL_KEY))
        .map(|p| p.value)
    else {
        return Ok(());
    };
    if !is_callable_value(pull) {
        return Ok(());
    }
    let receiver = heap
        .get_property(stream, Wtf8::from_str(RS_SOURCE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let ctrl = heap
        .get_property(stream, Wtf8::from_str(RS_CTRL_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.pulling = true;
        }
    })?;
    let r = start_stream_hook(heap, ctx, pull, receiver, ctrl);
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.pulling = false;
        }
    })?;
    if let Err(thrown) = r {
        error_stream(heap, ctx, stream, thrown)?;
    }
    Ok(())
}

/// Mint a stream from a byte payload, for the `Blob.stream()` wiring hook
/// (module docs): the chunks are `Uint8Array` views over `bytes`, split at
/// [`STREAM_CHUNK_BYTES`], and the stream closes when they run out.
///
/// Called by [`bindings_blob`](crate::bindings_blob)'s `n_stream` once the
/// orchestrator swaps that throw for this call; no `new.target` is
/// involved, so the realm's prototype is taken from the host cache.
pub fn stream_from_bytes(
    heap: &mut Heap,
    ctx: ContextId,
    bytes: &[u8],
) -> Result<Value, NativeError> {
    let proto =
        host(ctx.0, |h| h.stream_proto).map_err(|_| err_type("ReadableStream: context is gone"))?;
    let stream = build_stream(heap, ctx.0, proto, None, None, None, None, DEFAULT_HWM)?;
    let Value::Object(s) = stream else {
        return Err(oom());
    };
    let mut offset = 0usize;
    while offset < bytes.len() {
        let end = (offset + STREAM_CHUNK_BYTES).min(bytes.len());
        let chunk = uint8_array(heap, ctx.0, &bytes[offset..end])?;
        enqueue_chunk(heap, ctx.0, s, chunk)?;
        offset = end;
    }
    close_stream(heap, ctx.0, s)?;
    Ok(stream)
}

/// Encoded chunk size for [`stream_from_bytes`]: 64 KiB keeps a blob read
/// a handful of chunks without one allocation per byte.
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
// ---------------------------------------------------------------------------
// Stream state machine
// ---------------------------------------------------------------------------

/// Append `chunk` to the stream's queue and hand it to any waiting
/// reader. Shared by the controller's `enqueue` and [`stream_from_bytes`].
fn enqueue_chunk(
    heap: &mut Heap,
    ctx: u32,
    stream: Gc<Object>,
    chunk: Value,
) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    {
        let queue = queue_of(heap, stream)?;
        let qb = heap.protect(Value::Object(queue));
        let cb = heap.protect(chunk);
        let pushed = heap.dense_push(queue, chunk).map_err(|_| oom());
        heap.release_temp(cb);
        heap.release_temp(qb);
        pushed?;
    }
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.queued += 1;
        }
    })?;
    satisfy_waiters(heap, ctx, stream)
}

/// The handle hidden on a stream, or the honest failure.
fn stream_handle(heap: &Heap, stream: Gc<Object>) -> Result<u32, NativeError> {
    hidden_u32(heap, stream, RS_HANDLE_KEY)
        .ok_or_else(|| err_type("ReadableStream: stream state is missing"))
}

/// Hand every waiting read whatever the stream can offer right now, in
/// arrival order. Each satisfied read gets a delay-0 delivery task (never
/// an inline callback invoke, so `enqueue`/`close`/`error` cannot re-enter
/// page code); a read that cannot be satisfied yet stays queued.
///
/// The deliverable is built here and stashed on the read's own thenable
/// under [`T_RESULT_KEY`], so the armed task carries only POD.
fn satisfy_waiters(heap: &mut Heap, ctx: u32, stream: Gc<Object>) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    loop {
        // Decide one read under a short host borrow, releasing it before
        // any heap work.
        let step = host(ctx, |h| -> Option<(u32, PendingKind, Option<u64>)> {
            let s = h.streams.get_mut(&handle)?;
            let callback = *s.pending_reads.front()?;
            match s.status {
                StreamStatus::Errored => {
                    s.pending_reads.pop_front();
                    Some((callback, PendingKind::Errored, None))
                }
                _ if s.head < s.queued => {
                    let index = s.head;
                    s.head += 1;
                    s.pending_reads.pop_front();
                    Some((callback, PendingKind::Chunk, Some(index)))
                }
                StreamStatus::Closed => {
                    s.pending_reads.pop_front();
                    Some((callback, PendingKind::Done, None))
                }
                StreamStatus::Readable => None,
            }
        })?;
        let Some((callback, kind, index)) = step else {
            return Ok(());
        };
        // Build and stash this read's resolution before arming its task.
        let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
            // The thenable is gone (page dropped it): drop the
            // reservation rather than delivering to nobody.
            continue;
        };
        let stash = match kind {
            // `cancel()` arms its own delivery; it never routes through
            // the waiter satisfier.
            PendingKind::Cancel => Ok(None),
            PendingKind::Chunk => {
                let queue = queue_of(heap, stream)?;
                let chunk = index
                    .and_then(|i| heap.dense_get(queue, i))
                    .unwrap_or(Value::Undefined);
                read_result(heap, chunk, false).map(Some)
            }
            PendingKind::Done => read_result(heap, Value::Undefined, true).map(Some),
            PendingKind::Errored => Ok(None),
        };
        let Ok(stash) = stash else {
            continue;
        };
        if let Some(result) = stash {
            def_hidden(heap, thenable, T_RESULT_KEY, result)?;
        }
        if matches!(kind, PendingKind::Chunk) {
            compact_queue(heap, ctx, stream)?;
        }
        arm_delivery(heap, ctx, stream, callback, kind)?;
    }
}

/// Arm the delay-0 task that will settle one read; the callback id is the
/// task's `FireTimer` key.
fn arm_delivery(
    heap: &Heap,
    ctx: u32,
    stream: Gc<Object>,
    callback: u32,
    kind: PendingKind,
) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    host(ctx, |h| {
        let timer = h.event_loop.set_timeout(callback, 0);
        h.pending.insert(
            callback,
            Pending {
                timer,
                stream: handle,
                kind,
            },
        );
    })
}

/// Close a stream: status flips to `Closed`, waiting reads are satisfied
/// with `{done: true}` (after any queued chunks they are entitled to), and
/// the reader's `closed` thenable fulfills.
fn close_stream(heap: &mut Heap, ctx: u32, stream: Gc<Object>) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    let closed_cb = host(ctx, |h| {
        h.streams.get_mut(&handle).map(|s| {
            s.status = StreamStatus::Closed;
            s.closed_cb.take()
        })
    })?
    .flatten();
    satisfy_waiters(heap, ctx, stream)?;
    if let Some(callback) = closed_cb {
        settle_closed_thenable(heap, ctx, callback, Ok(Value::Undefined))?;
    }
    Ok(())
}

/// Error a stream: the queued chunks are dropped and every pending read
/// (plus the reader's `closed` thenable) rejects with `reason`.
fn error_stream(
    heap: &mut Heap,
    ctx: u32,
    stream: Gc<Object>,
    reason: Value,
) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    // The reason lives on the stream so a `read()` long after the error
    // can still reject with it.
    def_hidden(heap, stream, RS_ERROR_KEY, reason)?;
    let closed_cb = host(ctx, |h| {
        h.streams.get_mut(&handle).map(|s| {
            s.status = StreamStatus::Errored;
            s.head = 0;
            s.queued = 0;
            s.closed_cb.take()
        })
    })?
    .flatten();
    let queue = queue_of(heap, stream)?;
    heap.dense_set_len(queue, 0).map_err(|_| oom())?;
    satisfy_waiters(heap, ctx, stream)?;
    if let Some(callback) = closed_cb {
        settle_closed_thenable(heap, ctx, callback, Err(reason))?;
    }
    Ok(())
}

/// The stream's stored error reason.
fn error_reason(heap: &Heap, stream: Gc<Object>) -> Value {
    heap.get_property(stream, Wtf8::from_str(RS_ERROR_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined)
}

/// Drop the consumed prefix of the queue, keeping `queued`/`head`
/// coherent. Called after each chunk is reserved, so the queue holds only
/// live chunks.
fn compact_queue(heap: &mut Heap, ctx: u32, stream: Gc<Object>) -> Result<(), NativeError> {
    let handle = stream_handle(heap, stream)?;
    let head = match host(ctx, |h| h.streams.get(&handle).map(|s| s.head))? {
        Some(h) => h,
        None => return Ok(()),
    };
    if head == 0 {
        return Ok(());
    }
    let queue = queue_of(heap, stream)?;
    let len = heap.dense_len(queue);
    let keep_from = head.min(len);
    let fresh = heap.new_dense_array()?;
    with_temp_root(heap, Value::Object(fresh), |heap| {
        for i in keep_from..len {
            if let Some(v) = heap.dense_get(queue, i) {
                heap.dense_push(fresh, v).map_err(|_| oom())?;
            }
        }
        Ok::<(), NativeError>(())
    })?;
    def_hidden(heap, stream, RS_QUEUE_KEY, Value::Object(fresh))?;
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.head = 0;
            s.queued = len - keep_from;
        }
    })?;
    Ok(())
}

/// Resolve a `{value, done}` result object for one read.
fn read_result(heap: &mut Heap, value: Value, done: bool) -> Result<Value, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(obj, Value::Object(op));
        }
        let vb = heap.protect(value);
        let r = heap.define_property_str(
            obj,
            "value",
            Property {
                value,
                writable: false,
                enumerable: true,
                configurable: true,
            },
        );
        heap.release_temp(vb);
        r.map_err(|_| oom())?;
        heap.define_property_str(
            obj,
            "done",
            Property {
                value: Value::Bool(done),
                writable: false,
                enumerable: true,
                configurable: true,
            },
        )
        .map_err(|_| oom())?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(obj))
}

/// Settle the reader's `closed` thenable by callback id.
fn settle_closed_thenable(
    heap: &mut Heap,
    ctx: u32,
    callback: u32,
    outcome: Result<Value, Value>,
) -> Result<(), NativeError> {
    let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
        return Ok(());
    };
    let _ = unroot(heap, ctx, PENDING_KEY, Value::Object(thenable));
    settle_thenable(heap, ctx, thenable, outcome);
    Ok(())
}
// ---------------------------------------------------------------------------
// Thenables
// ---------------------------------------------------------------------------

/// Build an unsettled thenable carrying `callback` (the id its future
/// delivery task will carry). The single `then` method is an own native on
/// the object, like the blob module's read thenable.
fn build_thenable(heap: &mut Heap, ctx: u32, callback: u32) -> Result<Value, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(op) = heap.object_prototype {
            heap.set_prototype(obj, Value::Object(op));
        }
        def_hidden(heap, obj, T_CTX_KEY, Value::Int(ctx as i32))?;
        // Callback ids at/above `0x8000_0000` exceed `i32::MAX`, so they
        // store as negative ints; every read rounds through `as u32`.
        def_hidden(heap, obj, T_CB_KEY, Value::Int(callback as i32))?;
        let f = heap.new_dense_array()?;
        def_hidden(heap, obj, T_F_KEY, Value::Object(f))?;
        let r = heap.new_dense_array()?;
        def_hidden(heap, obj, T_R_KEY, Value::Object(r))?;
        def_native(heap, obj, "then", n_then)?;
        Ok(Value::Object(obj))
    })
}

/// Mint an unsettled thenable and root it in the holder's pending array.
/// Every thenable this module hands to page code starts life here, so a
/// collection before its task fires cannot free it.
fn mint_unsettled(heap: &mut Heap, ctx: u32) -> Result<Value, NativeError> {
    let callback = host(ctx, |h| h.next_callback())?;
    let thenable = build_thenable(heap, ctx, callback)?;
    root(heap, ctx, PENDING_KEY, thenable)?;
    Ok(thenable)
}

/// `then(onFulfilled, onRejected)` of a stream thenable: registers the
/// callbacks, or replays an already-settled outcome immediately. Returns
/// the same thenable (no derived promise — the v1 `fetch`/`then`
/// semantics).
fn n_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "then")?;
    let on_f = args.first().copied().unwrap_or(Value::Undefined);
    let on_r = args.get(1).copied().unwrap_or(Value::Undefined);
    if !on_f.is_undefined() && !is_callable_value(on_f) {
        return Err(err_type("then: onFulfilled is not a function"));
    }
    if !on_r.is_undefined() && !is_callable_value(on_r) {
        return Err(err_type("then: onRejected is not a function"));
    }
    // Settled already? Replay the stored branch (exactly one can exist).
    if let Some(v) = heap.get_property(o, Wtf8::from_str(T_VAL_KEY)) {
        invoke_listener(heap, o, on_f, v.value)?;
        return Ok(Value::Object(o));
    }
    if let Some(e) = heap.get_property(o, Wtf8::from_str(T_ERR_KEY)) {
        invoke_listener(heap, o, on_r, e.value)?;
        return Ok(Value::Object(o));
    }
    // Still pending: a stashed result means the delivery task is armed but
    // has not fired, so the callback belongs in the registered list (the
    // task's fire replays it in order).
    push_listener(heap, o, T_F_KEY, on_f)?;
    push_listener(heap, o, T_R_KEY, on_r)?;
    Ok(Value::Object(o))
}

/// Append a callback to one of the thenable's registered arrays; an
/// `undefined` argument is not registered (spec: absent handlers skip).
fn push_listener(heap: &mut Heap, o: Gc<Object>, key: &str, cb: Value) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let arr = match heap.get_property(o, Wtf8::from_str(key)).map(|p| p.value) {
        Some(Value::Object(a)) => a,
        _ => return Err(err_type("then: stream state is missing")),
    };
    let ob = heap.protect(Value::Object(o));
    let ab = heap.protect(Value::Object(arr));
    let cb_base = heap.protect(cb);
    let r = heap.dense_push(arr, cb);
    heap.release_temp(cb_base);
    heap.release_temp(ab);
    heap.release_temp(ob);
    r.map_err(|_| oom())
}

/// Invoke one callback with `arg`, `this` = the thenable, through the
/// context's invoker. Report-and-continue: a throwing callback must not
/// stop the others (the timer-dispatch discipline); a missing context
/// simply drops the invoke.
fn invoke_listener(
    heap: &mut Heap,
    thenable: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let ctx = match heap
        .get_property(thenable, Wtf8::from_str(T_CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => id as u32,
        _ => return Err(err_type("then: stream state is missing")),
    };
    let Ok(invoker) = host(ctx, |h| h.invoker.clone()) else {
        return Ok(());
    };
    let _ = invoker
        .borrow()
        .call(heap, cb, Value::Object(thenable), &[arg]);
    Ok(())
}

/// Snapshot one registered-callback array before any invocation, so a
/// mid-dispatch registration lands on the settled thenable's immediate
/// path rather than this round.
fn listener_snapshot(heap: &Heap, thenable: Gc<Object>, key: &str) -> Vec<Value> {
    let Some(Value::Object(arr)) = heap
        .get_property(thenable, Wtf8::from_str(key))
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

/// Stamp the settled slot and invoke the matching registered callbacks.
/// The stored outcome is exactly one of the two slots (a thenable settles
/// once — the caller guarantees it by consuming the pending entry first).
fn settle_thenable(heap: &mut Heap, ctx: u32, thenable: Gc<Object>, outcome: Result<Value, Value>) {
    let (slot, value, list) = match outcome {
        Ok(v) => (T_VAL_KEY, v, T_F_KEY),
        Err(e) => (T_ERR_KEY, e, T_R_KEY),
    };
    let tb = heap.protect(Value::Object(thenable));
    let vb = heap.protect(value);
    let defined = heap.define_property_str(thenable, slot, Property::data(value));
    heap.release_temp(vb);
    heap.release_temp(tb);
    if defined.is_err() {
        return; // OOM: the read is dropped; page code sees no settle.
    }
    let callbacks = listener_snapshot(heap, thenable, list);
    let Ok(invoker) = host(ctx, |h| h.invoker.clone()) else {
        return;
    };
    for cb in callbacks {
        // Report-and-continue (`Value` is `Copy`; no borrow survives).
        let _ = invoker
            .borrow()
            .call(heap, cb, Value::Object(thenable), &[value]);
    }
}

/// Deliver one armed read: reject on an errored stream, else replay the
/// `{value, done}` result stashed on the thenable by
/// [`satisfy_waiters`].
fn settle_pending(heap: &mut Heap, ctx: u32, thenable: Gc<Object>, pending: Pending) {
    let outcome = match pending.kind {
        // Reject with the reason the stream stored when it errored.
        PendingKind::Errored => Err(find_stream(heap, ctx, pending.stream)
            .map(|s| error_reason(heap, s))
            .unwrap_or(Value::Undefined)),
        // A cancel settles with `undefined` (spec §4.4.4 step 4).
        PendingKind::Cancel => Ok(Value::Undefined),
        // Reads replay the `{value, done}` object stashed at arm time.
        PendingKind::Chunk | PendingKind::Done => Ok(heap
            .get_property(thenable, Wtf8::from_str(T_RESULT_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)),
    };
    // A chunk delivery also lets the source refill (the simplified `pull`
    // driver), so a pull-driven source keeps feeding the reader.
    if let Some(stream) = find_stream(heap, ctx, pending.stream)
        && matches!(pending.kind, PendingKind::Chunk)
    {
        let _ = maybe_pull(heap, ctx, stream);
    }
    settle_thenable(heap, ctx, thenable, outcome);
}

/// A fresh `Uint8Array` over a copy of `bytes` — the crypto/blob modules'
/// hand-built view shape (proto-linked to the realm's
/// `%Uint8Array.prototype%` so `instanceof` and the prototype methods
/// work on `Blob.stream()` chunks).
fn uint8_array(heap: &mut Heap, ctx: u32, bytes: &[u8]) -> Result<Value, NativeError> {
    if bytes.len() > u32::MAX as usize {
        return Err(NativeError::RangeError(
            "ArrayBuffer length exceeds maximum".into(),
        ));
    }
    let mut store = Vec::new();
    store.try_reserve_exact(bytes.len()).map_err(|_| oom())?;
    store.resize(bytes.len(), 0);
    store.copy_from_slice(bytes);
    let mut obj = Object::new(ObjectKind::ArrayBuffer);
    obj.set_bytes(Some(store.into_boxed_slice()));
    let buf = heap.alloc_object(obj).map_err(NativeError::from)?;
    let bb = heap.protect(Value::Object(buf));
    heap.define_property_str(
        buf,
        "byteLength",
        Property {
            value: js_num(bytes.len() as f64),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| oom())?;
    if let Some(p) = heap.arraybuffer_prototype {
        heap.set_prototype(buf, Value::Object(p));
    }
    let view = heap
        .alloc_object(Object::new(ObjectKind::TypedArrayView {
            buffer: buf,
            byte_offset: 0,
            len_elems: bytes.len() as u32,
            etype: crate::value::TypedArrayKind::Uint8,
        }))
        .map_err(NativeError::from);
    heap.release_temp(bb);
    let view = view?;
    // Resolve `%Uint8Array.prototype%` off the page global (the realm's
    // own intrinsic); a bare test heap with no typed-array intrinsics
    // leaves the view's default prototype in place.
    let global = host(ctx, |h| h.global).ok();
    if let Some(global) = global
        && let Value::Object(p) = crate::builtin_reflect_proxy::uint8array_prototype(heap, global)
    {
        heap.set_prototype(view, Value::Object(p));
    }
    Ok(Value::Object(view))
}
// ---------------------------------------------------------------------------
// ReadableStream natives
// ---------------------------------------------------------------------------

/// `ReadableStream.prototype.getReader(options?)`: mark the stream locked
/// and mint the reader. `options.mode` must be absent or undefined — BYOB
/// readers are a v1 gap, so `{mode: "byob"}` throws.
fn n_get_reader(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "getReader")?;
    if let Some(Value::Object(opts)) = args.first().copied()
        && let Some(v) = dict_lookup(heap, Some(opts), "mode")?
        && !v.is_undefined()
    {
        return Err(err_type(
            "ReadableStream.getReader: BYOB readers are not supported",
        ));
    }
    let locked = host(ctx, |h| {
        h.streams.get_mut(&handle).map(|s| {
            let was = s.locked;
            s.locked = true;
            was
        })
    })?;
    match locked {
        Some(true) => {
            return Err(err_type(
                "ReadableStream.getReader: stream is already locked to a reader",
            ));
        }
        Some(false) => {}
        None => {
            return Err(err_type(
                "ReadableStream.getReader: stream state is missing",
            ));
        }
    }
    let reader_proto = host(ctx, |h| h.reader_proto)?;
    build_reader(heap, ctx, handle, reader_proto)
}

/// Mint a `ReadableStreamDefaultReader` for the stream `handle`.
fn build_reader(
    heap: &mut Heap,
    ctx: u32,
    handle: u32,
    proto: Option<Gc<Object>>,
) -> Result<Value, NativeError> {
    let reader = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(reader), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(reader, Value::Object(p));
        }
        def_hidden_raw(heap, reader, RS_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden_raw(heap, reader, RS_HANDLE_KEY, Value::Int(handle as i32))?;
        def_hidden_raw(heap, reader, RS_RELEASED_KEY, Value::Bool(false))?;
        Ok(Value::Object(reader))
    })
}

/// `ReadableStream.prototype.cancel(reason?)`: run the source's `cancel`
/// hook, close the stream, and resolve the returned thenable on the next
/// task. Cancelling an already-closed stream still resolves; cancelling an
/// errored one rejects with the stored reason (spec §4.4.4 step 5).
fn n_stream_cancel(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "cancel")?;
    let stream = find_stream(heap, ctx, handle)
        .ok_or_else(|| err_type("ReadableStream.cancel: stream is gone"))?;
    let reason = args.first().copied().unwrap_or(Value::Undefined);
    let status = host(ctx, |h| h.streams.get(&handle).map(|s| s.status))?;
    let thenable = mint_unsettled(heap, ctx)?;
    let Value::Object(t) = thenable else {
        return Err(oom());
    };
    let callback = hidden_u32(heap, t, T_CB_KEY)
        .ok_or_else(|| err_type("ReadableStream.cancel: thenable state is missing"))?;
    match status {
        Some(StreamStatus::Errored) => {
            // Reject with the stored reason without running the hook.
            arm_delivery(heap, ctx, stream, callback, PendingKind::Errored)?;
        }
        Some(StreamStatus::Closed) => {
            arm_delivery(heap, ctx, stream, callback, PendingKind::Cancel)?;
        }
        Some(StreamStatus::Readable) => {
            // The hook is report-and-continue: a throwing `cancel` still
            // leaves the stream closed (spec step 4 runs the hooks after
            // the close).
            if let Some(f) = heap
                .get_property(stream, Wtf8::from_str(RS_CANCEL_KEY))
                .map(|p| p.value)
                .filter(|v| is_callable_value(*v))
            {
                let receiver = heap
                    .get_property(stream, Wtf8::from_str(RS_SOURCE_KEY))
                    .map(|p| p.value)
                    .unwrap_or(Value::Undefined);
                let _ = start_stream_hook(heap, ctx, f, receiver, reason);
            }
            close_stream(heap, ctx, stream)?;
            arm_delivery(heap, ctx, stream, callback, PendingKind::Cancel)?;
        }
        None => {
            return Err(err_type("ReadableStream.cancel: stream state is missing"));
        }
    }
    Ok(Value::Object(t))
}

/// `ReadableStream.prototype.locked`.
fn n_locked_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "locked")?;
    let locked = host(ctx, |h| h.streams.get(&handle).map(|s| s.locked))?;
    Ok(Value::Bool(locked.unwrap_or(false)))
}

// ---------------------------------------------------------------------------
// Controller natives
// ---------------------------------------------------------------------------

/// `controller.enqueue(chunk)`.
fn n_ctrl_enqueue(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "enqueue")?;
    let stream = find_stream(heap, ctx, handle)
        .ok_or_else(|| err_type("ReadableStream.enqueue: stream is gone"))?;
    let state = host(ctx, |h| {
        h.streams.get(&handle).map(|s| (s.status, s.queued))
    })?;
    let Some((status, queued)) = state else {
        return Err(err_type("ReadableStream.enqueue: stream state is missing"));
    };
    match status {
        StreamStatus::Readable => {}
        StreamStatus::Closed => {
            return Err(err_type(
                "ReadableStream.enqueue: cannot enqueue on a closed stream",
            ));
        }
        StreamStatus::Errored => {
            return Err(err_type(
                "ReadableStream.enqueue: cannot enqueue on an errored stream",
            ));
        }
    }
    if queued as usize >= MAX_CHUNKS {
        return Err(err_type(format!(
            "ReadableStream.enqueue: stream exceeds {MAX_CHUNKS} queued chunks"
        )));
    }
    let chunk = args.first().copied().unwrap_or(Value::Undefined);
    enqueue_chunk(heap, ctx, stream, chunk)?;
    Ok(Value::Undefined)
}

/// `controller.close()`.
fn n_ctrl_close(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "close")?;
    let stream = find_stream(heap, ctx, handle)
        .ok_or_else(|| err_type("ReadableStream.close: stream is gone"))?;
    let status = host(ctx, |h| h.streams.get(&handle).map(|s| s.status))?;
    match status {
        Some(StreamStatus::Readable) => {}
        Some(StreamStatus::Closed) => {
            return Err(err_type("ReadableStream.close: stream is already closed"));
        }
        Some(StreamStatus::Errored) => {
            return Err(err_type("ReadableStream.close: stream is errored"));
        }
        None => return Err(err_type("ReadableStream.close: stream state is missing")),
    }
    close_stream(heap, ctx, stream)?;
    Ok(Value::Undefined)
}

/// `controller.error(reason?)`. A second `error()` is a silent no-op (the
/// first reason wins, spec §4.9.3 step 3).
fn n_ctrl_error(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "error")?;
    let stream = find_stream(heap, ctx, handle)
        .ok_or_else(|| err_type("ReadableStream.error: stream is gone"))?;
    let status = host(ctx, |h| h.streams.get(&handle).map(|s| s.status))?;
    if matches!(status, Some(StreamStatus::Errored)) {
        return Ok(Value::Undefined);
    }
    let reason = args.first().copied().unwrap_or(Value::Undefined);
    error_stream(heap, ctx, stream, reason)?;
    Ok(Value::Undefined)
}

/// `controller.desiredSize` — the high-water mark minus the queued chunk
/// count (chunks, not bytes; see the module docs). `null` once errored
/// and `0` once closed, per spec.
fn n_ctrl_desired_size(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "desiredSize")?;
    let state = host(ctx, |h| {
        h.streams.get(&handle).map(|s| (s.status, s.hwm, s.queued))
    })?;
    let Some((status, hwm, queued)) = state else {
        return Err(err_type(
            "ReadableStream.desiredSize: stream state is missing",
        ));
    };
    Ok(match status {
        StreamStatus::Errored => Value::Null,
        StreamStatus::Closed => js_num(0.0),
        StreamStatus::Readable => js_num(hwm - queued as f64),
    })
}

// ---------------------------------------------------------------------------
// Reader natives
// ---------------------------------------------------------------------------

/// The reader's `(ctx, handle)`, refusing a released reader.
fn reader_of(heap: &mut Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let (ctx, handle) = instance_of(heap, this, what)?;
    let reader = this_object(this, what)?;
    if matches!(
        heap.get_property(reader, Wtf8::from_str(RS_RELEASED_KEY))
            .map(|p| p.value),
        Some(Value::Bool(true))
    ) {
        return Err(err_type(format!(
            "ReadableStreamDefaultReader.{what}: the reader has been released"
        )));
    }
    Ok((ctx, handle))
}

/// `reader.read()` — mint the thenable, then satisfy it from the queue or
/// leave it waiting. Returns immediately; delivery rides a delay-0 task.
fn n_reader_read(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = reader_of(heap, this, "read")?;
    let stream = find_stream(heap, ctx, handle)
        .ok_or_else(|| err_type("ReadableStreamDefaultReader.read: stream is gone"))?;
    let pending = host(ctx, |h| h.pending.len())?;
    if pending >= MAX_PENDING_READS {
        return Err(err_type(format!(
            "ReadableStreamDefaultReader.read: this context exceeds {MAX_PENDING_READS} pending reads"
        )));
    }
    let thenable = mint_unsettled(heap, ctx)?;
    let Value::Object(t) = thenable else {
        return Err(oom());
    };
    let callback = hidden_u32(heap, t, T_CB_KEY)
        .ok_or_else(|| err_type("ReadableStreamDefaultReader.read: thenable state is missing"))?;
    // Queue the read, then let the satisfier resolve whatever it can. A
    // read on an already-settled stream never waits.
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.pending_reads.push_back(callback);
        }
    })?;
    satisfy_waiters(heap, ctx, stream)?;
    Ok(Value::Object(t))
}

/// `reader.closed` — a stable thenable that fulfills when the stream
/// closes and rejects when it errors (spec §4.6.7). Minted on first read
/// and cached on the reader so identity is stable.
fn n_reader_closed(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "closed")?;
    let reader = this_object(this, "closed")?;
    if let Some(v) = heap
        .get_property(reader, Wtf8::from_str(RS_CLOSED_KEY))
        .map(|p| p.value)
        && !v.is_undefined()
    {
        return Ok(v);
    }
    let status = host(ctx, |h| h.streams.get(&handle).map(|s| s.status))?;
    let thenable = mint_unsettled(heap, ctx)?;
    let Value::Object(t) = thenable else {
        return Err(oom());
    };
    let callback = hidden_u32(heap, t, T_CB_KEY)
        .ok_or_else(|| err_type("ReadableStreamDefaultReader.closed: thenable state is missing"))?;
    match status {
        Some(StreamStatus::Errored) => {
            // Already errored: reject straight away (nothing to wait for).
            let stream = find_stream(heap, ctx, handle);
            let reason = stream
                .map(|s| error_reason(heap, s))
                .unwrap_or(Value::Undefined);
            let _ = unroot(heap, ctx, PENDING_KEY, thenable);
            settle_thenable(heap, ctx, t, Err(reason));
        }
        Some(StreamStatus::Closed) => {
            let _ = unroot(heap, ctx, PENDING_KEY, thenable);
            settle_thenable(heap, ctx, t, Ok(Value::Undefined));
        }
        Some(StreamStatus::Readable) => {
            host(ctx, |h| {
                if let Some(s) = h.streams.get_mut(&handle) {
                    s.closed_cb = Some(callback);
                }
            })?;
        }
        None => {
            return Err(err_type(
                "ReadableStreamDefaultReader.closed: stream state is missing",
            ));
        }
    }
    def_hidden(heap, reader, RS_CLOSED_KEY, Value::Object(t))?;
    Ok(Value::Object(t))
}

/// `reader.releaseLock()` — unlock the stream. Pending reads stay pending
/// (they settle when the stream does); a released reader's `read()`
/// throws (documented divergence from the spec's reader-error path).
fn n_reader_release_lock(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (ctx, handle) = instance_of(heap, this, "releaseLock")?;
    let reader = this_object(this, "releaseLock")?;
    def_hidden_raw(heap, reader, RS_RELEASED_KEY, Value::Bool(true))?;
    host(ctx, |h| {
        if let Some(s) = h.streams.get_mut(&handle) {
            s.locked = false;
        }
    })?;
    Ok(Value::Undefined)
}

/// `reader.cancel(reason?)` — the reader's flavour of the stream's
/// `cancel` (same semantics, plus the released-reader gate).
fn n_reader_cancel(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let _ = reader_of(heap, this, "cancel")?;
    n_stream_cancel(heap, this, args)
}

// ---------------------------------------------------------------------------
// Helper interface constructors
// ---------------------------------------------------------------------------

/// `new ReadableStreamDefaultReader(...)`: readers are minted by
/// `getReader()`, so a direct construction throws (the `AbortSignal`
/// arrangement: the object exists as an `instanceof` target only).
fn n_reader_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type(
        "Illegal constructor: use ReadableStream.prototype.getReader()",
    ))
}

/// `new ReadableStreamDefaultController(...)`: controllers are minted by
/// the stream constructor, so a direct construction throws.
fn n_ctrl_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(err_type(
        "Illegal constructor: controllers are created by new ReadableStream()",
    ))
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::event_loop::TaskRunner;

    /// Records every `then`/hook invocation so tests can assert on the
    /// callback contract without a VM. Optionally *executes* natives so a
    /// hook chain (`start` → `enqueue`) can be driven for real.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
        run_natives: bool,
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
            if self.run_natives
                && let Value::Object(o) = func
                && let ObjectKind::NativeFunction(f) = object_kind(o)
            {
                return f(heap, this, args).map_err(|e| InvokeError(format!("{e:?}")));
            }
            Ok(Value::Undefined)
        }
    }

    /// Task runner handing stream tasks to [`try_run_stream_task`]
    /// (mirrors how `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_stream_task(self.heap, self.ctx, &task);
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_stream_context(self.ctx);
        }
    }

    fn setup() -> Fx {
        setup_with_ctx(4100)
    }

    fn setup_with_ctx(ctx: u32) -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(ctx);
        heap.define_property_str(
            global,
            crate::bindings::CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )
        .unwrap();
        // The host table holds `global` as an unrooted `Gc`; a forced
        // collection in a test would otherwise reclaim the realm itself
        // (the production global is rooted by the realm). Keep it alive for
        // the fixture's lifetime, after the `bindings_encoding` precedent.
        let _global_root = heap.protect(Value::Object(global));
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        install_readablestream(&mut heap, global, ctx, event_loop.clone(), invoker.clone())
            .expect("install ReadableStream");
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    /// The installed constructor value.
    fn ctor_of(fx: &Fx, name: &str) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn proto_of(fx: &Fx, name: &str) -> Gc<Object> {
        let Value::Object(ctor) = ctor_of(fx, name) else {
            panic!("{name} is not an object");
        };
        match fx
            .heap
            .get_property(ctor, Wtf8::from_str("prototype"))
            .map(|p| p.value)
        {
            Some(Value::Object(p)) => p,
            v => panic!("{name}.prototype is not an object: {v:?}"),
        }
    }

    /// Drive `new ReadableStream(...)` through the constructor native with
    /// the `new.target` the engine would set.
    fn construct(fx: &mut Fx, args: &[Value]) -> Result<Value, NativeError> {
        let ctor = ctor_of(fx, "ReadableStream");
        let prev = crate::vm::set_new_target(Some(ctor));
        let r = n_stream_ctor(&mut fx.heap, Value::Undefined, args);
        crate::vm::set_new_target(prev);
        r
    }

    fn ok_construct(fx: &mut Fx, args: &[Value]) -> Value {
        construct(fx, args).unwrap_or_else(|e| panic!("new ReadableStream failed: {e:?}"))
    }

    /// Drive a prototype method native off `<Name>.prototype`.
    fn call_method(
        fx: &mut Fx,
        iface: &str,
        name: &str,
        this: Value,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let proto = proto_of(fx, iface);
        let f = match fx.heap.get_property(proto, Wtf8::from_str(name)) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("{iface}.prototype.{name} is not a function: {v:?}"),
            },
            None => panic!("{iface}.prototype.{name} missing"),
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Read a prototype accessor's getter result.
    fn call_getter(
        fx: &mut Fx,
        iface: &str,
        name: &str,
        this: Value,
    ) -> Result<Value, NativeError> {
        let proto = proto_of(fx, iface);
        let accessor = fx
            .heap
            .get_accessor(proto, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("{iface}.prototype.{name} accessor missing"));
        let Value::Object(get) = accessor.get else {
            panic!("{name} getter is not callable");
        };
        match object_kind(get) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, &[]),
            k => panic!("{name} getter is not a native: {k:?}"),
        }
    }

    /// Run the event loop until idle (delivers every armed read).
    fn drain(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    /// The settled value of a thenable, panicking if it is still pending.
    fn settled(fx: &mut Fx, thenable: Value) -> Result<Value, Value> {
        let Value::Object(o) = thenable else {
            panic!("thenable is not an object");
        };
        if let Some(v) = fx.heap.get_property(o, Wtf8::from_str(T_VAL_KEY)) {
            return Ok(v.value);
        }
        if let Some(e) = fx.heap.get_property(o, Wtf8::from_str(T_ERR_KEY)) {
            return Err(e.value);
        }
        panic!("thenable is still pending");
    }

    fn is_pending(fx: &mut Fx, thenable: Value) -> bool {
        let Value::Object(o) = thenable else {
            panic!("thenable is not an object");
        };
        fx.heap.get_property(o, Wtf8::from_str(T_VAL_KEY)).is_none()
            && fx.heap.get_property(o, Wtf8::from_str(T_ERR_KEY)).is_none()
    }

    /// A plain object with the given own data properties.
    fn plain_object(heap: &mut Heap, props: &[(&str, Value)]) -> Gc<Object> {
        let obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (k, v) in props {
            heap.define_property_str(obj, k, Property::data(*v))
                .unwrap();
        }
        obj
    }

    /// A zero-arg native that records nothing and returns `undefined` —
    /// usable as a `then` handler identity.
    fn noop_native(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// A native function value over `noop_native`.
    fn noop(fx: &mut Fx, name: &str) -> Value {
        Value::Object(
            crate::builtin_string_number::new_native_function(&mut fx.heap, name, noop_native, 0)
                .unwrap(),
        )
    }

    /// `stream.getReader()`.
    fn reader_of_stream(fx: &mut Fx, stream: Value) -> Value {
        call_method(fx, "ReadableStream", "getReader", stream, &[])
            .unwrap_or_else(|e| panic!("getReader failed: {e:?}"))
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn constructor_surface_and_globals() {
        let mut fx = setup();
        let ctor = ctor_of(&fx, "ReadableStream");
        let Value::Object(c) = ctor else {
            panic!("ReadableStream is not an object");
        };
        assert!(
            matches!(object_kind(c), ObjectKind::NativeFunction(_)),
            "ReadableStream is a native function"
        );
        assert_eq!(
            fx.heap
                .get_property(c, Wtf8::from_str("name"))
                .unwrap()
                .value,
            str_val(&mut fx, "ReadableStream")
        );
        assert_eq!(
            fx.heap
                .get_property(c, Wtf8::from_str("length"))
                .unwrap()
                .value,
            Value::Int(2)
        );
        // Both helper interfaces exist as globals with prototypes.
        let rp = proto_of(&fx, "ReadableStreamDefaultReader");
        let cp = proto_of(&fx, "ReadableStreamDefaultController");
        // toStringTag under the real symbol key, on all three prototypes.
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        for (proto, want) in [
            (proto_of(&fx, "ReadableStream"), "ReadableStream"),
            (rp, "ReadableStreamDefaultReader"),
            (cp, "ReadableStreamDefaultController"),
        ] {
            let tag = fx
                .heap
                .get_property_key(proto, PropKey::Symbol(sym))
                .unwrap()
                .value;
            assert_eq!(tag, str_val(&mut fx, want));
        }
        // `constructor` links back on the stream prototype.
        let sp = proto_of(&fx, "ReadableStream");
        assert_eq!(
            fx.heap
                .get_property(sp, Wtf8::from_str("constructor"))
                .unwrap()
                .value,
            ctor
        );
        // Illegal constructors for the two helper interfaces.
        let prev = crate::vm::set_new_target(Some(ctor_of(&fx, "ReadableStreamDefaultReader")));
        let e = n_reader_ctor(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
        crate::vm::set_new_target(prev);
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
        let prev = crate::vm::set_new_target(Some(ctor_of(&fx, "ReadableStreamDefaultController")));
        let e = n_ctrl_ctor(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
        crate::vm::set_new_target(prev);
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    /// Intern a `&str` for comparison against a hidden string slot.
    fn str_val(fx: &mut Fx, s: &str) -> Value {
        Value::Str(fx.heap.alloc_str(s).unwrap())
    }

    #[test]
    fn constructor_requires_new() {
        let mut fx = setup();
        // No new.target: the class-call rejection.
        let e = n_stream_ctor(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
        match e {
            NativeError::TypeError(m) => assert!(m.contains("new"), "{m}"),
            e => panic!("expected TypeError, got {e:?}"),
        }
        // A non-object source throws too.
        let e = construct(&mut fx, &[Value::Int(5)]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
        // ...and so does a non-object strategy.
        let e = construct(&mut fx, &[Value::Undefined, Value::Int(5)]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    #[test]
    fn start_hook_runs_synchronously_and_receives_the_controller() {
        let mut fx = setup();
        // A native `start` that enqueues through its controller argument.
        fn start_that_enqueues(
            heap: &mut Heap,
            _this: Value,
            args: &[Value],
        ) -> Result<Value, NativeError> {
            let Some(Value::Object(ctrl)) = args.first().copied() else {
                return Err(err_type("no controller"));
            };
            let chunk = Value::Str(heap.alloc_str("from-start")?);
            // `n_ctrl_enqueue` is the installed native; call it directly
            // with the controller as receiver.
            n_ctrl_enqueue(heap, Value::Object(ctrl), &[chunk])?;
            Ok(Value::Undefined)
        }
        let start = Value::Object(
            crate::builtin_string_number::new_native_function(
                &mut fx.heap,
                "start",
                start_that_enqueues,
                1,
            )
            .unwrap(),
        );
        let src = plain_object(&mut fx.heap, &[("start", start)]);
        fx.invoker.borrow_mut().run_natives = true;
        let stream = ok_construct(&mut fx, &[Value::Object(src)]);
        // `start` already ran, so the chunk is queued: a read resolves.
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        assert!(is_pending(&mut fx, read), "read delivers on a task");
        drain(&mut fx);
        let Value::Object(result) = settled(&mut fx, read).unwrap() else {
            panic!("read did not resolve to an object");
        };
        let value = fx
            .heap
            .get_property(result, Wtf8::from_str("value"))
            .unwrap()
            .value;
        assert_eq!(value, str_val(&mut fx, "from-start"));
        let done = fx
            .heap
            .get_property(result, Wtf8::from_str("done"))
            .unwrap()
            .value;
        assert_eq!(done, Value::Bool(false));
    }

    #[test]
    fn throwing_start_aborts_construction() {
        let mut fx = setup();
        fn throwing_start(
            _heap: &mut Heap,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, NativeError> {
            Err(NativeError::TypeError("boom".into()))
        }
        let start = Value::Object(
            crate::builtin_string_number::new_native_function(
                &mut fx.heap,
                "start",
                throwing_start,
                1,
            )
            .unwrap(),
        );
        let src = plain_object(&mut fx.heap, &[("start", start)]);
        fx.invoker.borrow_mut().run_natives = true;
        let e = construct(&mut fx, &[Value::Object(src)]).unwrap_err();
        assert!(matches!(e, NativeError::JsThrown(_)), "{e:?}");
        // The half-built stream never entered the table.
        assert_eq!(
            HOSTS.with(|h| h.borrow().get(&fx.ctx.0).unwrap().streams.len()),
            0
        );
    }

    #[test]
    fn enqueue_then_read_is_fifo() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        // No `start` hook: grab the controller off the stream's hidden
        // slot to enqueue from the test.
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        for word in ["a", "b", "c"] {
            let chunk = str_val(&mut fx, word);
            call_method(
                &mut fx,
                "ReadableStreamDefaultController",
                "enqueue",
                ctrl,
                &[chunk],
            )
            .unwrap();
        }
        for want in ["a", "b", "c"] {
            let read =
                call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
            drain(&mut fx);
            let Value::Object(result) = settled(&mut fx, read).unwrap() else {
                panic!("no result object")
            };
            assert_eq!(
                fx.heap
                    .get_property(result, Wtf8::from_str("value"))
                    .unwrap()
                    .value,
                str_val(&mut fx, want)
            );
            assert_eq!(
                fx.heap
                    .get_property(result, Wtf8::from_str("done"))
                    .unwrap()
                    .value,
                Value::Bool(false)
            );
        }
    }

    #[test]
    fn read_before_enqueue_waits_then_resolves() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        // Nothing queued: the read must not settle on a drain.
        drain(&mut fx);
        assert!(is_pending(&mut fx, read), "read settled with no chunk");
        // Enqueue now satisfies it on the next task.
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let chunk = str_val(&mut fx, "late");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap();
        drain(&mut fx);
        let Value::Object(result) = settled(&mut fx, read).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(result, Wtf8::from_str("value"))
                .unwrap()
                .value,
            str_val(&mut fx, "late")
        );
    }

    #[test]
    fn close_drains_queue_then_resolves_done() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let chunk = str_val(&mut fx, "only");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap();
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "close",
            ctrl,
            &[],
        )
        .unwrap();
        // First read gets the queued chunk, second reports done.
        for want_done in [false, true] {
            let read =
                call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
            drain(&mut fx);
            let Value::Object(result) = settled(&mut fx, read).unwrap() else {
                panic!("no result object")
            };
            assert_eq!(
                fx.heap
                    .get_property(result, Wtf8::from_str("done"))
                    .unwrap()
                    .value,
                Value::Bool(want_done)
            );
            if want_done {
                assert_eq!(
                    fx.heap
                        .get_property(result, Wtf8::from_str("value"))
                        .unwrap()
                        .value,
                    Value::Undefined
                );
            }
        }
    }

    #[test]
    fn error_rejects_pending_and_later_reads() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        // A read waiting when the error lands rejects with the reason.
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        assert!(is_pending(&mut fx, read));
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let reason = str_val(&mut fx, "kaboom");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "error",
            ctrl,
            &[reason],
        )
        .unwrap();
        drain(&mut fx);
        assert_eq!(settled(&mut fx, read).unwrap_err(), reason);
        // A read minted after the error rejects too.
        let late =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        assert_eq!(settled(&mut fx, late).unwrap_err(), reason);
    }

    #[test]
    fn locked_and_release_lock() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        assert_eq!(
            call_getter(&mut fx, "ReadableStream", "locked", stream).unwrap(),
            Value::Bool(false)
        );
        let reader = reader_of_stream(&mut fx, stream);
        assert_eq!(
            call_getter(&mut fx, "ReadableStream", "locked", stream).unwrap(),
            Value::Bool(true)
        );
        // A second getReader on a locked stream throws.
        let e = call_method(&mut fx, "ReadableStream", "getReader", stream, &[]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
        // Release: unlocked again, and the released reader's read throws.
        call_method(
            &mut fx,
            "ReadableStreamDefaultReader",
            "releaseLock",
            reader,
            &[],
        )
        .unwrap();
        assert_eq!(
            call_getter(&mut fx, "ReadableStream", "locked", stream).unwrap(),
            Value::Bool(false)
        );
        let e =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
        // ...and a fresh reader is allowed.
        let _ = reader_of_stream(&mut fx, stream);
    }

    #[test]
    fn enqueue_after_close_throws() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "close",
            ctrl,
            &[],
        )
        .unwrap();
        let chunk = str_val(&mut fx, "nope");
        let e = call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap_err();
        match e {
            NativeError::TypeError(m) => assert!(m.contains("closed"), "{m}"),
            e => panic!("expected TypeError, got {e:?}"),
        }
        // Closing twice throws as well.
        let e = call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "close",
            ctrl,
            &[],
        )
        .unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    #[test]
    fn desired_size_tracks_the_high_water_mark() {
        let mut fx = setup();
        // Default highWaterMark is 1 (the count-strategy default).
        let stream = ok_construct(&mut fx, &[]);
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        assert_eq!(
            call_getter(
                &mut fx,
                "ReadableStreamDefaultController",
                "desiredSize",
                ctrl
            )
            .unwrap(),
            js_num(1.0)
        );
        let chunk = str_val(&mut fx, "x");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap();
        assert_eq!(
            call_getter(
                &mut fx,
                "ReadableStreamDefaultController",
                "desiredSize",
                ctrl
            )
            .unwrap(),
            Value::Int(0)
        );
        // An explicit strategy highWaterMark is honoured.
        let strategy = plain_object(&mut fx.heap, &[("highWaterMark", Value::Int(4))]);
        let s2 = ok_construct(&mut fx, &[Value::Undefined, Value::Object(strategy)]);
        let Value::Object(s2o) = s2 else {
            panic!("not an object")
        };
        let ctrl2 = fx
            .heap
            .get_property(s2o, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        assert_eq!(
            call_getter(
                &mut fx,
                "ReadableStreamDefaultController",
                "desiredSize",
                ctrl2
            )
            .unwrap(),
            Value::Int(4)
        );
        // Closed reports 0 and errored reports null.
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "close",
            ctrl,
            &[],
        )
        .unwrap();
        assert_eq!(
            call_getter(
                &mut fx,
                "ReadableStreamDefaultController",
                "desiredSize",
                ctrl
            )
            .unwrap(),
            Value::Int(0)
        );
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "error",
            ctrl2,
            &[Value::Int(7)],
        )
        .unwrap();
        assert_eq!(
            call_getter(
                &mut fx,
                "ReadableStreamDefaultController",
                "desiredSize",
                ctrl2
            )
            .unwrap(),
            Value::Null
        );
    }

    #[test]
    fn stream_cancel_runs_the_hook_and_resolves() {
        let mut fx = setup();
        fn cancel_hook(
            _heap: &mut Heap,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, NativeError> {
            Ok(Value::Undefined)
        }
        let cancel = Value::Object(
            crate::builtin_string_number::new_native_function(
                &mut fx.heap,
                "cancel",
                cancel_hook,
                1,
            )
            .unwrap(),
        );
        let src = plain_object(&mut fx.heap, &[("cancel", cancel)]);
        let stream = ok_construct(&mut fx, &[Value::Object(src)]);
        let reason = str_val(&mut fx, "stop");
        let done = call_method(&mut fx, "ReadableStream", "cancel", stream, &[reason]).unwrap();
        assert!(is_pending(&mut fx, done), "cancel settles on a task");
        drain(&mut fx);
        assert!(settled(&mut fx, done).unwrap().is_undefined());
        // The stream is closed: reads report done, enqueue throws.
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let chunk = str_val(&mut fx, "x");
        let e = call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    #[test]
    fn reader_closed_thenable_settles_on_close_and_error() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let closed = call_getter(&mut fx, "ReadableStreamDefaultReader", "closed", reader).unwrap();
        // Identity is stable across reads.
        assert_eq!(
            call_getter(&mut fx, "ReadableStreamDefaultReader", "closed", reader).unwrap(),
            closed
        );
        assert!(is_pending(&mut fx, closed));
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "close",
            ctrl,
            &[],
        )
        .unwrap();
        assert!(
            settled(&mut fx, closed).unwrap().is_undefined(),
            "closed fulfills with undefined"
        );
        // The errored flavour rejects.
        let stream2 = ok_construct(&mut fx, &[]);
        let reader2 = reader_of_stream(&mut fx, stream2);
        let closed2 =
            call_getter(&mut fx, "ReadableStreamDefaultReader", "closed", reader2).unwrap();
        let Value::Object(s2) = stream2 else {
            panic!("not an object")
        };
        let ctrl2 = fx
            .heap
            .get_property(s2, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let reason = str_val(&mut fx, "nope");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "error",
            ctrl2,
            &[reason],
        )
        .unwrap();
        assert_eq!(settled(&mut fx, closed2).unwrap_err(), reason);
    }

    #[test]
    fn queue_cap_is_enforced() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        // Fill to the cap (no reader, so every chunk stays queued).
        for i in 0..MAX_CHUNKS {
            let chunk = Value::Int(i as i32);
            call_method(
                &mut fx,
                "ReadableStreamDefaultController",
                "enqueue",
                ctrl,
                &[chunk],
            )
            .unwrap();
        }
        let e = call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[Value::Int(0)],
        )
        .unwrap_err();
        match e {
            NativeError::TypeError(m) => assert!(m.contains("queued chunks"), "{m}"),
            e => panic!("expected TypeError, got {e:?}"),
        }
    }

    #[test]
    fn teardown_removes_host_state_and_is_idempotent() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let _ = call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        // An empty stream has no chunk to satisfy this read, so it parks
        // in the stream's waiter list rather than the host's armed-delivery
        // map (which only holds reads already promised a result).
        let waiting = HOSTS.with(|h| {
            let hosts = h.borrow();
            let host = hosts.get(&fx.ctx.0).unwrap();
            host.streams
                .values()
                .map(|s| s.pending_reads.len())
                .sum::<usize>()
        });
        assert_eq!(waiting, 1);
        remove_stream_context(fx.ctx);
        assert!(HOSTS.with(|h| !h.borrow().contains_key(&fx.ctx.0)));
        // Idempotent, and a native on the stranded stream reports the
        // gone context rather than panicking.
        remove_stream_context(fx.ctx);
        let e = call_getter(&mut fx, "ReadableStream", "locked", stream).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    #[test]
    fn contexts_are_isolated() {
        let mut a = setup_with_ctx(4200);
        let mut b = setup_with_ctx(4201);
        let sa = ok_construct(&mut a, &[]);
        let sb = ok_construct(&mut b, &[]);
        let ra = reader_of_stream(&mut a, sa);
        let Value::Object(sbo) = sb else {
            panic!("not an object")
        };
        let ctrl_b = b
            .heap
            .get_property(sbo, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let chunk = str_val(&mut b, "b-only");
        call_method(
            &mut b,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl_b,
            &[chunk],
        )
        .unwrap();
        // A's read must not observe B's chunk.
        let read = call_method(&mut a, "ReadableStreamDefaultReader", "read", ra, &[]).unwrap();
        drain(&mut a);
        assert!(is_pending(&mut a, read), "cross-context leak");
        // B's own read sees it.
        let rb = reader_of_stream(&mut b, sb);
        let read_b = call_method(&mut b, "ReadableStreamDefaultReader", "read", rb, &[]).unwrap();
        drain(&mut b);
        let Value::Object(result) = settled(&mut b, read_b).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            b.heap
                .get_property(result, Wtf8::from_str("value"))
                .unwrap()
                .value,
            str_val(&mut b, "b-only")
        );
        // Both hosts stay independent.
        assert_eq!(
            HOSTS.with(|h| h.borrow().get(&a.ctx.0).unwrap().streams.len()),
            1
        );
        assert_eq!(
            HOSTS.with(|h| h.borrow().get(&b.ctx.0).unwrap().streams.len()),
            1
        );
        remove_stream_context(a.ctx);
        assert!(HOSTS.with(|h| h.borrow().contains_key(&b.ctx.0)));
    }

    #[test]
    fn stream_and_reader_survive_a_collection_burst() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        // Root the test's own handles: locals are not GC roots.
        let base = fx.heap.protect(stream);
        fx.heap.protect(reader);
        fx.heap.protect(read);
        // Allocate a burst, then force collections mid-flight.
        for i in 0..64 {
            let _ = fx.heap.alloc_str(&format!("garbage-{i}"));
            if i % 16 == 0 {
                fx.heap.collect();
            }
        }
        fx.heap.collect();
        // The stream is still registered and the read still delivers.
        assert_eq!(
            HOSTS.with(|h| h.borrow().get(&fx.ctx.0).unwrap().streams.len()),
            1
        );
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .expect("controller slot survived")
            .value;
        let chunk = str_val(&mut fx, "post-gc");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap();
        drain(&mut fx);
        let Value::Object(result) = settled(&mut fx, read).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(result, Wtf8::from_str("value"))
                .unwrap()
                .value,
            str_val(&mut fx, "post-gc")
        );
        fx.heap.release_temp(base);
    }

    #[test]
    fn stream_from_bytes_yields_uint8_chunks_and_closes() {
        let mut fx = setup();
        let payload = vec![7u8; STREAM_CHUNK_BYTES + 3];
        let stream = stream_from_bytes(&mut fx.heap, fx.ctx, &payload).unwrap();
        let reader = reader_of_stream(&mut fx, stream);
        // First chunk: the full 64 KiB.
        let first =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        let Value::Object(r1) = settled(&mut fx, first).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(r1, Wtf8::from_str("done"))
                .unwrap()
                .value,
            Value::Bool(false)
        );
        let chunk1 = fx
            .heap
            .get_property(r1, Wtf8::from_str("value"))
            .unwrap()
            .value;
        let Value::Object(view) = chunk1 else {
            panic!("chunk is not an object")
        };
        assert!(
            matches!(
                object_kind(view),
                ObjectKind::TypedArrayView {
                    len_elems,
                    etype: crate::value::TypedArrayKind::Uint8,
                    ..
                } if len_elems as usize == STREAM_CHUNK_BYTES
            ),
            "chunk is not a Uint8Array of the expected length"
        );
        // Second chunk: the trailing 3 bytes.
        let second =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        let Value::Object(r2) = settled(&mut fx, second).unwrap() else {
            panic!("no result object")
        };
        assert!(matches!(
            fx.heap
                .get_property(r2, Wtf8::from_str("value"))
                .unwrap()
                .value,
            Value::Object(o) if matches!(object_kind(o), ObjectKind::TypedArrayView { len_elems: 3, .. })
        ));
        // Third: done.
        let third =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        let Value::Object(r3) = settled(&mut fx, third).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(r3, Wtf8::from_str("done"))
                .unwrap()
                .value,
            Value::Bool(true)
        );
        // An empty payload yields a stream that is already done.
        let empty = stream_from_bytes(&mut fx.heap, fx.ctx, &[]).unwrap();
        let r4 = reader_of_stream(&mut fx, empty);
        let read4 = call_method(&mut fx, "ReadableStreamDefaultReader", "read", r4, &[]).unwrap();
        drain(&mut fx);
        let Value::Object(rr) = settled(&mut fx, read4).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(rr, Wtf8::from_str("done"))
                .unwrap()
                .value,
            Value::Bool(true)
        );
    }

    #[test]
    fn then_registered_callbacks_fire_on_settle() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        // Register through the thenable's own `then` native.
        let Value::Object(t) = read else {
            panic!("not an object")
        };
        let then = fx
            .heap
            .get_property(t, Wtf8::from_str("then"))
            .unwrap()
            .value;
        let handler = noop(&mut fx, "handler");
        match then {
            Value::Object(o) => match object_kind(o) {
                ObjectKind::NativeFunction(n) => {
                    n(&mut fx.heap, read, &[handler]).unwrap();
                }
                k => panic!("then is not a native: {k:?}"),
            },
            v => panic!("then is not an object: {v:?}"),
        }
        assert!(
            fx.invoker.borrow().calls.borrow().is_empty(),
            "registered handler fired before settle"
        );
        // Satisfy the read, then drain: the handler fires with the result.
        let Value::Object(s) = stream else {
            panic!("not an object")
        };
        let ctrl = fx
            .heap
            .get_property(s, Wtf8::from_str(RS_CTRL_KEY))
            .unwrap()
            .value;
        let chunk = str_val(&mut fx, "v");
        call_method(
            &mut fx,
            "ReadableStreamDefaultController",
            "enqueue",
            ctrl,
            &[chunk],
        )
        .unwrap();
        drain(&mut fx);
        let calls = fx.invoker.borrow();
        let calls = calls.calls.borrow();
        assert_eq!(calls.len(), 1, "expected exactly one then callback");
        assert_eq!(calls[0].0, handler);
        assert_eq!(calls[0].1, read, "receiver is the thenable");
        assert!(
            matches!(calls[0].2.as_slice(), [Value::Object(o)] if matches!(object_kind(*o), ObjectKind::Ordinary))
        );
    }

    #[test]
    fn then_rejects_non_callable_handlers() {
        let mut fx = setup();
        let stream = ok_construct(&mut fx, &[]);
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        let Value::Object(t) = read else {
            panic!("not an object")
        };
        let then = fx
            .heap
            .get_property(t, Wtf8::from_str("then"))
            .unwrap()
            .value;
        let Value::Object(o) = then else {
            panic!("then is not an object")
        };
        let ObjectKind::NativeFunction(n) = object_kind(o) else {
            panic!("then is not a native")
        };
        let e = n(&mut fx.heap, read, &[Value::Int(1)]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
        let e = n(&mut fx.heap, read, &[Value::Undefined, Value::Int(1)]).unwrap_err();
        assert!(matches!(e, NativeError::TypeError(_)), "{e:?}");
    }

    #[test]
    fn foreign_receivers_are_rejected() {
        let mut fx = setup();
        let bogus = Value::Object(plain_object(&mut fx.heap, &[]));
        for (iface, name) in [
            ("ReadableStream", "getReader"),
            ("ReadableStream", "cancel"),
            ("ReadableStreamDefaultReader", "read"),
            ("ReadableStreamDefaultReader", "releaseLock"),
            ("ReadableStreamDefaultReader", "cancel"),
            ("ReadableStreamDefaultController", "enqueue"),
            ("ReadableStreamDefaultController", "close"),
            ("ReadableStreamDefaultController", "error"),
        ] {
            let e = call_method(&mut fx, iface, name, bogus, &[]).unwrap_err();
            assert!(
                matches!(e, NativeError::TypeError(_)),
                "{iface}.{name}: {e:?}"
            );
            // A primitive receiver throws too.
            let e = call_method(&mut fx, iface, name, Value::Int(1), &[]).unwrap_err();
            assert!(
                matches!(e, NativeError::TypeError(_)),
                "{iface}.{name}: {e:?}"
            );
        }
        for (iface, name) in [
            ("ReadableStream", "locked"),
            ("ReadableStreamDefaultReader", "closed"),
            ("ReadableStreamDefaultController", "desiredSize"),
        ] {
            let e = call_getter(&mut fx, iface, name, bogus).unwrap_err();
            assert!(
                matches!(e, NativeError::TypeError(_)),
                "{iface}.{name}: {e:?}"
            );
        }
    }

    #[test]
    fn pull_drives_the_source_when_the_queue_drains() {
        let mut fx = setup();
        // A `pull` that enqueues one chunk per call (the classic generate-
        // on-demand source).
        fn pull_once(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let Some(Value::Object(ctrl)) = args.first().copied() else {
                return Err(err_type("no controller"));
            };
            let chunk = Value::Str(heap.alloc_str("pulled")?);
            n_ctrl_enqueue(heap, Value::Object(ctrl), &[chunk])?;
            Ok(Value::Undefined)
        }
        let pull = Value::Object(
            crate::builtin_string_number::new_native_function(&mut fx.heap, "pull", pull_once, 1)
                .unwrap(),
        );
        let src = plain_object(&mut fx.heap, &[("pull", pull)]);
        fx.invoker.borrow_mut().run_natives = true;
        let stream = ok_construct(&mut fx, &[Value::Object(src)]);
        // Construction ran `pull` once (desiredSize 1 > 0, empty queue).
        let reader = reader_of_stream(&mut fx, stream);
        let read =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        let Value::Object(result) = settled(&mut fx, read).unwrap() else {
            panic!("no result object")
        };
        assert_eq!(
            fx.heap
                .get_property(result, Wtf8::from_str("value"))
                .unwrap()
                .value,
            str_val(&mut fx, "pulled")
        );
        // A second read works because the delivery re-fired `pull`.
        let read2 =
            call_method(&mut fx, "ReadableStreamDefaultReader", "read", reader, &[]).unwrap();
        drain(&mut fx);
        assert!(
            !is_pending(&mut fx, read2),
            "second pull did not feed the reader"
        );
    }

    #[test]
    fn stream_cap_is_enforced() {
        let mut fx = setup();
        for _ in 0..MAX_STREAMS {
            let _ = ok_construct(&mut fx, &[]);
        }
        let e = construct(&mut fx, &[]).unwrap_err();
        match e {
            NativeError::TypeError(m) => assert!(m.contains("live streams"), "{m}"),
            e => panic!("expected TypeError, got {e:?}"),
        }
    }
}
