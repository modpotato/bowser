//! `Blob`: the immutable byte-container surface (File API §Blob) for
//! `bowser_js`, as a bindings island.
//!
//! # What is real
//!
//! * `new Blob(parts?, options?)`: parts of string / `ArrayBuffer` /
//!   typed-array view / `Blob` concatenate in order; `options.type` is
//!   validated and lowercased; `options.endings` is accepted.
//! * `size` (byte length) and `type` getters on `Blob.prototype`; the
//!   instance itself owns nothing enumerable.
//! * `slice(start?, end?, contentType?)` with the spec's clamping
//!   (negative-from-end, `NaN` → 0, out-of-range clamps) and the same
//!   content-type processing as the constructor.
//! * `arrayBuffer()` / `text()`: promise-shaped delivery on a delay-0
//!   timer task (see "The thenable divergence" below).
//! * `stream()`: throws, because no `ReadableStream` exists in this
//!   engine (a documented gap, not a stub that lies).
//! * `Blob.prototype[Symbol.toStringTag] === "Blob"`, so
//!   `Object.prototype.toString` reports `"[object Blob]"`.
//!
//! # Storage and GC
//!
//! Byte payloads live in a Rust-side `HashMap` on this module's
//! per-context host, keyed by the `(ContextId, handle)` pair. Bytes are
//! not JS values, so the table holds no `Gc` handles and needs no
//! rooting; the `Blob` JS instance carries only the handle as a hidden
//! int property. **No `Gc` handle is ever stored in a Rust-side table**
//! — the collector hazard every holder-pattern module documents. Pending
//! `arrayBuffer()`/`text()` thenables are rooted through a hidden dense
//! holder array on the page global (the
//! [`bindings_idb`](crate::bindings_idb) request-rooting shape) and are
//! unrooted when their task fires.
//!
//! The byte table has no GC finalization hook (none is reachable from a
//! bindings island; the engine's `post_sweep_hooks` have no registration
//! path — see the `WeakRef` module's gc.rs survey), so entries live until
//! [`remove_blob_context`]. The caps below bound exactly that growth.
//!
//! # Caps (deliberate divergences)
//!
//! * [`MAX_BLOBS_PER_CTX`] = 256. The **257th construction** — including
//!   `slice()` results — in one context throws `TypeError`. Browsers have
//!   no such cap; this one bounds the Rust-side table because a freed JS
//!   `Blob` cannot release its handle.
//! * [`MAX_TOTAL_BLOB_BYTES`] = 64 MiB across a context's table, checked
//!   while parts accumulate. A blob that would push the total past the
//!   budget throws instead (checked per part, so a huge part fails before
//!   its copy).
//! * [`MAX_PENDING_BLOB_READS`] = 256 in-flight reads; the 257th returns
//!   a thenable that never settles (rooting and timer arming are
//!   skipped), mirroring the idb over-cap discipline.
//!
//! # The thenable divergence (read before promising a page this is `await`-safe)
//!
//! `arrayBuffer()` and `text()` **return a plain thenable object**
//! `{ then(onFulfilled, onRejected) }`, not a real `Promise`. No
//! promise-construction helper is `pub(crate)`-reachable from a module
//! outside `vm.rs`/`bindings.rs`: `Interp::new_promise`,
//! `Interp::promise_object`, `Interp::resolve_promise`, and `vm_call` are
//! all private, and `bindings.rs`'s `wrap_promise`/`settle_promise` ride
//! the private `GcRoots` promise table. The mission's sanctioned fallback
//! is what this implements; what still works through the engine's own
//! machinery:
//!
//! * `await blob.text()` — `vm.rs`'s `assimilate` calls `.then(res, rej)`
//!   and the module settles the read by invoking those resolver functions
//!   through the context's invoker (the production `ReentrantInvoker`
//!   routes promise-machinery callees through `reenter_call`, so the
//!   resolver interception applies and the awaiting frame resumes).
//! * `blob.text().then(cb)` — registered callbacks fire with the value.
//!
//! What does not: `then` returns the **same** thenable (the v1
//! `fetch`/`then` semantics in `bindings_storage`), there is no
//! `catch`/`finally`, and `Promise.resolve(blob.text())` fulfills with
//! the thenable **as a value** (this engine's v1 `Promise.resolve` does
//! not assimilate objects) — pages must `await` or call `.then`.
//!
//! Delivery model: each read mints a callback id in this module's
//! id-space ([`FIRST_BLOB_CALLBACK_ID`], above the resize module's
//! `0x7000_0000`) and arms a delay-0 `set_timeout` on the page's event
//! loop; [`try_run_blob_task`] is the delivery point the embedder chains
//! into `BindingRunner::try_run_task` (the idb/idle/resize shape).
//!
//! # Parts conversion, byte-for-byte
//!
//! * Strings encode as UTF-8 with lone surrogates replaced by U+FFFD
//!   (`Str::as_wtf8().to_utf8_lossy()`), the encoding standard's
//!   `ToUint8Text` shape.
//! * `ArrayBuffer` parts copy the whole store; typed-array views copy
//!   their **live** byte span, clamped against a detached or shrunk
//!   buffer exactly like `getRandomValues` resolves spans (both then
//!   read as zero bytes, never as freed memory).
//! * `Blob` parts copy the referenced blob's bytes. A `Blob` from another
//!   context is accepted when its host is alive (cross-realm parts are
//!   just bytes); a torn-down one is a `TypeError`.
//! * A part that is itself an **array flattens one level**, per the
//!   module brief — Chrome rejects nested arrays where this flattens
//!   them; a doubly nested array throws, since level-2 elements are
//!   subject to the same BlobPart rules. A documented divergence.
//! * `parts` must be an array (the `ObjectKind::Array` tag): no
//!   `@@iterator`-driven sequence conversion, so `new Blob("abc")`
//!   throws where a browser splits the string iterably. Documented.
//! * `options` accepts only objects, `null`, and `undefined` (the empty
//!   dictionary per WebIDL); anything else throws.
//!
//! # Type and endings
//!
//! `type`/`contentType` strings are HTTP-whitespace-stripped, then
//! **emptied** if any character sits outside printable ASCII
//! `U+0020..=U+007E` (the spec's gate, byte-checked — every non-ASCII
//! byte is `>= 0x80`), else ASCII-lowercased. `endings` is read and
//! ignored: no `\n`/`\r\n` translation happens, `'transparent'` and
//! `'native'` behave identically (single-platform engine: every newline
//! is already native). Both divergences are accepted-by-brief.
//!
//! # WIRING (orchestrator)
//!
//! This is an unwired island. The orchestrator adds, and nothing else:
//!
//! * `lib.rs`: `mod bindings_blob;` (with a doc line, alphabetical next
//!   to `bindings_abort`).
//! * `bindings.rs`, in `install_web_apis_inner`:
//!   `crate::bindings_blob::install_blob(heap, global, ContextId(id), apis.event_loop.clone(), apis.invoker.clone())?;`
//! * `bindings.rs`, in `remove_context`:
//!   `crate::bindings_blob::remove_blob_context(id);`
//! * `bindings.rs`, in `BindingRunner::try_run_task`'s `Task::FireTimer`
//!   chain (after the resize module's call):
//!   `if crate::bindings_blob::try_run_blob_task(self.heap, ctx, task) { return true; }`

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, JsInvoker, arg_to_string, def_accessor, def_native, err_type,
    with_temp_root,
};
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::{js_num, new_native_constructor, typed_array_parts};
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::{Wtf8, Wtf8Buf};

/// Hidden property on the page global holding the blob holder object:
/// itself an ordinary object whose hidden dense [`PENDING_KEY`] array
/// roots every in-flight read thenable.
const BLOB_HOLDER_KEY: &str = "\u{0}bowser:blob";

/// Hidden property on the holder naming its context.
const HOLDER_CTX_KEY: &str = "\u{0}bowser:blob-holder-ctx";

/// Hidden dense-array property on the holder indexing in-flight
/// thenables in creation order (the idb `open`-array shape).
const PENDING_KEY: &str = "\u{0}bowser:blob-pending";

/// Hidden context tag on each `Blob` instance.
const BLOB_CTX_KEY: &str = "\u{0}bowser:blob-ctx";

/// Hidden handle int on each `Blob` instance: the key into the host's
/// byte table.
const BLOB_ID_KEY: &str = "\u{0}bowser:blob-id";

/// Hidden byte-length int on each instance (immutable; mirrors the
/// table entry, cheaper than a host probe per `size` read).
const BLOB_SIZE_KEY: &str = "\u{0}bowser:blob-size";

/// Hidden processed-type string on each instance.
const BLOB_TYPE_KEY: &str = "\u{0}bowser:blob-type";

/// Hidden context tag on each read thenable.
const READ_CTX_KEY: &str = "\u{0}bowser:blob-read-ctx";

/// Hidden callback id on each read thenable (the fire-time match key).
const READ_CB_KEY: &str = "\u{0}bowser:blob-read-cb";

/// Hidden kind int on each thenable: 0 = `arrayBuffer`, 1 = `text`.
const READ_KIND_KEY: &str = "\u{0}bowser:blob-read-kind";

/// Hidden settled-fulfillment slot: presence means the read settled and
/// the stored value is the deliverable.
const READ_VAL_KEY: &str = "\u{0}bowser:blob-read-val";

/// Hidden settled-rejection slot: presence means the read settled
/// rejected, the stored value being the reason.
const READ_ERR_KEY: &str = "\u{0}bowser:blob-read-err";

/// Hidden dense array of registered fulfill callbacks on the thenable.
const READ_F_KEY: &str = "\u{0}bowser:blob-read-f";

/// Hidden dense array of registered reject callbacks on the thenable.
const READ_R_KEY: &str = "\u{0}bowser:blob-read-r";

/// Base offset of this module's callback ids. Sits above the resize
/// module's `0x7000_0000`; every live module's ids stay disjoint (see
/// `bindings_timers`'s id-space convention). Ids at and above
/// `0x8000_0000` exceed `i32::MAX`, so they *store* as negative `Int`
/// values — every comparison goes through `as u32`, the round-trip the
/// idb/resize modules use.
pub const FIRST_BLOB_CALLBACK_ID: u32 = 0x8000_0000;

/// Live blob-table entries per context: the 257th construction (a
/// `slice()` result included) throws. See the module docs' caps section.
pub const MAX_BLOBS_PER_CTX: usize = 256;

/// Total bytes across a context's blob table. Parts are checked as they
/// accumulate, so an over-budget blob fails before its copy completes.
pub const MAX_TOTAL_BLOB_BYTES: usize = 64 * 1024 * 1024;

/// In-flight reads per context; over-cap reads return never-settling
/// thenables (the idb over-cap shape: unbounded growth is the enemy).
pub const MAX_PENDING_BLOB_READS: usize = 256;

/// What a pending read delivers when its delay-0 task fires.
#[derive(Clone, Copy, PartialEq)]
enum ReadKind {
    /// A fresh `ArrayBuffer` carrying the bytes (proto-linked so
    /// `instanceof ArrayBuffer` holds where the intrinsics ran).
    ArrayBuffer,
    /// The bytes decoded lossily as UTF-8 (USVString parity).
    Text,
}

impl ReadKind {
    /// The hidden int tag stored on the thenable.
    fn tag(self) -> i32 {
        match self {
            ReadKind::ArrayBuffer => 0,
            ReadKind::Text => 1,
        }
    }
}

/// One armed read: the timer to cancel on teardown, the blob whose
/// bytes are delivered, and the delivery kind.
struct PendingRead {
    timer: TimerId,
    blob: u32,
    kind: ReadKind,
}

/// Per-page blob state, keyed by context id: the byte table, its running
/// byte total, the pending read map, and the host anchors every native
/// resolves state through. Holds **no `Gc` handles**; the global and the
/// holder are reached through `get_property` at use time.
struct BlobHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    global: Gc<Object>,
    /// Handle → payload. Handles are dense and never reused until the
    /// context dies, so a stale hidden id on a forged instance reads
    /// nothing (the honest failure).
    blobs: HashMap<u32, Vec<u8>>,
    /// Sum of `blobs` values; maintained on insert, checked by the caps.
    total_bytes: usize,
    /// Callback id → the armed read. Consumed by `try_run_blob_task`.
    pending: HashMap<u32, PendingRead>,
    next_handle: u32,
    next_callback: u32,
}

impl BlobHost {
    /// Next handle for a fresh blob.
    fn next_handle(&mut self) -> u32 {
        let id = self.next_handle;
        self.next_handle = id.wrapping_add(1);
        id
    }

    /// Next callback id in this module's space; wraps back to
    /// [`FIRST_BLOB_CALLBACK_ID`] at the u32 ceiling.
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if id == u32::MAX {
            FIRST_BLOB_CALLBACK_ID
        } else {
            id.wrapping_add(1)
        };
        id
    }
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, BlobHost>> = RefCell::new(HashMap::new());
}

// ---------------------------------------------------------------------------
// Installation / teardown / task delivery
// ---------------------------------------------------------------------------

/// Install the `Blob` constructor and `Blob.prototype` on the page's
/// global. `event_loop` carries the read-delivery timers and `invoker`
/// invokes the registered `.then` callbacks when a read settles; the
/// argument pair matches [`install_idb`](crate::bindings_idb::install_idb).
///
/// Reinstalling for an installed `ctx` replaces the host (the old byte
/// table and pending timers are dropped by [`remove_blob_context`]);
/// install once per fresh [`ContextId`].
// WIRING: called from `install_web_apis_inner` in bindings.rs (see the
// module docs).
pub(crate) fn install_blob(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: an ordinary object rooting in-flight read thenables
    // through a hidden dense array (the idb holder shape; reachable from
    // the global, so everything under it survives collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let pending = heap.new_dense_array()?;
        heap.define_property_str(holder, PENDING_KEY, Property::data(Value::Object(pending)))?;
        heap.define_property_str(
            holder,
            HOLDER_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(
            global,
            BLOB_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            BlobHost {
                event_loop,
                invoker,
                global,
                blobs: HashMap::new(),
                total_bytes: 0,
                pending: HashMap::new(),
                next_handle: 0,
                next_callback: FIRST_BLOB_CALLBACK_ID,
            },
        );
    });

    // The constructor: a native ctor (IsConstructor holds; `new` reaches
    // it through `active_new_target`, plain calls fail the new.target
    // gate), the `prototype` with its methods, and the `Symbol.toStringTag`.
    let ctor =
        new_native_constructor(heap, "Blob", n_blob_ctor, 2).map_err(|_| ApiError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            // The class prototype's parent is the realm's
            // `Object.prototype` when one exists (a bare test heap
            // leaves the fresh object's null prototype).
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            def_accessor(heap, proto, "size", n_size_get, n_readonly_set)?;
            def_accessor(heap, proto, "type", n_type_get, n_readonly_set)?;
            def_native(heap, proto, "slice", n_slice)?;
            def_native(heap, proto, "arrayBuffer", n_array_buffer)?;
            def_native(heap, proto, "text", n_text)?;
            def_native(heap, proto, "stream", n_stream)?;
            define_to_string_tag(heap, proto, "Blob")?;
            Ok::<(), AllocError>(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))?;
        heap.define_property_str(global, "Blob", Property::data(Value::Object(ctor)))?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key — the
/// `define_to_string_tag` idiom from `builtin_collections` (it is
/// private there, so this module carries its own twin).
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

/// Tear down a context's blob state; call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Cancels every pending read timer, drops the byte table, and
/// forgets the host. Safe for a context that never installed blobs, and
/// idempotent.
pub(crate) fn remove_blob_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for read in host.pending.values() {
            host.event_loop.clear_timeout(read.timer);
        }
    }
}

/// Run one event-loop task if its callback id belongs to this module.
/// Returns `false` for foreign ids so the embedder's runner can chain
/// this after
/// [`try_run_resize_task`](crate::bindings_resize::try_run_resize_task).
///
/// The read settles and delivers here (never synchronously inside
/// `arrayBuffer()`/`text()`, so page code can register `.then` callbacks
/// after the call returns). The thenable leaves the holder when its
/// dispatch starts; already-registered callbacks are snapshot before any
/// invocation (mid-dispatch registrations land on the settled thenable's
/// immediate path).
pub(crate) fn try_run_blob_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    // Consume the pending entry under one host borrow, releasing it
    // before any heap work or JS invocation (a callback can re-enter
    // this module's host table via `new Blob()`).
    let found = HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx.0)
            .and_then(|h| h.pending.remove(&callback))
    });
    let Some(read) = found else {
        return false;
    };
    // Every path from here reports `true` (ours, handled) — even the
    // missing-thenable drop path (context torn down mid-flight).
    let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
        return true;
    };
    let _ = unroot_thenable(heap, ctx, thenable);
    deliver_read(heap, ctx, thenable, read);
    true
}

/// Run `f` against the calling context's [`BlobHost`].
fn host<R>(ctx: u32, f: impl FnOnce(&mut BlobHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("Blob: context is gone"))
    })
}

/// The blob-holder object on the page global.
fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = host(ctx.0, |h| h.global)?;
    match heap.get_property(global, Wtf8::from_str(BLOB_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Ok(o),
            _ => Err(err_type("Blob: context is gone")),
        },
        None => Err(err_type("Blob: context is gone")),
    }
}

/// Find the thenable whose hidden callback id matches `callback` by
/// scanning the holder's pending array (the handle lives only in the
/// heap, never in Rust-side state).
fn find_thenable_by_cb(heap: &Heap, ctx: ContextId, callback: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ctx).ok()?;
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(PENDING_KEY))?
        .value
    else {
        return None;
    };
    let len = heap.dense_len(pending);
    for i in 0..len {
        let Some(Value::Object(thenable)) = heap.dense_get(pending, i) else {
            continue;
        };
        if let Some(p) = heap.get_property(thenable, Wtf8::from_str(READ_CB_KEY))
            && let Value::Int(cb) = p.value
            && cb as u32 == callback
        {
            return Some(thenable);
        }
    }
    None
}

/// Remove the fired thenable from the holder's pending array (page code
/// may keep its own reference; the holder's job ends at the fire). The
/// dense store has no in-place delete, so the array is rebuilt without
/// the entry (the `removeEventListener` rebuild idiom).
fn unroot_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    thenable: Gc<Object>,
) -> Result<(), NativeError> {
    let holder = holder_of(heap, ctx)?;
    let pending = match heap.get_property(holder, Wtf8::from_str(PENDING_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Err(err_type("Blob: context is gone")),
        },
        None => return Err(err_type("Blob: context is gone")),
    };
    let len = heap.dense_len(pending);
    for i in 0..len {
        match heap.dense_get(pending, i) {
            Some(Value::Object(candidate)) if candidate == thenable => {
                let fresh = heap.new_dense_array()?;
                for j in 0..len {
                    if let Some(v) = heap.dense_get(pending, j) {
                        if let Value::Object(o) = v
                            && o == thenable
                        {
                            continue;
                        }
                        heap.dense_push(fresh, v)
                            .map_err(|_| NativeError::OutOfMemory)?;
                    }
                }
                heap.define_property_str(
                    holder,
                    PENDING_KEY,
                    Property::data(Value::Object(fresh)),
                )?;
                return Ok(());
            }
            _ => continue,
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The constructor and parts conversion
// ---------------------------------------------------------------------------

/// `new Blob(parts?, options?)` (File API §2.3.2): validate and read the
/// parts, resolve the realm and prototype, store the bytes in the
/// context's table, and build the instance.
///
/// Called without `new` fails the `new.target` gate (`TypeError`), the
/// spec's class-call rejection; `Reflect.construct(Blob, [...])` keeps
/// working through the same `new.target` resolution.
fn n_blob_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    // Parts: absent/undefined/null are the empty sequence; anything else
    // must be the array directly (no @@iterator sequence conversion —
    // a documented divergence in the module docs).
    let raw_parts = match args.first().copied() {
        None | Some(Value::Undefined) | Some(Value::Null) => None,
        // A top-level string is accepted as a one-element string
        // sequence (Chrome parity: strings are iterable, so the WebIDL
        // sequence conversion sees one part per unit and the bytes
        // reassemble to the original string).
        Some(Value::Str(s)) => {
            let arr = heap.new_dense_array()?;
            heap.dense_push(arr, Value::Str(s))?;
            Some(Value::Object(arr))
        }
        Some(v) => Some(v),
    };
    // Options: the WebIDL dictionary; only objects/null/undefined pass.
    let options = options_object(args.get(1).copied(), "Blob")?;
    let ty = read_blob_options(heap, options)?;
    // Realm + prototype resolve BEFORE any conversion side effects or
    // table insert, so a mid-read getter that throws leaves no state.
    let ctx = ContextId(ctor_context(heap, "Blob")?);
    let proto = ctor_proto(heap);
    // Validate the parts shape before accumulating bytes: a non-array
    // `parts` fails fast here.
    let parts = match raw_parts {
        None => None,
        Some(v) => {
            let Value::Object(o) = v else {
                return Err(err_type("Blob: parts argument must be an array"));
            };
            if !matches!(object_kind(o), ObjectKind::Array) {
                return Err(err_type("Blob: parts argument must be an array"));
            }
            Some(o)
        }
    };
    let bytes = collect_parts(heap, ctx, parts)?;
    // Caps: count first (the exact 257th construction throws), byte
    // total second — `collect_parts` already enforced the per-part
    // budget, so this only guards the table's entry count.
    let count = host(ctx.0, |h| h.blobs.len())?;
    if count >= MAX_BLOBS_PER_CTX {
        return Err(err_type(format!(
            "Blob: this context exceeds {MAX_BLOBS_PER_CTX} live blobs"
        )));
    }
    let handle = host(ctx.0, |h| {
        let handle = h.next_handle();
        h.blobs.insert(handle, bytes.clone());
        h.total_bytes += bytes.len();
        handle
    })?;
    build_blob_instance(heap, ctx, handle, bytes.len(), &ty, proto)
}

/// The options dictionary: `type` (processed per
/// [`process_blob_type`]) and `endings` (read for its observable side
/// effects only — both spellings behave identically, the divergence in
/// the module docs).
fn read_blob_options(heap: &mut Heap, options: Option<Gc<Object>>) -> Result<String, NativeError> {
    let Some(obj) = options else {
        return Ok(String::new());
    };
    let ty = match dict_lookup(heap, obj, "type")? {
        Some(v) if !v.is_undefined() => process_blob_type(&arg_to_string(heap, v)?),
        _ => String::new(),
    };
    let _ = dict_lookup(heap, obj, "endings")?;
    Ok(ty)
}

/// An `Object?` options argument per WebIDL: absent, `undefined`, or
/// `null` mean the empty dictionary; any other non-object throws
/// `TypeError` (the `read_event_init` rule every init reader in
/// `bindings.rs` enforces; this module carries its own twin).
fn options_object(init: Option<Value>, what: &str) -> Result<Option<Gc<Object>>, NativeError> {
    match init {
        None | Some(Value::Undefined) | Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(Some(o)),
        Some(_) => Err(err_type(format!(
            "{what}: options argument must be an object"
        ))),
    }
}

/// One dictionary member: an own data property, else an own accessor's
/// getter (run with the dictionary as receiver, rooted across the call —
/// the keyboard island's `dict_lookup` shape). `None` when absent.
fn dict_lookup(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<Option<Value>, NativeError> {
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
    // Running the getter executes script and may collect: root the
    // receiver across the call.
    let receiver = Value::Object(obj);
    let base = heap.protect(receiver);
    let r = crate::builtin_object_array::call_function(heap, Value::Object(getter), receiver, &[]);
    heap.release_temp(base);
    Ok(Some(r?))
}

/// HTTP-whitespace-strip, printable-ASCII gate, and ASCII-lowercase
/// (File API §2.3.2's type processing). `"  Text/PLAIN  "` →
/// `"text/plain"`; any byte outside `0x20..=0x7E` empties the result.
/// Byte-level checks make the ASCII range exact for WTF-8 content.
fn process_blob_type(input: &str) -> String {
    let trimmed = input
        .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'))
        .to_ascii_lowercase();
    if trimmed.bytes().any(|b| !(0x20..=0x7E).contains(&b)) {
        return String::new();
    }
    trimmed
}

/// The realm id baked onto the constructor at install, reached through
/// `new.target` (a constructor call has no receiver to mine; the
/// keyboard island's `ctor_context` shape).
fn ctor_context(heap: &Heap, what: &str) -> Result<u32, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(err_type(format!(
            "{what}: constructor called without new.target (use new)"
        )));
    };
    match heap.get_property(ctor, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(id as u32),
            _ => Err(err_type(format!(
                "{what}: constructor called with invalid context"
            ))),
        },
        None => Err(err_type(format!(
            "{what}: constructor called without a context"
        ))),
    }
}

/// The prototype link for a construction: `new.target.prototype` when
/// it names an object (keeps `Reflect.construct` and subclasses
/// honest), else the installed `Blob.prototype` resolved off the page
/// global, else `None` (a bare heap's null-prototype shape).
fn ctor_proto(heap: &Heap) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    None
}

/// Build one `Blob` instance: hidden ctx/handle/size/type slots and
/// nothing else (the getters live on the prototype). `proto` is the
/// resolved `[[Prototype]]`.
fn build_blob_instance(
    heap: &mut Heap,
    ctx: ContextId,
    handle: u32,
    size: usize,
    ty: &str,
    proto: Option<Gc<Object>>,
) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        if let Some(p) = proto {
            heap.set_prototype(obj, Value::Object(p));
        }
        def_hidden(heap, obj, BLOB_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, obj, BLOB_ID_KEY, Value::Int(handle as i32))?;
        def_hidden(heap, obj, BLOB_SIZE_KEY, js_num(size as f64))?;
        let ty_str = heap.alloc_str(ty)?;
        def_hidden(heap, obj, BLOB_TYPE_KEY, Value::Str(ty_str))?;
        Ok(Value::Object(obj))
    })
}

/// A hidden (non-enumerable) data slot: writable by the engine's own
/// rewrite path, invisible to enumeration. The idb `def` idiom with the
/// attributes spelled out.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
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
    .map_err(NativeError::from)
}

/// One array element through the property store (`get_property` keyed by
/// the canonical decimal index), not `dense_get`: the VM materializes
/// array literals into property storage, where `dense_get` reports
/// `None` for every index and a hole or an out-of-range index reads as
/// `undefined` — the "not a valid BlobPart" error both ways.
fn element(heap: &Heap, arr: Gc<Object>, i: u64) -> Value {
    let key = Wtf8Buf::from(i.to_string().as_str());
    match heap.get_property(arr, key.as_wtf8()) {
        Some(p) => p.value,
        None => Value::Undefined,
    }
}

/// Convert the parts array into the blob's byte payload. Each part:
/// string → UTF-8 bytes; `ArrayBuffer` → its whole store; typed-array
/// view → its live span; `Blob` → the referenced bytes; an array → one
/// flattened level (level-2 elements follow the same rules).
///
/// The per-part byte budget is checked as parts accumulate, so an
/// over-budget blob throws before any oversized copy.
fn collect_parts(
    heap: &mut Heap,
    ctx: ContextId,
    parts: Option<Gc<Object>>,
) -> Result<Vec<u8>, NativeError> {
    let mut out = Vec::new();
    let Some(arr) = parts else {
        return Ok(out);
    };
    let len = array_len_of(heap, arr);
    for i in 0..len {
        collect_one_part(heap, ctx, element(heap, arr, i as u64), &mut out)?;
    }
    Ok(out)
}

/// Append one part's bytes to `out`, flattening nested arrays one level.
fn collect_one_part(
    heap: &mut Heap,
    ctx: ContextId,
    part: Value,
    out: &mut Vec<u8>,
) -> Result<(), NativeError> {
    match part {
        Value::Undefined | Value::Null => Err(err_type(
            "Blob: parts entry must be a string, ArrayBuffer, typed array, or Blob",
        )),
        Value::Str(s) => {
            let text = s.as_wtf8().to_utf8_lossy().into_owned();
            check_part_budget(ctx, out.len(), text.len())?;
            out.extend_from_slice(text.as_bytes());
            Ok(())
        }
        Value::Object(o) => match object_kind(o) {
            ObjectKind::Array => {
                // One flattened level: level-2 entries go through the
                // same part rules (a documented divergence — browsers
                // reject the nested array outright).
                let len = array_len_of(heap, o);
                for j in 0..len {
                    let inner = element(heap, o, j as u64);
                    if matches!(inner, Value::Object(ref io) if matches!(object_kind(*io), ObjectKind::Array))
                    {
                        return Err(err_type("Blob: parts may nest arrays only one level"));
                    }
                    collect_one_part(heap, ctx, inner, out)?;
                }
                Ok(())
            }
            ObjectKind::ArrayBuffer => {
                let bytes = heap.object_bytes(o).map(|b| b.to_vec()).unwrap_or_default();
                check_part_budget(ctx, out.len(), bytes.len())?;
                out.extend_from_slice(&bytes);
                Ok(())
            }
            ObjectKind::TypedArrayView { .. } => {
                let Some((buffer, byte_offset, len_elems, etype)) = typed_array_parts(heap, o)
                else {
                    return Err(err_type("Blob: parts entry is not a valid typed array"));
                };
                // Live-span clamp: a detached buffer carries no store
                // and a shrunk one may end before the view's end; both
                // read as the shorter (possibly empty) span, never as a
                // read into freed bytes (the `getRandomValues`
                // resolution discipline).
                let buf_len = heap
                    .object_bytes(buffer)
                    .map(|b| b.len() as u64)
                    .unwrap_or(0);
                let start = byte_offset;
                let span = len_elems
                    .saturating_mul(etype.size() as u64)
                    .min(buf_len.saturating_sub(start)) as usize;
                let start = start as usize;
                let end = start + span;
                let bytes = heap
                    .object_bytes(buffer)
                    .map(|b| b[start..end].to_vec())
                    .unwrap_or_default();
                check_part_budget(ctx, out.len(), bytes.len())?;
                out.extend_from_slice(&bytes);
                Ok(())
            }
            _ => {
                // A Blob instance: identified by its hidden ctx + handle
                // pair. Any other object is an invalid part.
                let (blob_ctx, handle) = blob_identity_of(heap, o)?;
                let bytes =
                    host(blob_ctx.0, |h| h.blobs.get(&handle).cloned())?.ok_or_else(|| {
                        err_type("Blob: parts entry is a Blob from a torn-down context")
                    })?;
                check_part_budget(ctx, out.len(), bytes.len())?;
                out.extend_from_slice(&bytes);
                Ok(())
            }
        },
        // Numbers, booleans, symbols, bigints: not BlobParts.
        _ => Err(err_type(
            "Blob: parts entry must be a string, ArrayBuffer, typed array, or Blob",
        )),
    }
}

/// The running-total check for one appended chunk: the blob under
/// construction plus the table's committed bytes must stay inside
/// [`MAX_TOTAL_BLOB_BYTES`]. Checked before the copy, so a huge part
/// fails without first materializing.
fn check_part_budget(ctx: ContextId, so_far: usize, next: usize) -> Result<(), NativeError> {
    let committed = host(ctx.0, |h| h.total_bytes)?;
    let over = committed
        .checked_add(so_far)
        .and_then(|a| a.checked_add(next))
        .is_none_or(|total| total > MAX_TOTAL_BLOB_BYTES);
    if over {
        return Err(err_type(format!(
            "Blob: this context exceeds the {}-byte blob budget",
            MAX_TOTAL_BLOB_BYTES
        )));
    }
    Ok(())
}

/// `(ctx, handle)` off a Blob instance's hidden keys.
fn blob_identity_of(heap: &Heap, obj: Gc<Object>) -> Result<(ContextId, u32), NativeError> {
    let ctx = read_hidden_int(heap, obj, BLOB_CTX_KEY)
        .ok_or_else(|| err_type("Blob: value is not a Blob instance"))?;
    let handle = read_hidden_int(heap, obj, BLOB_ID_KEY)
        .ok_or_else(|| err_type("Blob: value is not a Blob instance"))?;
    Ok((ContextId(ctx as u32), handle as u32))
}

/// Blob brand check for sibling modules (`FormData.append`'s Blob
/// overload dispatches on a real Blob, not any object): reads the
/// engine-written non-configurable hidden identity pair.
pub(crate) fn is_blob_value(heap: &Heap, v: Value) -> bool {
    let Value::Object(o) = v else {
        return false;
    };
    read_hidden_int(heap, o, BLOB_CTX_KEY).is_some()
        && read_hidden_int(heap, o, BLOB_ID_KEY).is_some()
}

/// Payload bytes plus the blob's `type` leg, or the error that
/// stopped the read.
type BlobBody = Result<(Vec<u8>, Option<String>), NativeError>;

/// Register bytes owned by a sibling binding as a Blob payload on an
/// existing object. `File` instances inherit `Blob.prototype`, so they
/// must carry the same hidden identity slots as a Blob: without them the
/// inherited `arrayBuffer()`/`text()`/`size` would fail on a File even
/// though the object Really Is A Blob. The payload is cloned into this
/// context's bounded table; `remove_blob_context` reclaims it.
pub(crate) fn attach_blob_payload(
    heap: &mut Heap,
    ctx: ContextId,
    target: Gc<Object>,
    bytes: &[u8],
    ty: &str,
) -> Result<(), NativeError> {
    let handle = host(ctx.0, |h| {
        if h.blobs.len() >= MAX_BLOBS_PER_CTX {
            return Err(err_type("Blob: this context exceeds the live blob cap"));
        }
        if h.total_bytes.saturating_add(bytes.len()) > MAX_TOTAL_BLOB_BYTES {
            return Err(err_type("Blob: this context exceeds the total byte cap"));
        }
        let handle = h.next_handle();
        h.blobs.insert(handle, bytes.to_vec());
        h.total_bytes += bytes.len();
        Ok(handle)
    })??;
    let ty_value = Value::Str(heap.alloc_str(ty)?);
    with_temp_root(heap, ty_value, |heap| {
        with_temp_root(heap, Value::Object(target), |heap| {
            def_hidden(heap, target, BLOB_CTX_KEY, Value::Int(ctx.0 as i32))?;
            def_hidden(heap, target, BLOB_ID_KEY, Value::Int(handle as i32))?;
            def_hidden(heap, target, BLOB_SIZE_KEY, js_num(bytes.len() as f64))?;
            def_hidden(heap, target, BLOB_TYPE_KEY, ty_value)?;
            Ok(())
        })
    })
}

/// The payload bytes and processed `type` of a real Blob, for
/// sibling modules that accept a Blob where the platform must
/// serialize it (`fetch`'s `init.body`). `None` for a non-Blob
/// value (the caller decides how to report that); the `type` leg
/// is `None` when the instance carries none or it is empty.
///
/// This is the one sanctioned cross-module read into the host
/// table: bytes are cloned out (the fetch pool thread owns the
/// clone after submit; no `Gc` handle crosses the thread), and
/// the type is read off the instance's hidden slot, not
/// re-derived, so a doctored `type` getter cannot lie to the wire.
pub(crate) fn fetch_body_bytes_of(heap: &Heap, v: Value) -> Option<BlobBody> {
    if !is_blob_value(heap, v) {
        return None;
    }
    let Value::Object(o) = v else {
        return None;
    };
    let (ctx, handle) = blob_of(heap, o, "fetch body").ok()?;
    let bytes = match host(ctx.0, |h| h.blobs.get(&handle).cloned()) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            return Some(Err(err_type("fetch: Blob bytes are no longer reachable")));
        }
        Err(e) => return Some(Err(e)),
    };
    let ty = match heap.get_property(o, Wtf8::from_str(BLOB_TYPE_KEY)) {
        Some(p) => match p.value {
            Value::Str(s) => {
                let t = s.as_wtf8().to_string();
                if t.is_empty() { None } else { Some(t) }
            }
            _ => None,
        },
        None => None,
    };
    Some(Ok((bytes, ty)))
}

/// Read a hidden int property, `None` when absent or non-int.
fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Int(i) => Some(i),
            _ => None,
        },
        None => None,
    }
}

/// `length` as u32 off a dense array (0 when absent/non-int).
fn array_len_of(heap: &Heap, obj: Gc<Object>) -> u32 {
    match heap.get_property(obj, Wtf8::from_str("length")) {
        Some(p) => match p.value {
            Value::Int(i) if i >= 0 => i as u32,
            _ => 0,
        },
        None => 0,
    }
}

// ---------------------------------------------------------------------------
// Blob.prototype
// ---------------------------------------------------------------------------

/// The readonly no-op setter every accessor pairs with: assignments to
/// readonly attributes are silently ignored in sloppy mode and throw in
/// strict mode (the engine-wide `n_readonly_set` convention; that
/// native is private to `bindings.rs`, so this is the module's twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `Blob.prototype.size`: the byte length, read off the hidden slot
/// (which mirrors the table entry — a `Blob` is immutable, so the slot
/// never goes stale).
fn n_size_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "size")?;
    Ok(js_num(read_size_of(heap, o)? as f64))
}

/// `Blob.prototype.type`: the processed content type (empty string when
/// none was set or the value failed validation).
fn n_type_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "type")?;
    match heap.get_property(o, Wtf8::from_str(BLOB_TYPE_KEY)) {
        Some(p) => Ok(p.value),
        None => Err(err_type("type: receiver is not a Blob")),
    }
}

/// The receiver as an object, or the shared invalid-receiver error.
fn this_object(this: Value, what: &str) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type(format!("Blob.{what}: invalid receiver"))),
    }
}

/// The hidden size slot as u64: integral values store as `Int` (and
/// above `i32::MAX` as integral `Float`s through `js_num`), both read
/// here. Anything else means the receiver is not a Blob.
fn read_size_of(heap: &Heap, o: Gc<Object>) -> Result<u64, NativeError> {
    match heap.get_property(o, Wtf8::from_str(BLOB_SIZE_KEY)) {
        Some(p) => match p.value {
            Value::Int(i) if i >= 0 => Ok(i as u64),
            Value::Float(f) if f >= 0.0 && f.fract() == 0.0 => Ok(f as u64),
            _ => Err(err_type("Blob: receiver is not a Blob instance")),
        },
        None => Err(err_type("Blob: receiver is not a Blob instance")),
    }
}

/// The blob identity off an instance's hidden keys: `(ctx, handle)`.
/// Every method shares this brand check — the hidden pair is engine-
/// written and non-configurable, so a forged plain object fails it.
fn blob_of(heap: &Heap, o: Gc<Object>, what: &str) -> Result<(ContextId, u32), NativeError> {
    let ctx = read_hidden_int(heap, o, BLOB_CTX_KEY)
        .ok_or_else(|| err_type(format!("Blob.{what}: receiver is not a Blob")))?;
    let handle = read_hidden_int(heap, o, BLOB_ID_KEY)
        .ok_or_else(|| err_type(format!("Blob.{what}: receiver is not a Blob")))?;
    Ok((ContextId(ctx as u32), handle as u32))
}

/// `Blob.prototype.slice(start?, end?, contentType?)` (File API
/// §2.3.5): a new `Blob` over the byte range the spec's clamping
/// selects, with `contentType` processed exactly like the constructor's
/// `type`.
///
/// Clamp rules (File API `slice`, `size` from the hidden slot):
/// * absent/`undefined` start → 0; absent end → size.
/// * `NaN` start/end → 0 (then the usual clamp).
/// * negative values count from the end (`size - |v|`), clamped into
///   `[0, size]`; positive values clamp the same way.
/// * start >= end → an empty blob.
fn n_slice(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "slice")?;
    let size = read_size_of(heap, o)? as f64;
    // End clamps independently; an end below start selects the empty
    // window (the File API never swaps the two).
    let start = clamp_slice_index(
        to_number(args.first().copied().unwrap_or(Value::Undefined))?,
        size,
    ) as f64;
    let end = match args.get(1).copied() {
        None | Some(Value::Undefined) => size,
        Some(v) => clamp_slice_index(to_number(v)?, size) as f64,
    };
    let ty = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => process_blob_type(&arg_to_string(heap, v)?),
        _ => String::new(),
    };
    let (ctx, handle) = blob_of(heap, o, "slice")?;
    let bytes = {
        // The File API's step 5: `relativeEnd < relativeStart` is an
        // EMPTY window — start/end do not swap (the doc header above
        // pins `start >= end` → empty). Clamped indices are already in
        // `[0, size]`, so a saturating subtraction is total.
        let lo = start as usize;
        let hi = end.max(lo as f64) as usize;
        host(ctx.0, |h| {
            h.blobs
                .get(&handle)
                .map(|b| b[lo.min(b.len())..hi.min(b.len())].to_vec())
        })?
        .ok_or_else(|| err_type("slice: receiver is a Blob from a torn-down context"))?
    };
    // A `slice` result is a new blob: it shares the constructor's caps
    // (the exact 257th construction throws) through `store_and_build`.
    // Its [[Prototype]]: `new.target.prototype` when present, else the
    // RECEIVER's own prototype — a plain method call has no
    // new.target, and without this fallback the slice result came back
    // prototype-less (size/type getters dead at the JS level).
    // Divergence: File API slice yields a plain Blob, so a subclass
    // instance's slice gets the subclass prototype here rather than
    // `Blob.prototype`; pinned by `slice_result_inherits_blob_proto`.
    let proto = match ctor_proto(heap) {
        Some(p) => Some(p),
        None => match heap.get(o).prototype {
            Value::Object(p) => Some(p),
            _ => None,
        },
    };
    store_and_build(heap, ctx, bytes, &ty, proto)
}

/// The WebIDL `long long` reading of one slice index plus the File
/// API's clamping. `NaN` → 0, truncation, negative-from-end, then
/// clamp into `[0, size]`.
fn clamp_slice_index(v: f64, size: f64) -> u32 {
    let raw = if v.is_nan() { 0.0 } else { v.trunc() };
    let rel = if raw < 0.0 {
        (size + raw).max(0.0)
    } else {
        raw
    };
    rel.clamp(0.0, size.max(0.0)) as u32
}

/// `Blob.prototype.arrayBuffer()` (File API §3.3.2, promise-shaped): a
/// thenable that settles with a fresh `ArrayBuffer` carrying the bytes
/// on the next event-loop turn. See the module docs' thenable
/// divergence for what does and does not work through the engine's
/// promise machinery.
fn n_array_buffer(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    schedule_read(heap, this, ReadKind::ArrayBuffer)
}

/// `Blob.prototype.text()` (File API §3.3.2): a thenable that settles
/// with the bytes decoded lossily as UTF-8.
fn n_text(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    schedule_read(heap, this, ReadKind::Text)
}

/// `Blob.prototype.stream()`: mint a `ReadableStream` whose chunks are
/// `Uint8Array` views over this blob's bytes, closing at EOF (see
/// `bindings_readablestream::stream_from_bytes`).
fn n_stream(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "stream")?;
    let (ctx, handle) = blob_of(heap, o, "stream")?;
    let bytes = host(ctx.0, |h| h.blobs.get(&handle).cloned())?.unwrap_or_default();
    crate::bindings_readablestream::stream_from_bytes(heap, ctx, &bytes)
}

/// Validate the receiver, mint a callback id, arm the delay-0 timer, and
/// build the thenable rooted in the holder (the idb
/// `schedule_error_request` shape; over-cap reads return never-settling
/// thenables instead of throwing, so page code always has a value).
fn schedule_read(heap: &mut Heap, this: Value, kind: ReadKind) -> Result<Value, NativeError> {
    let o = this_object(this, "")?;
    let (ctx, handle) = blob_of(heap, o, "read")?;
    let count = host(ctx.0, |h| h.pending.len()).unwrap_or(0);
    let over_cap = count >= MAX_PENDING_BLOB_READS;
    let (callback, armed) = {
        let mut armed = false;
        let callback = host(ctx.0, |h| {
            let id = h.next_callback();
            if !over_cap {
                let timer = h.event_loop.set_timeout(id, 0);
                h.pending.insert(
                    id,
                    PendingRead {
                        timer,
                        blob: handle,
                        kind,
                    },
                );
                armed = true;
            }
            id
        })?;
        (callback, armed)
    };
    let thenable = build_thenable(heap, ctx, callback, kind)?;
    if armed {
        let holder = holder_of(heap, ctx)?;
        let Value::Object(pending) = heap
            .get_property(holder, Wtf8::from_str(PENDING_KEY))
            .map(|p| p.value)
            .unwrap_or(Value::Null)
        else {
            return Err(err_type("Blob: context is gone"));
        };
        heap.dense_push(pending, thenable)
            .map_err(|_| NativeError::OutOfMemory)?;
    }
    Ok(thenable)
}

/// Build the read thenable: hidden ctx/callback/kind slots, the
/// registered-callback arrays, and the single `then` method.
fn build_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    callback: u32,
    kind: ReadKind,
) -> Result<Value, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_hidden(heap, obj, READ_CTX_KEY, Value::Int(ctx.0 as i32))?;
        // Callback ids at/above 0x8000_0000 exceed i32::MAX, so they
        // store as negative ints and every comparison rounds through
        // `as u32` (the id-space convention the idb/resize modules
        // document for their own ranges).
        def_hidden(heap, obj, READ_CB_KEY, Value::Int(callback as i32))?;
        def_hidden(heap, obj, READ_KIND_KEY, Value::Int(kind.tag()))?;
        let f = heap.new_dense_array()?;
        def_hidden(heap, obj, READ_F_KEY, Value::Object(f))?;
        let r = heap.new_dense_array()?;
        def_hidden(heap, obj, READ_R_KEY, Value::Object(r))?;
        def_native(heap, obj, "then", n_then)?;
        Ok(Value::Object(obj))
    })
}

/// The `then(onFulfilled, onRejected?)` of a read thenable: registers
/// the callbacks (each must be callable when present, like the engine's
/// own `n_then`), or invokes them immediately when the read already
/// settled. Returns the same thenable (the v1 `fetch`/`then`
/// semantics — no derived promise).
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
    // An already-settled read invokes immediately with the stored
    // outcome — exactly one branch, since a read settles once.
    if let Some(v) = heap.get_property(o, Wtf8::from_str(READ_VAL_KEY)) {
        invoke_listener(heap, o, on_f, v.value)?;
        return Ok(Value::Object(o));
    }
    if let Some(e) = heap.get_property(o, Wtf8::from_str(READ_ERR_KEY)) {
        invoke_listener(heap, o, on_r, e.value)?;
        return Ok(Value::Object(o));
    }
    // Pending: register for the fire.
    push_listener(heap, o, READ_F_KEY, on_f)?;
    push_listener(heap, o, READ_R_KEY, on_r)?;
    Ok(Value::Object(o))
}

/// Is `v` a callable value (native or bytecode function)?
fn is_callable_value(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// Append a callback to one of the thenable's registered arrays; an
/// `undefined`/missing argument is not registered (spec: absent
/// handlers are skipped, not stored).
fn push_listener(heap: &mut Heap, o: Gc<Object>, key: &str, cb: Value) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let arr = match heap.get_property(o, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Object(a) => a,
            _ => return Err(err_type("then: read state is missing")),
        },
        None => return Err(err_type("then: read state is missing")),
    };
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)
}

/// Invoke one callback with `arg` on the thenable as `this`, through
/// the context's invoker. Report-and-continue: a throwing callback must
/// not stop the others (the shared timer dispatch discipline); a
/// missing context simply drops the invoke.
fn invoke_listener(
    heap: &mut Heap,
    thenable: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let ctx = match heap.get_property(thenable, Wtf8::from_str(READ_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => id as u32,
            _ => return Err(err_type("then: read state is missing")),
        },
        None => return Err(err_type("then: read state is missing")),
    };
    let Ok(invoker) = host(ctx, |h| h.invoker.clone()) else {
        return Ok(());
    };
    let _ = invoker
        .borrow()
        .call(heap, cb, Value::Object(thenable), &[arg]);
    Ok(())
}

/// Snapshot one registered-callback array before any invocation, so
/// mid-dispatch registrations land on the settled thenable's immediate
/// path instead of this round.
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

/// Deliver a fired read: build the settled value, stamp the settled
/// slot, snapshot the registered callbacks, and invoke each through the
/// context's invoker (the idb `fire_error_event` shape). The thenable
/// leaves the holder before this runs, so page code's own reference is
/// the only root left.
fn deliver_read(heap: &mut Heap, ctx: ContextId, thenable: Gc<Object>, read: PendingRead) {
    // The bytes resolve from the host table. A missing entry (the blob
    // table was dropped between arming and firing — impossible while
    // the host owns the pending map, but fail soft anyway) reads as an
    // empty payload.
    let bytes = host(ctx.0, |h| h.blobs.get(&read.blob).cloned())
        .ok()
        .flatten()
        .unwrap_or_default();
    let settled: Result<Value, Value> = match read.kind {
        ReadKind::ArrayBuffer => build_array_buffer_value(heap, &bytes),
        ReadKind::Text => match heap.alloc_str(&String::from_utf8_lossy(&bytes)) {
            Ok(s) => Ok(Value::Str(s)),
            Err(_) => Err(Value::Undefined),
        },
    };
    let (slot, value) = match settled {
        Ok(v) => (READ_VAL_KEY, v),
        Err(e) => (READ_ERR_KEY, e),
    };
    if heap
        .define_property_str(thenable, slot, Property::data(value))
        .is_err()
    {
        return; // OOM: the read is dropped; page code sees no settle.
    }
    let callbacks = if matches!(slot, READ_VAL_KEY) {
        listener_snapshot(heap, thenable, READ_F_KEY)
    } else {
        listener_snapshot(heap, thenable, READ_R_KEY)
    };
    let Ok(invoker) = host(ctx.0, |h| h.invoker.clone()) else {
        return;
    };
    for cb in callbacks {
        // Report-and-continue: a throwing callback must not stop the
        // others (the timer dispatch discipline). The value variable is
        // reborrowed per invoke; `Value` is `Copy`.
        let _ = invoker
            .borrow()
            .call(heap, cb, Value::Object(thenable), &[value]);
    }
}

/// A fresh `ArrayBuffer` carrying `bytes`: the `alloc_buffer` shape from
/// `builtin_typedarray` (private there), so this module carries its own
/// twin — one fallible zeroed allocation plus one `memcpy`, proto-linked
/// to `%ArrayBuffer.prototype%` so `instanceof ArrayBuffer` holds on
/// realms where the intrinsics ran.
fn build_array_buffer_value(heap: &mut Heap, bytes: &[u8]) -> Result<Value, Value> {
    let mut build = || -> Result<Value, NativeError> {
        if bytes.len() > u32::MAX as usize {
            return Err(NativeError::RangeError(
                "ArrayBuffer length exceeds maximum".into(),
            ));
        }
        let mut store = Vec::new();
        store
            .try_reserve_exact(bytes.len())
            .map_err(|_| NativeError::OutOfMemory)?;
        store.resize(bytes.len(), 0);
        store.copy_from_slice(bytes);
        let mut obj = Object::new(ObjectKind::ArrayBuffer);
        obj.set_bytes(Some(store.into_boxed_slice()));
        let buf = heap.alloc_object(obj).map_err(NativeError::from)?;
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
        .map_err(NativeError::from)?;
        if let Some(p) = heap.arraybuffer_prototype {
            heap.set_prototype(buf, Value::Object(p));
        }
        Ok(Value::Object(buf))
    };
    build().map_err(|_| Value::Undefined)
}

// ---------------------------------------------------------------------------
// Shared store step
// ---------------------------------------------------------------------------

/// The constructor and `slice` share this: apply the caps, insert the
/// bytes into the context's table, and build the instance. The count
/// check runs before the insert (the exact 257th construction throws
/// before any state lands).
fn store_and_build(
    heap: &mut Heap,
    ctx: ContextId,
    bytes: Vec<u8>,
    ty: &str,
    proto: Option<Gc<Object>>,
) -> Result<Value, NativeError> {
    let count = host(ctx.0, |h| h.blobs.len())?;
    if count >= MAX_BLOBS_PER_CTX {
        return Err(err_type(format!(
            "Blob: this context exceeds {MAX_BLOBS_PER_CTX} live blobs"
        )));
    }
    let size = bytes.len();
    let handle = host(ctx.0, |h| {
        let handle = h.next_handle();
        h.total_bytes += size;
        h.blobs.insert(handle, bytes);
        handle
    })?;
    build_blob_instance(heap, ctx, handle, size, ty, proto)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{InvokeError, JsInvoker};
    use crate::event_loop::TaskRunner;

    /// Recording invoker: captures `(func, this, args)` for assertions.
    /// Bytecode callbacks (`function (v) {...}` from `vm.eval`) run for
    /// real in the VM-level tests via `ReentrantInvoker`-shaped
    /// dispatch; here the native-only drives use the recording shape.
    #[derive(Default)]
    struct FakeInvoker {
        calls: RefCell<Vec<(Value, Value, Vec<Value>)>>,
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

    /// Task runner handing blob tasks to [`try_run_blob_task`] (mirrors
    /// how `BindingRunner` chains the module dispatchers).
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            if !try_run_blob_task(self.heap, self.ctx, &task) {
                // Foreign id: drop (test fixture; the timers module is
                // not installed).
            }
        }
    }

    /// The bare-heap fixture: heap + global + a leaked invoker handle the
    /// natives can reach through the host's `Rc<RefCell<dyn JsInvoker>>`.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
        take_invoker: bool,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Keep the thread-local host table from leaking across
            // tests.
            remove_blob_context(self.ctx);
        }
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(1955);
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        install_blob(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
            take_invoker: false,
        }
    }

    /// The installed `Blob` constructor value.
    fn blob_ctor(fx: &mut Fx) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str("Blob"))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    /// The installed `Blob.prototype`.
    fn blob_proto(fx: &mut Fx) -> Gc<Object> {
        let ctor = match blob_ctor(fx) {
            Value::Object(o) => o,
            v => panic!("Blob ctor is not an object: {v:?}"),
        };
        match fx.heap.get_property(ctor, Wtf8::from_str("prototype")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("Blob.prototype is not an object: {v:?}"),
            },
            None => panic!("Blob.prototype missing"),
        }
    }

    /// Drive `new Blob(...)` through the constructor native with the
    /// `new.target` the engine would set, so `ctor_context` resolves.
    fn construct(fx: &mut Fx, args: &[Value]) -> Result<Value, NativeError> {
        let ctor = blob_ctor(fx);
        let prev = crate::vm::set_new_target(Some(ctor));
        let r = n_blob_ctor(&mut fx.heap, Value::Undefined, args);
        crate::vm::set_new_target(prev);
        r
    }

    /// Construct, panicking on failure.
    fn ok_construct(fx: &mut Fx, args: &[Value]) -> Value {
        construct(fx, args).unwrap_or_else(|e| panic!("new Blob failed: {e:?}"))
    }

    /// The JS-visible global handle for the VM-level tests.
    fn eval_setup() -> (crate::vm::Vm, ContextId) {
        let mut vm = crate::vm::Vm::new();
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object");
        };
        let ctx = ContextId(71);
        vm.heap_mut()
            .define_property_str(g, CTX_KEY, Property::data(Value::Int(ctx.0 as i32)))
            .unwrap();
        // The invoker production uses re-enters the VM; a no-op invoker
        // suffices because the VM tests assert the thenable contract,
        // not the callback payloads.
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = vm.event_loop().clone();
        install_blob(vm.heap_mut(), g, ctx, event_loop, invoker).expect("install");
        (vm, ctx)
    }

    /// Eval and stringify (the `eval_log` pattern). Every expression
    /// returns a string by construction — callers build the result with
    /// explicit `String(...)`/`===` checks inside the script, because the
    /// VM's bare `join()` renders `null`/`undefined` as the empty string
    /// and would erase exactly the distinction under test.
    fn log(vm: &mut crate::vm::Vm, src: &str) -> String {
        let v = vm.eval(src).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    fn str_of(v: Value) -> String {
        let Value::Str(s) = v else {
            panic!("expected a string, got {v:?}");
        };
        s.as_wtf8().to_string()
    }

    /// A `Uint8Array` view over fresh bytes (the crypto fixture's
    /// hand-built shape, no constructor intrinsics needed).
    fn typed_array(heap: &mut Heap, bytes: &[u8]) -> Value {
        let mut obj = Object::new(ObjectKind::ArrayBuffer);
        obj.set_bytes(Some(bytes.to_vec().into_boxed_slice()));
        let buf = heap.alloc_object(obj).unwrap();
        heap.define_property_str(
            buf,
            "byteLength",
            Property {
                value: Value::Int(bytes.len() as i32),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .unwrap();
        let view = heap
            .alloc_object(Object::new(ObjectKind::TypedArrayView {
                buffer: buf,
                byte_offset: 0,
                len_elems: bytes.len() as u32,
                etype: crate::value::TypedArrayKind::Uint8,
            }))
            .unwrap();
        Value::Object(view)
    }

    /// `blob.size` through the prototype getter.
    fn size_of(fx: &mut Fx, blob: Gc<Object>) -> f64 {
        let proto = blob_proto(fx);
        let accessor = fx
            .heap
            .get_accessor(proto, Wtf8::from_str("size"))
            .expect("size accessor");
        let Value::Object(get) = accessor.get else {
            panic!("size getter is not callable");
        };
        match object_kind(get) {
            ObjectKind::NativeFunction(n) => match n(&mut fx.heap, Value::Object(blob), &[]) {
                Ok(v) => match v {
                    Value::Int(i) => f64::from(i),
                    Value::Float(f) => f,
                    other => panic!("size returned {other:?}"),
                },
                Err(e) => panic!("size threw: {e:?}"),
            },
            k => panic!("size getter is not a native: {k:?}"),
        }
    }

    /// `blob.type` through the prototype getter.
    fn type_of(fx: &mut Fx, blob: Gc<Object>) -> String {
        let proto = blob_proto(fx);
        let accessor = fx
            .heap
            .get_accessor(proto, Wtf8::from_str("type"))
            .expect("type accessor");
        let Value::Object(get) = accessor.get else {
            panic!("type getter is not callable");
        };
        match object_kind(get) {
            ObjectKind::NativeFunction(n) => match n(&mut fx.heap, Value::Object(blob), &[]) {
                Ok(v) => str_of(v),
                Err(e) => panic!("type threw: {e:?}"),
            },
            k => panic!("type getter is not a native: {k:?}"),
        }
    }

    /// Drive a prototype method native off `Blob.prototype`.
    fn call_method(
        fx: &mut Fx,
        name: &str,
        this: Value,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let proto = blob_proto(fx);
        let f = match fx.heap.get_property(proto, Wtf8::from_str(name)) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("{name} is not a function: {v:?}"),
            },
            None => panic!("Blob.prototype.{name} missing"),
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, this, args),
            k => panic!("{name} is not a native: {k:?}"),
        }
    }

    /// Run the event loop until idle.
    fn drain(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn ctor_surface_name_length_and_to_string_tag() {
        let mut fx = setup();
        let ctor = blob_ctor(&mut fx);
        assert!(
            matches!(ctor, Value::Object(o) if matches!(object_kind(o), ObjectKind::NativeFunction(_))),
            "Blob is a native function"
        );
        // `name`/`length` from `new_native_constructor`.
        let Value::Object(c) = ctor else {
            unreachable!()
        };
        let name = fx
            .heap
            .get_property(c, Wtf8::from_str("name"))
            .unwrap()
            .value;
        assert_eq!(str_of(name), "Blob");
        let length = fx
            .heap
            .get_property(c, Wtf8::from_str("length"))
            .unwrap()
            .value;
        assert_eq!(length, Value::Int(2));
        // toStringTag on the prototype, under the real symbol key.
        let proto = blob_proto(&mut fx);
        let sym = fx.heap.well_known_symbol(WellKnown::ToStringTag).unwrap();
        let tag = fx
            .heap
            .get_property_key(proto, PropKey::Symbol(sym))
            .unwrap()
            .value;
        assert_eq!(str_of(tag), "Blob");
        // `constructor` links back.
        let ctor_link = fx
            .heap
            .get_property(proto, Wtf8::from_str("constructor"))
            .unwrap()
            .value;
        assert!(matches!(ctor_link, Value::Object(o) if o == c));
    }

    #[test]
    fn empty_blob_size_zero_type_empty() {
        let mut fx = setup();
        let b = ok_construct(&mut fx, &[]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o), 0.0);
        assert_eq!(type_of(&mut fx, o), "");
        // `new Blob(undefined)` is the same empty shape.
        let b2 = ok_construct(&mut fx, &[Value::Undefined]);
        let Value::Object(o2) = b2 else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o2), 0.0);
        // Hidden identity only: no enumerable own members.
        assert_eq!(array_len_of_props(&mut fx, o), 0);
    }

    /// Count enumerable own properties (the hidden slots are all
    /// non-enumerable, so a fresh Blob owns none visibly).
    fn array_len_of_props(fx: &mut Fx, o: Gc<Object>) -> usize {
        let mut n = 0;
        for p in &fx.heap.get(o).properties {
            if p.1.enumerable {
                n += 1;
            }
        }
        n
    }

    #[test]
    fn string_part_size_and_type_roundtrip() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("hello").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o), 5.0);
        assert_eq!(type_of(&mut fx, o), "");
        // Type processing: whitespace-stripped, lowercased.
        let s = fx.heap.alloc_str("ab").unwrap();
        let t = fx.heap.alloc_str("  Text/PLAIN  ").unwrap();
        let opts = plain_object(
            &mut fx.heap,
            &[("type", Value::Str(t)), ("endings", Value::Str(s))],
        );
        let b2 = ok_construct(&mut fx, &[Value::Str(s), Value::Object(opts)]);
        let Value::Object(o2) = b2 else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o2), 2.0);
        assert_eq!(type_of(&mut fx, o2), "text/plain");
    }

    /// `{k: v, ...}` helper over plain string keys.
    fn plain_object(heap: &mut Heap, entries: &[(&str, Value)]) -> Gc<Object> {
        let obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (k, v) in entries {
            heap.define_property_str(obj, k, Property::data(*v))
                .unwrap();
        }
        obj
    }

    #[test]
    fn mixed_parts_byte_layout() {
        let mut fx = setup();
        // "ab" + typed array [0x01, 0x02, 0x03] + nested blob("cd").
        let ab = fx.heap.alloc_str("ab").unwrap();
        let view = typed_array(&mut fx.heap, &[1, 2, 3]);
        let cd_s = fx.heap.alloc_str("cd").unwrap();
        let cd = ok_construct(&mut fx, &[Value::Str(cd_s)]);
        let arr = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(arr, Value::Str(ab)).unwrap();
        fx.heap.dense_push(arr, view).unwrap();
        fx.heap.dense_push(arr, cd).unwrap();
        let b = ok_construct(&mut fx, &[Value::Object(arr)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o), 7.0);
        // Byte layout via text().
        let then = call_method(&mut fx, "text", Value::Object(o), &[]).unwrap();
        let Value::Object(t) = then else {
            panic!("text thenable")
        };
        drain(&mut fx);
        let val = fx
            .heap
            .get_property(t, Wtf8::from_str(READ_VAL_KEY))
            .expect("read settled")
            .value;
        assert_eq!(str_of(val), "ab\x01\x02\x03cd");
    }

    #[test]
    fn nested_array_part_flattens_one_level() {
        let mut fx = setup();
        // ["ab", ["cd"]] — the inner array flattens one level (the
        // module brief's flattening rule: a part that is an array
        // contributes its elements, so [["cd"]] yields "cd" too).
        let inner = fx.heap.new_dense_array().unwrap();
        let inner_s = fx.heap.alloc_str("cd").unwrap();
        fx.heap.dense_push(inner, Value::Str(inner_s)).unwrap();
        let outer = fx.heap.new_dense_array().unwrap();
        let outer_s = fx.heap.alloc_str("ab").unwrap();
        fx.heap.dense_push(outer, Value::Str(outer_s)).unwrap();
        fx.heap.dense_push(outer, Value::Object(inner)).unwrap();
        let b = ok_construct(&mut fx, &[Value::Object(outer)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o), 4.0);
        // A one-element array of an array flattens too: [inner] is one
        // flatten (inner's "cd" lands in the payload), NOT a rejection
        // — the old expectation ("parts may nest arrays only one level"
        // firing for [[inner]]) misread the rule: `deeper` holds inner
        // at level 1, and level-2 entries are only level-2 when BOTH
        // nested under another array. The guard fires for
        // [[[inner]]]-shaped payloads, i.e. a two-level nested array
        // part, not for a one-element wrapper.
        let wrapper = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(wrapper, Value::Object(inner)).unwrap();
        let b2 = ok_construct(&mut fx, &[Value::Object(wrapper)]);
        let Value::Object(o2) = b2 else {
            panic!("not an object")
        };
        assert_eq!(size_of(&mut fx, o2), 2.0);
        // A genuinely doubly-nested payload (an array ELEMENT at the
        // flatten level) throws: parts = [[inner-array]] — the part is
        // an array whose element is again an array, i.e. two levels of
        // array under one part.
        let nested_inner = fx.heap.new_dense_array().unwrap();
        let dd = fx.heap.alloc_str("dd").unwrap();
        fx.heap.dense_push(nested_inner, Value::Str(dd)).unwrap();
        let deeper = fx.heap.new_dense_array().unwrap();
        fx.heap
            .dense_push(deeper, Value::Object(nested_inner))
            .unwrap();
        let two_levels = fx.heap.new_dense_array().unwrap();
        fx.heap
            .dense_push(two_levels, Value::Object(deeper))
            .unwrap();
        let err = construct(&mut fx, &[Value::Object(two_levels)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }
    #[test]
    fn invalid_parts_and_options_throw() {
        let mut fx = setup();
        // A number part inside a valid array throws (a bare number
        // top-level too: numbers are not iterable, so the WebIDL
        // sequence conversion fails).
        // A number part.
        let arr = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(arr, Value::Int(1)).unwrap();
        let err = construct(&mut fx, &[Value::Object(arr)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // A hole part.
        let holey = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(holey, Value::Undefined).unwrap();
        let err = construct(&mut fx, &[Value::Object(holey)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Non-object options.
        let s = fx.heap.alloc_str("x").unwrap();
        let err = construct(&mut fx, &[Value::Str(s), Value::Int(3)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
        // Called without new (no `new.target`).
        let err = n_blob_ctor(&mut fx.heap, Value::Undefined, &[Value::Str(s)]).unwrap_err();
        let msg = match err {
            NativeError::TypeError(m) => m,
            e => panic!("expected TypeError, got {e:?}"),
        };
        assert!(msg.contains("new"), "{msg}");
    }

    #[test]
    fn invalid_type_empties() {
        let mut fx = setup();
        // "text/pla\n" fails... no: \n is whitespace-stripped first. A
        // genuinely non-printable byte: a NUL inside the value.
        let bad = fx.heap.alloc_str("text/pla\u{0}in").unwrap();
        let opts = plain_object(&mut fx.heap, &[("type", Value::Str(bad))]);
        let s = fx.heap.alloc_str("x").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s), Value::Object(opts)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        assert_eq!(type_of(&mut fx, o), "");
        // A non-ASCII type empties too.
        let uni = fx.heap.alloc_str("text/pla\u{e9}in").unwrap();
        let opts = plain_object(&mut fx.heap, &[("type", Value::Str(uni))]);
        let x2 = fx.heap.alloc_str("x").unwrap();
        let b2 = ok_construct(&mut fx, &[Value::Str(x2), Value::Object(opts)]);
        let Value::Object(o2) = b2 else {
            panic!("not an object")
        };
        assert_eq!(type_of(&mut fx, o2), "");
    }

    #[test]
    fn slice_clamping() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("0123456789").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        // slice(2, 5) → "234"
        let sl = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Int(2), Value::Int(5)],
        )
        .unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(size_of(&mut fx, so), 3.0);
        // Negative start counts from the end: slice(-3) → "789".
        let sl = call_method(&mut fx, "slice", Value::Object(o), &[Value::Float(-3.0)]).unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(size_of(&mut fx, so), 3.0);
        // End beyond size clamps: slice(0, 100) → whole blob.
        let sl = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Int(0), Value::Int(100)],
        )
        .unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(size_of(&mut fx, so), 10.0);
        // NaN start → 0.
        let sl = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Float(f64::NAN)],
        )
        .unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(size_of(&mut fx, so), 10.0);
        // Empty result: slice(5, 2).
        let sl = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Int(5), Value::Int(2)],
        )
        .unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(size_of(&mut fx, so), 0.0);
        // contentType validated like the constructor's type.
        let t = fx.heap.alloc_str("Text/HTML").unwrap();
        let sl = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Int(0), Value::Int(1), Value::Str(t)],
        )
        .unwrap();
        let Value::Object(so) = sl else {
            panic!("slice result")
        };
        assert_eq!(type_of(&mut fx, so), "text/html");
        // A fresh slice to read bytes from ("234" = bytes 2..5).
        let Value::Object(so2) = call_method(
            &mut fx,
            "slice",
            Value::Object(o),
            &[Value::Int(2), Value::Int(5)],
        )
        .unwrap() else {
            panic!("slice result")
        };
        let then = call_method(&mut fx, "text", Value::Object(so2), &[]).unwrap();
        let Value::Object(t) = then else {
            panic!("thenable")
        };
        let cb = native_cb(&mut fx);
        let _ = call_then(&mut fx, t, cb);
        drain(&mut fx);
        let val = fx
            .heap
            .get_property(t, Wtf8::from_str(READ_VAL_KEY))
            .expect("read settled")
            .value;
        assert_eq!(str_of(val), "234");
    }

    #[test]
    fn array_buffer_resolves_with_correct_bytes() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("éok").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        let then = call_method(&mut fx, "arrayBuffer", Value::Object(o), &[]).unwrap();
        let Value::Object(t) = then else {
            panic!("thenable")
        };
        // The read has not settled synchronously.
        assert!(
            fx.heap
                .get_property(t, Wtf8::from_str(READ_VAL_KEY))
                .is_none(),
            "arrayBuffer must not settle synchronously"
        );
        // Register a callback after the call (the whole point of the
        // deferred delivery).
        let cb = native_cb(&mut fx);
        let _ = call_then(&mut fx, t, cb);
        drain(&mut fx);
        // The thenable left the holder.
        let holder = holder_of(&fx.heap, fx.ctx).unwrap();
        let pending = match fx
            .heap
            .get_property(holder, Wtf8::from_str(PENDING_KEY))
            .map(|p| p.value)
        {
            Some(Value::Object(a)) => a,
            _ => panic!("holder array missing"),
        };
        assert_eq!(fx.heap.dense_len(pending), 0, "fired read unroots");
        // The stored settlement is the ArrayBuffer value.
        let val = fx
            .heap
            .get_property(t, Wtf8::from_str(READ_VAL_KEY))
            .expect("read settled")
            .value;
        let Value::Object(buf) = val else {
            panic!("arrayBuffer settled non-object")
        };
        assert!(
            matches!(object_kind(buf), ObjectKind::ArrayBuffer),
            "settlement is an ArrayBuffer"
        );
        let bytes = fx.heap.object_bytes(buf).expect("bytes").to_vec();
        assert_eq!(bytes, b"\xC3\xA9ok".to_vec());
        // The registered callback was invoked with the buffer.
        let calls = fx.invoker.borrow().calls.borrow().clone();
        assert_eq!(calls.len(), 1, "one callback invoke");
        assert!(
            matches!(calls[0].2[0], Value::Object(x) if x == buf),
            "callback's argument is the buffer"
        );
        // A then registered AFTER the settle invokes immediately.
        let cb2 = native_cb(&mut fx);
        let _ = call_then(&mut fx, t, cb2);
        assert_eq!(fx.invoker.borrow().calls.borrow().len(), 2);
    }

    /// A native no-op callback value.
    fn native_cb(fx: &mut Fx) -> Value {
        Value::Object(
            fx.heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(noop_native)))
                .unwrap(),
        )
    }

    fn noop_native(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    /// Drive `then` on a thenable.
    fn call_then(fx: &mut Fx, t: Gc<Object>, cb: Value) -> Result<Value, NativeError> {
        let f = match fx.heap.get_property(t, Wtf8::from_str("then")) {
            Some(p) => match p.value {
                Value::Object(o) => o,
                v => panic!("then is not a function: {v:?}"),
            },
            None => panic!("then missing"),
        };
        match object_kind(f) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, Value::Object(t), &[cb]),
            k => panic!("then is not a native: {k:?}"),
        }
    }

    #[test]
    fn text_roundtrip_and_then_registration() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("h\u{e9}llo").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        let then = call_method(&mut fx, "text", Value::Object(o), &[]).unwrap();
        let Value::Object(t) = then else {
            panic!("thenable")
        };
        let cb = native_cb(&mut fx);
        let back = call_then(&mut fx, t, cb).unwrap();
        // v1 semantics: `then` returns the same thenable.
        assert!(matches!(back, Value::Object(x) if x == t));
        drain(&mut fx);
        let val = fx
            .heap
            .get_property(t, Wtf8::from_str(READ_VAL_KEY))
            .expect("read settled")
            .value;
        assert_eq!(str_of(val), "h\u{e9}llo");
    }

    #[test]
    fn blob_cap_257_throws() {
        let mut fx = setup();
        // Fill the table to one BELOW the cap so the final construct
        // below is the (MAX+1)-th live blob and hits the cap: the cap
        // rejects when `count >= MAX_BLOBS_PER_CTX` at the moment of the
        // construct, so the loop must leave one slot for it.
        for _ in 0..(MAX_BLOBS_PER_CTX - 1) {
            ok_construct(&mut fx, &[]);
        }
        // This is construction 256: the last slot.
        let full = ok_construct(&mut fx, &[]);
        let err = construct(&mut fx, &[]).unwrap_err();
        assert!(
            matches!(err, NativeError::TypeError(_)),
            "the 257th construction throws"
        );
        // `slice` results share the cap: the table is full, so this
        // slice cannot store either.
        let Value::Object(o) = full else {
            unreachable!()
        };
        let err = call_method(&mut fx, "slice", Value::Object(o), &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    #[test]
    fn remove_context_cancels_pending_reads() {
        let mut fx = setup();
        let s = fx.heap.alloc_str("abc").unwrap();
        let b = ok_construct(&mut fx, &[Value::Str(s)]);
        let Value::Object(o) = b else {
            panic!("not an object")
        };
        let _ = call_method(&mut fx, "text", Value::Object(o), &[]).unwrap();
        assert!(
            fx.event_loop.has_pending_work(),
            "the read arms a timer while pending"
        );
        remove_blob_context(fx.ctx);
        assert!(
            !fx.event_loop.has_pending_work(),
            "remove_blob_context cancels the pending timer"
        );
        // And it is safe to call twice.
        remove_blob_context(fx.ctx);
    }

    #[test]
    fn foreign_callback_ids_are_not_consumed() {
        let mut fx = setup();
        let task = Task::FireTimer {
            timer_id: 5,
            callback: 12345,
        };
        assert!(
            !try_run_blob_task(&mut fx.heap, fx.ctx, &task),
            "low callback ids belong to the timers module"
        );
        // A blob-base id with no pending entry is also foreign.
        let task = Task::FireTimer {
            timer_id: 6,
            callback: FIRST_BLOB_CALLBACK_ID,
        };
        assert!(!try_run_blob_task(&mut fx.heap, fx.ctx, &task));
    }

    #[test]
    fn stream_throws() {
        let mut fx = setup();
        let b = ok_construct(&mut fx, &[]);
        let err = call_method(&mut fx, "stream", b, &[]).unwrap_err();
        let msg = match err {
            NativeError::TypeError(m) => m,
            e => panic!("expected TypeError, got {e:?}"),
        };
        assert!(msg.contains("ReadableStream"), "{msg}");
    }

    #[test]
    fn getters_reject_non_blob_receivers() {
        let mut fx = setup();
        // Getters live on the prototype as accessors, so they are read
        // with `get_accessor` and invoked directly with foreign
        // receivers (`call_method` only sees data properties and would
        // report "missing").
        let proto = blob_proto(&mut fx);
        for name in ["size", "type"] {
            let accessor = fx
                .heap
                .get_accessor(proto, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("Blob.prototype.{name} accessor missing"));
            let Value::Object(get) = accessor.get else {
                panic!("{name} getter is not callable");
            };
            let ObjectKind::NativeFunction(n) = object_kind(get) else {
                panic!("{name} getter is not a native");
            };
            // undefined receiver fails the brand check.
            let err = n(&mut fx.heap, Value::Undefined, &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(_)),
                "{name}: undefined"
            );
            // So does a plain object.
            let fake = fx
                .heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .unwrap();
            let err = n(&mut fx.heap, Value::Object(fake), &[]).unwrap_err();
            assert!(
                matches!(err, NativeError::TypeError(_)),
                "{name}: plain object"
            );
        }
        // A method (data property) with a foreign receiver: a plain
        // object fails the brand check.
        let fake = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let err = call_method(&mut fx, "text", Value::Object(fake), &[]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)));
    }

    // -- VM-level surface --------------------------------------------------

    #[test]
    fn vm_surface_typeof_and_construct() {
        let (mut vm, ctx) = eval_setup();
        assert_eq!(log(&mut vm, "typeof Blob"), "function");
        assert_eq!(log(&mut vm, "Blob.name"), "Blob");
        // `Blob.length` is a number: stringify INSIDE the script (the
        // log() helper only accepts strings, and join() would also erase
        // empty-string members).
        assert_eq!(log(&mut vm, "String(Blob.length)"), "2");
        assert_eq!(
            log(
                &mut vm,
                "String(new Blob().size) + ',' + \
                 (new Blob().type === '' ? 'empty' : 'other')"
            ),
            "0,empty"
        );
        assert_eq!(
            log(
                &mut vm,
                "[new Blob(['abc'], {type: ' Text/Plain '}).size, \
                 new Blob(['abc'], {type: ' Text/Plain '}).type].join(',')"
            ),
            "3,text/plain"
        );
        // toStringTag surfaces through Object.prototype.toString.
        assert_eq!(
            log(&mut vm, "Object.prototype.toString.call(new Blob())"),
            "[object Blob]"
        );
        // instanceof + prototype chain (boolean stringified in-script).
        assert_eq!(log(&mut vm, "String(new Blob() instanceof Blob)"), "true");
        // Called as a function throws.
        assert_eq!(
            log(
                &mut vm,
                "function p() { try { Blob(); return 'no-throw'; } \
                 catch (e) { return e instanceof TypeError ? 'TypeError' : 'other'; } } p()"
            ),
            "TypeError"
        );
        // stream() throws with the documented message.
        assert_eq!(
            log(
                &mut vm,
                "function q() { try { new Blob(['x']).stream(); return 'no-throw'; } \
                 catch (e) { return /ReadableStream/.test(e.message) ? 'gap' : 'other'; } } q()"
            ),
            "gap"
        );
        remove_blob_context(ctx);
    }

    #[test]
    fn vm_slice_and_await_shape() {
        let (mut vm, ctx) = eval_setup();
        // slice through the real call path. Numbers are stringified
        // INSIDE the script (join() erases non-strings).
        assert_eq!(
            log(
                &mut vm,
                "var b = new Blob(['0123456789']); \
                 [b.slice(2, 5).size, b.slice(-3).size, b.slice(0, 100).size, \
                  b.slice(5, 2).size].map(String).join(',')"
            ),
            "3,3,10,0"
        );
        // The thenable contract at the JS level.
        assert_eq!(
            log(&mut vm, "typeof new Blob(['x']).text().then"),
            "function"
        );
        // `then` returns the same thenable (v1 semantics); boolean
        // stringified in-script.
        assert_eq!(
            log(
                &mut vm,
                "var p = new Blob(['x']).text(); String(p.then(function(){}) === p)"
            ),
            "true"
        );
        // A non-callable argument throws.
        assert_eq!(
            log(
                &mut vm,
                "function r() { try { new Blob(['x']).text().then(5); return 'no-throw'; } \
                 catch (e) { return e instanceof TypeError ? 'TypeError' : 'other'; } } r()"
            ),
            "TypeError"
        );
        remove_blob_context(ctx);
    }

    /// `slice()` is a plain method call — no `new.target` — so its
    /// result must fall back to the RECEIVER's [[Prototype]] instead of
    /// coming back prototype-less (which killed `size`/`type` at the JS
    /// level). Pins the `n_slice` proto fallback and its documented
    /// subclass divergence.
    #[test]
    fn slice_result_inherits_blob_proto() {
        let (mut vm, ctx) = eval_setup();
        // Ordinary call: result wires to Blob.prototype, so the
        // prototype-resident `size` getter works on the slice result.
        assert_eq!(
            log(
                &mut vm,
                "var b = new Blob(['0123456789']); \
                 var s = b.slice(2, 5); \
                 String(Object.getPrototypeOf(s) === Blob.prototype) + '|' + \
                 String(s.size) + '|' + \
                 String(typeof s.text)"
            ),
            "true|3|function"
        );
        // Subclass construction itself fails closed island-wide (the
        // subclass constructor lacks the baked realm id; the Event and
        // KeyboardEvent islands pin the same gap), so the fallback is
        // pinned through a receiver whose [[Prototype]] is an
        // INTERMEDIATE object that still chains to Blob.prototype:
        // `slice` chains from the RECEIVER (Chrome parity), not the
        // realm's canonical Blob.prototype.
        assert_eq!(
            log(
                &mut vm,
                "class MBlob extends Blob {}; \
                 var subErr = ''; \
                 try { new MBlob(['x']); } catch (e) { subErr = e instanceof TypeError ? 'TypeError' : 'other'; } \
                 var holder = Object.create(Blob.prototype); holder.mark = 1; \
                 var b2 = new Blob(['abcd']); \
                 Object.setPrototypeOf(b2, holder); \
                 var s2 = b2.slice(0, 2); \
                 subErr + '|' + String(Object.getPrototypeOf(s2).mark) + '|' + \
                 String(Object.getPrototypeOf(s2) === Blob.prototype) + '|' + \
                 String(s2.size)"
            ),
            "TypeError|1|false|2"
        );
        remove_blob_context(ctx);
    }
}
