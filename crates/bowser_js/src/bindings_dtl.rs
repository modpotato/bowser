//! `DataTransfer`, `DataTransferItemList`, and `DataTransferItem` — the
//! HTML drag-data-store data model (v1, data semantics only).
//!
//! The WPT drag-and-drop suite needs these three objects to exist with
//! correct store semantics before real drag events do: `setData` /
//! `getData` / `clearData` on the transfer, the live-mirroring item
//! list, and the string item views. No drag event dispatch and no
//! clipboard integration live here (later waves).
//!
//! # What is real
//!
//! * `DataTransfer` is installed on the global as a function with a
//!   `DataTransfer.prototype` carrying `Symbol.toStringTag`
//!   `"DataTransfer"` — but it is **not constructible**: per the HTML
//!   spec only the UA can create one (drag events mint them), and both
//!   `new DataTransfer()` and `DataTransfer()` throw `Illegal
//!   constructor`-shaped `TypeError`s. The same goes for
//!   `DataTransferItem` and `DataTransferItemList`, which need the
//!   function-shape + prototype so `instanceof` works for the values
//!   this module mints (the `Selection`-prototype idiom from
//!   `bindings_range`).
//! * [`new_data_transfer`] mints a real instance for the orchestrator's
//!   future drag-event wiring (and for these tests).
//! * `dropEffect` / `effectAllowed` get/set; `types` (fresh dense
//!   `Array`, insertion order of unique types); `files` (always an
//!   empty `Array` in v1); `items` (a live
//!   `DataTransferItemList`); `setData` / `getData` / `clearData`.
//! * The list mirrors the store live: `length` is an accessor reading
//!   the store at access time, `add` returns a `DataTransferItem`,
//!   `remove` / `clear` mutate the same store `getData` reads, and the
//!   list also exposes `items[i]` as enumerable data properties that
//!   this module resyncs on every mutation through the owning path.
//! * `DataTransferItem`: `kind`, `type`, `getAsString(cb)` (synchronous
//!   invocation), `getAsFile()` (`null` in v1).
//!
//! # Storage and GC
//!
//! The drag data store is plain data — a `Vec<(type, data)>` of strings
//! per transfer id — held in [`HOSTS`], a thread-local table keyed by
//! context id. **No `Gc` handle appears in a Rust-side table.** The JS
//! objects are thin wrappers whose identity lives in hidden
//! NUL-prefixed slots ([`DTL_CTX_KEY`], [`DTL_ID_KEY`], …) that this
//! module reads back at call time. The cached item list is rooted
//! through its `DataTransfer` instance ([`DTL_LIST_KEY`]), and the
//! interface prototypes through the global → constructor →
//! `.prototype` graph, so nothing the host table describes can
//! outlive what describes it.
//!
//! # Errors
//!
//! No DOMException engine exists yet, so DOM names ride in the message
//! of a plain `TypeError` — the house style used by the `Range` and
//! `MessageChannel` islands (`"InvalidStateError: …"`,
//! `"InvalidModificationError: …"`, `"IndexSizeError: …"`,
//! `"NotSupportedError: …"`).
//!
//! # Divergences (v1, each pinned by a test)
//!
//! * **Not constructible, both call shapes throw** — the spec leaves
//!   construction to the UA; Chrome throws on `new` too, and the plain
//!   call is pinned here so no test builds one by accident.
//! * **`effectAllowed` defaults to `"none"`** — the brief fixes this
//!   default where the HTML spec says `"uninitialized"` (only mode-less
//!   transfers exist here, so the distinction is inert).
//! * **`dropEffect`/`effectAllowed` setters accept any string** —
//!   Chrome throws for values outside the enumerated sets; accepting
//!   verbatim avoids pinning an invented validation list.
//! * **`items` is `[SameObject]` per transfer instance** — the spec is
//!   silent and Chrome mints a fresh list per access; caching one live
//!   list per instance lets indexed entries stay in sync through one
//!   object (`dt.items === dt.items` pins the cache).
//! * **`getAsString` invokes its callback synchronously** (`this =
//!   undefined`) — the spec defers to the event loop; the module is
//!   deliberately timer-free, so the queueing variant would need a
//!   callback-id base. Synchronous invocation is observable and
//!   pinned by an ordering test.
//! * **`getAsFile()` is always `null`, `add(File…)` throws a
//!   `NotSupportedError`-shaped `TypeError`** — file entries are out
//!   of scope for v1.
//! * **`files` is a fresh empty `Array`** — not a `FileList`; cloning
//!   files into the store is out of scope for v1.
//! * **`types` is a fresh dense `Array`, not a frozen one** — the
//!   engine's freeze support is a builtins-worker concern; the brief
//!   requires "frozen-in-spirit" (fresh, no aliasing of internals)
//!   only.
//! * **Empty format strings throw** (`setData`, `add`): the brief
//!   mandates it; older spec revisions ignored them silently.
//! * **256-entry cap** (`MAX_ENTRIES`) — Chrome has no cap; AGENTS.md
//!   forbids unbounded growth.
//! * **Dead item wrappers** (an entry removed after the item was
//!   obtained) keep their cached `kind`/`type`, `getAsString` does
//!   not invoke, and `getAsFile` stays `null` — the spec leaves
//!   removed entries undefined.
//! * **Stores live until `remove_dtl_context`** — no GC finalization
//!   hook is reachable from a bindings island (the range/blob host
//!   discipline; the context teardown drops everything).
//! * **`DataTransferItem`/`DataTransferItemList` globals are our
//!   invention** — the spec installs no constructors for them; the
//!   function+prototype globals exist so `instanceof` holds.
//!
//! # Wiring
//!
//! Installed on every page VM: `bindings.rs` calls `install_dtl` from
//! `install_web_apis_inner` and `remove_dtl_context` from `remove_context`.
//! Future drag-event wiring mints transfers with [`new_data_transfer`]
//! and flips the store to read-only with [`set_transfer_read_only`].
//! No timers, no invoker, no event-loop task: the whole surface is
//! synchronous.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, def_accessor, def_native, with_temp_root,
};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Hidden slot: the context id that minted the instance (module-local;
/// the engine-shared [`CTX_KEY`] is stamped alongside for `apis_rc`).
const DTL_CTX_KEY: &str = "\u{0}bowser:dtl-ctx";

/// Hidden slot: the host-table transfer id.
const DTL_ID_KEY: &str = "\u{0}bowser:dtl-id";

/// Hidden slot: the item's index into the transfer's entry list.
const DTL_IDX_KEY: &str = "\u{0}bowser:dtl-idx";

/// Hidden slot: cached item `kind` (`"string"` in v1).
const DTL_KIND_KEY: &str = "\u{0}bowser:dtl-kind";

/// Hidden slot: the item's (lowercased) type string.
const DTL_TYPE_KEY: &str = "\u{0}bowser:dtl-type";

/// Hidden slot: read-only mode flag (the spec's protected/read-only
/// drag data store modes; only `new_data_transfer` + the wiring set it).
const DTL_READONLY_KEY: &str = "\u{0}bowser:dtl-readonly";

/// Hidden slot: the cached `DataTransferItemList` ([SameObject]).
const DTL_LIST_KEY: &str = "\u{0}bowser:dtl-list";

/// Hidden slot: last-synced index count on a list object.
const DTL_SYNCLEN_KEY: &str = "\u{0}bowser:dtl-synclen";

/// Hidden slot: the transfer's stored `dropEffect` string.
const DTL_DROP_KEY: &str = "\u{0}bowser:dtl-drop";

/// Hidden slot: the transfer's stored `effectAllowed` string.
const DTL_ALLOW_KEY: &str = "\u{0}bowser:dtl-allow";

/// Maximum entries in one transfer's store; beyond this every mutator
/// throws (Chrome has no cap; AGENTS.md forbids unbounded growth).
const MAX_ENTRIES: usize = 256;

// ---------------------------------------------------------------------------
// Host state
// ---------------------------------------------------------------------------

/// One transfer's drag data store: `(type, data)` string pairs in the
/// order the unique types were first added (`setData` updates an
/// existing type in place, never reordering). `read_only` is the
/// spec's protected/read-only drag-data-store mode: the mutators
/// refuse, the readers still read.
struct TransferStore {
    entries: Vec<(String, String)>,
    read_only: bool,
}

/// Per-context store table and the installed interface prototypes.
struct DtlHost {
    next_transfer: u32,
    stores: HashMap<u32, TransferStore>,
    dtl_proto: Option<Gc<Object>>,
    item_proto: Option<Gc<Object>>,
    list_proto: Option<Gc<Object>>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, DtlHost>> = RefCell::new(HashMap::new());
}

fn host<R>(ctx: u32, f: impl FnOnce(&mut DtlHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|h| {
        h.borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| type_error("DataTransfer context is gone"))
    })
}

fn dtl_proto(ctx: u32) -> Option<Gc<Object>> {
    HOSTS.with(|h| h.borrow().get(&ctx)?.dtl_proto)
}

fn item_proto(ctx: u32) -> Option<Gc<Object>> {
    HOSTS.with(|h| h.borrow().get(&ctx)?.item_proto)
}

fn list_proto(ctx: u32) -> Option<Gc<Object>> {
    HOSTS.with(|h| h.borrow().get(&ctx)?.list_proto)
}

/// Mint a transfer id (never `0`; the wrappers treat `0` as unset).
fn next_transfer(ctx: u32) -> u32 {
    HOSTS.with(|h| {
        let mut hosts = h.borrow_mut();
        let entry = hosts.entry(ctx).or_insert_with(DtlHost::new);
        let id = entry.next_transfer;
        entry.next_transfer = id.wrapping_add(1).max(1);
        id
    })
}

impl DtlHost {
    fn new() -> Self {
        DtlHost {
            next_transfer: 1,
            stores: HashMap::new(),
            dtl_proto: None,
            item_proto: None,
            list_proto: None,
        }
    }
}

/// Drop a context's store table; call alongside
/// `bindings::remove_context`. Idempotent and safe for an unknown id.
pub fn remove_dtl_context(ctx: ContextId) {
    HOSTS.with(|h| {
        h.borrow_mut().remove(&ctx.0);
    });
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn type_error(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

/// An error carrying a DOM name in the message, the house style
/// (`"InvalidStateError: …"`).
fn dom_error(name: &str, msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(format!("{name}: {}", msg.into()))
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// A hidden (non-enumerable, non-configurable) data slot, writable by
/// the engine's own define path (the `bindings_blob` discipline).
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
    )?;
    Ok(())
}

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

fn arg(args: &[Value], i: usize) -> Value {
    args.get(i).copied().unwrap_or(Value::Undefined)
}

fn is_callable(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

fn js_string(heap: &mut Heap, s: &str) -> Result<Value, NativeError> {
    let st = heap.alloc_str(s).map_err(|_| oom())?;
    Ok(Value::Str(st))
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

/// The `(ctx, transfer id)` behind an instance's hidden slots. `what`
/// names the interface in the receiver error, the WebIDL shape.
fn resolve_transfer(heap: &Heap, this: Value, what: &str) -> Result<(u32, u32), NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!(
            "Illegal invocation: {what} called on incompatible receiver"
        )));
    };
    let ctx = match read_hidden_int(heap, obj, DTL_CTX_KEY) {
        Some(id) if id >= 0 => id as u32,
        _ => {
            return Err(type_error(format!(
                "Illegal invocation: {what} called on incompatible receiver"
            )));
        }
    };
    let id = match read_hidden_int(heap, obj, DTL_ID_KEY) {
        Some(i) if i > 0 => i as u32,
        _ => {
            return Err(type_error(format!(
                "Illegal invocation: {what} called on incompatible receiver"
            )));
        }
    };
    Ok((ctx, id))
}

// ---------------------------------------------------------------------------
// Store access (all under short HOSTS borrows)
// ---------------------------------------------------------------------------

/// The types of a transfer's entries, deduped, in insertion order
/// (`setData` of an existing type updates in place without reordering).
fn types_of(ctx: u32, id: u32) -> Vec<String> {
    HOSTS.with(|h| {
        let hosts = h.borrow();
        let Some(host) = hosts.get(&ctx) else {
            return Vec::new();
        };
        let Some(store) = host.stores.get(&id) else {
            return Vec::new();
        };
        let mut seen: Vec<&str> = Vec::new();
        for (t, _) in &store.entries {
            if !seen.contains(&t.as_str()) {
                seen.push(t);
            }
        }
        seen.into_iter().map(|s| s.to_string()).collect()
    })
}

fn len_of(ctx: u32, id: u32) -> usize {
    HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .and_then(|host| host.stores.get(&id))
            .map(|s| s.entries.len())
            .unwrap_or(0)
    })
}

/// A store snapshot of one entry, `None` when the store or index is
/// gone (a stale item wrapper fails closed through this).
fn entry_at(ctx: u32, id: u32, idx: usize) -> Option<(String, String)> {
    HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .and_then(|host| host.stores.get(&id))
            .and_then(|store| store.entries.get(idx).cloned())
    })
}

/// Mutate a store through a short borrow; a missing store or transfer
/// reports the gone-context error.
fn with_store_mut<R>(
    ctx: u32,
    id: u32,
    what: &str,
    f: impl FnOnce(&mut Vec<(String, String)>) -> R,
) -> Result<R, NativeError> {
    host(ctx, |h| h.stores.get_mut(&id).map(|s| f(&mut s.entries)))?
        .ok_or_else(|| type_error(format!("{what}: DataTransfer is gone")))
}

/// Flip a transfer's read-only flag, for the orchestrator's future
/// drag-event wiring. Both the host store (authoritative for mutators)
/// and the mirrored hidden slot are updated atomically.
#[allow(dead_code)] // future drag-event wiring; no script setter today
pub fn set_transfer_read_only(
    heap: &mut Heap,
    instance: Gc<Object>,
    read_only: bool,
) -> Result<(), NativeError> {
    let ctx = read_hidden_int(heap, instance, DTL_CTX_KEY).filter(|i| *i >= 0);
    let id = read_hidden_int(heap, instance, DTL_ID_KEY).filter(|i| *i > 0);
    let (Some(ctx), Some(id)) = (ctx, id) else {
        return Err(type_error("set_transfer_read_only: not a DataTransfer"));
    };
    HOSTS.with(|h| {
        if let Some(store) = h
            .borrow_mut()
            .get_mut(&(ctx as u32))
            .and_then(|host| host.stores.get_mut(&(id as u32)))
        {
            store.read_only = read_only;
        }
    });
    def_hidden(heap, instance, DTL_READONLY_KEY, Value::Bool(read_only))?;
    Ok(())
}

/// Are new entries allowed? Read-only stores refuse every mutator.
fn ensure_writable(ctx: u32, id: u32, what: &str) -> Result<(), NativeError> {
    let ro = HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .and_then(|host| host.stores.get(&id))
            .is_some_and(|s| s.read_only)
    });
    if ro {
        return Err(dom_error(
            "InvalidStateError",
            format!("{what}: the drag data store is read-only"),
        ));
    }
    Ok(())
}

/// The lowercase type argument at position `ix` of `setData` /
/// `getData` / `add`: a missing argument is a TypeError (WebIDL
/// required `DOMString`), an empty string is a TypeError (the brief
/// mandates rejecting it).
fn type_arg_at(
    heap: &mut Heap,
    args: &[Value],
    ix: usize,
    what: &str,
) -> Result<String, NativeError> {
    if args.len() <= ix {
        return Err(type_error(format!(
            "{what}: {} argument{} required, but only {} present",
            ix + 1,
            if ix > 0 { "s" } else { "" },
            args.len()
        )));
    }
    let s = arg_to_string(heap, arg(args, ix))?;
    if s.is_empty() {
        return Err(type_error(format!("{what}: type must not be empty")));
    }
    Ok(s.to_lowercase())
}

/// `setData(type, data)`: update an existing entry in place (order
/// preserved) or append a new one, refusing beyond [`MAX_ENTRIES`].
fn set_entry(ctx: u32, id: u32, tipe: String, data: String, what: &str) -> Result<(), NativeError> {
    ensure_writable(ctx, id, what)?;
    with_store_mut(ctx, id, what, |entries| {
        if let Some((_, d)) = entries.iter_mut().find(|(t, _)| *t == tipe) {
            *d = data;
            return Ok(());
        }
        if entries.len() >= MAX_ENTRIES {
            return Err(dom_error(
                "InvalidModificationError",
                format!("{what}: drag data store is full ({MAX_ENTRIES} entries)"),
            ));
        }
        entries.push((tipe, data));
        Ok(())
    })?
}

/// `clearData(type?)`: no argument clears everything; a present type
/// removes its entry if any (unknown types are a no-op, spec §7.5).
fn clear_entries(ctx: u32, id: u32, tipe: Option<String>, what: &str) -> Result<(), NativeError> {
    ensure_writable(ctx, id, what)?;
    with_store_mut(ctx, id, what, |entries| {
        match tipe {
            None => entries.clear(),
            Some(t) => {
                if let Some(pos) = entries.iter().position(|(ty, _)| *ty == t) {
                    entries.remove(pos);
                }
            }
        }
        Ok(())
    })?
}

// ---------------------------------------------------------------------------
// List resync
// ---------------------------------------------------------------------------

/// Rebuild a list object's indexed data members to mirror the store:
/// stale indexes are deleted (configurable own properties), fresh
/// ones defined as **enumerable** data props so the list responds to
/// `Object.keys` / `for-in` the way a host object list does, and
/// timestamping a plain int in [`DTL_SYNCLEN_KEY`] so a later owner
/// resync knows exactly which slots exist.
fn resync_list(heap: &mut Heap, heap_list: Gc<Object>, list: &ListRef) -> Result<(), NativeError> {
    let len = len_of(list.ctx, list.id);
    let mut wrote: Vec<usize> = Vec::new();
    for idx in 0..len {
        let Some((tipe, _)) = entry_at(list.ctx, list.id, idx) else {
            continue;
        };
        let item = mint_item(heap, list.ctx, list.id, idx, &tipe)?;
        def_data_prop(heap, heap_list, &idx.to_string(), item)?;
        wrote.push(idx);
    }
    wipe_stale_indexes(heap, heap_list, len, &wrote)?;
    def_hidden(heap, heap_list, DTL_SYNCLEN_KEY, Value::Int(len as i32))?;
    Ok(())
}

/// Delete every own index property at or beyond the new length that a
/// resync pass failed to define (removals leave holes a forged host
/// object could otherwise exploit).
fn wipe_stale_indexes(
    heap: &mut Heap,
    heap_list: Gc<Object>,
    new_len: usize,
    wrote: &[usize],
) -> Result<(), NativeError> {
    let prev = match read_hidden_int(heap, heap_list, DTL_SYNCLEN_KEY) {
        Some(i) if i >= 0 => i as usize,
        _ => 0,
    };
    let low = new_len.min(prev);
    for idx in low..prev {
        if !wrote.contains(&idx) {
            heap.delete_property(heap_list, Wtf8::from_str(&idx.to_string()));
        }
    }
    Ok(())
}

fn def_data_prop(
    heap: &mut Heap,
    obj: Gc<Object>,
    key: &str,
    val: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(obj, key, Property::data(val))?;
    Ok(())
}

/// The `(ctx, transfer-id)` identity of the store a list object
/// mirrors: the list is stamped at mint time with the *transfer's*
/// own ctx + id pair (its [`DTL_ID_KEY`] slot names the owner
/// transfer, not a separate list id).
fn resolve_list(heap: &Heap, this: Value, what: &str) -> Result<ListRef, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error(format!(
            "Illegal invocation: {what} called on incompatible receiver"
        )));
    };
    let ctx = read_hidden_int(heap, obj, DTL_CTX_KEY)
        .filter(|i| *i >= 0)
        .map(|i| i as u32)
        .ok_or_else(|| {
            type_error(format!(
                "Illegal invocation: {what} called on incompatible receiver"
            ))
        })?;
    let id = read_hidden_int(heap, obj, DTL_ID_KEY)
        .filter(|i| *i > 0)
        .map(|i| i as u32)
        .ok_or_else(|| {
            type_error(format!(
                "Illegal invocation: {what} called on incompatible receiver"
            ))
        })?;
    Ok(ListRef { ctx, id })
}

/// A list wrapper's owner identity (plain data; lives only on the stack
/// inside one native call). The list object itself stores ctx+id.
#[derive(Clone, Copy)]
struct ListRef {
    ctx: u32,
    id: u32,
}

// ---------------------------------------------------------------------------
// Minting
// ---------------------------------------------------------------------------

/// Mint a `DataTransferItem` wrapper for entry `idx`. The wrapper caches
/// `kind`/`type` in hidden slots so a removed entry still reads its
/// captured snapshot (the spec leaves removed entries undefined; v1
/// keeps the captured values, `getAsString` refuses to invoke).
fn mint_item(
    heap: &mut Heap,
    ctx: u32,
    id: u32,
    idx: usize,
    tipe: &str,
) -> Result<Value, NativeError> {
    let proto = item_proto(ctx).map(Value::Object).unwrap_or(Value::Null);
    let instance = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(instance), |heap| {
        heap.set_prototype(instance, proto);
        def_hidden(heap, instance, DTL_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, instance, DTL_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, instance, DTL_IDX_KEY, Value::Int(idx as i32))?;
        let kind = js_string(heap, "string")?;
        def_hidden(heap, instance, DTL_KIND_KEY, kind)?;
        let tipe_str = js_string(heap, tipe)?;
        def_hidden(heap, instance, DTL_TYPE_KEY, tipe_str)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(instance))
}

/// The `(ctx, transfer, index)` identity of an item, or `None` when the
/// receiver is not one of ours (the brand check every item native
/// performs).
fn resolve_item(heap: &Heap, this: Value) -> Option<(u32, u32, usize)> {
    let Value::Object(obj) = this else {
        return None;
    };
    let ctx = read_hidden_int(heap, obj, DTL_CTX_KEY).filter(|i| *i >= 0)? as u32;
    let id = read_hidden_int(heap, obj, DTL_ID_KEY).filter(|i| *i > 0)? as u32;
    let idx = read_hidden_int(heap, obj, DTL_IDX_KEY).filter(|i| *i >= 0)? as usize;
    Some((ctx, id, idx))
}

/// Mint the [SameObject] `DataTransferItemList` for a transfer: an
/// ordinary object on the list prototype whose indexed members mirror
/// the store, resynced through [`resync_list`] at the owning end of
/// every mutation.
fn mint_list(heap: &mut Heap, ctx: u32, id: u32) -> Result<Value, NativeError> {
    let proto = list_proto(ctx).map(Value::Object).unwrap_or(Value::Null);
    let instance = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(instance), |heap| {
        heap.set_prototype(instance, proto);
        def_hidden(heap, instance, DTL_CTX_KEY, Value::Int(ctx as i32))?;
        def_hidden(heap, instance, DTL_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, instance, DTL_SYNCLEN_KEY, Value::Int(0))?;
        let list = ListRef { ctx, id };
        resync_list(heap, instance, &list)?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(instance))
}

/// Mint a `DataTransfer` instance bound to a fresh store. The public
/// seam for the orchestrator's future drag-event wiring (and these
/// tests): no script-visible constructor exists.
#[allow(dead_code)] // future drag-event wiring; no script ctor today
pub fn new_data_transfer(heap: &mut Heap, ctx: ContextId) -> Result<Gc<Object>, ApiError> {
    let id = next_transfer(ctx.0);
    HOSTS.with(|h| {
        h.borrow_mut()
            .entry(ctx.0)
            .or_insert_with(DtlHost::new)
            .stores
            .insert(
                id,
                TransferStore {
                    entries: Vec::new(),
                    read_only: false,
                },
            );
    });
    let instance = match heap.alloc_object(Object::new(ObjectKind::Ordinary)) {
        Ok(o) => o,
        Err(_) => return Err(ApiError::OutOfMemory),
    };
    let stamp = with_temp_root(heap, Value::Object(instance), |heap| {
        let proto = dtl_proto(ctx.0).map(Value::Object).unwrap_or(Value::Null);
        heap.set_prototype(instance, proto);
        def_hidden(heap, instance, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, instance, DTL_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, instance, DTL_ID_KEY, Value::Int(id as i32))?;
        def_hidden(heap, instance, DTL_READONLY_KEY, Value::Bool(false))?;
        let drop = js_string(heap, "none")?;
        def_hidden(heap, instance, DTL_DROP_KEY, drop)?;
        let allow = js_string(heap, "none")?;
        def_hidden(heap, instance, DTL_ALLOW_KEY, allow)?;
        Ok::<(), NativeError>(())
    });
    stamp.map_err(|_| ApiError::OutOfMemory)?;
    Ok(instance)
}

// ---------------------------------------------------------------------------
// DataTransfer natives
// ---------------------------------------------------------------------------

fn n_dt_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    // The spec leaves construction to the UA; both call shapes throw the
    // same "Illegal constructor" TypeError (the `NodeList` house style).
    Err(NativeError::TypeError(
        "Illegal constructor: DataTransfer is minted by drag events".into(),
    ))
}

fn n_item_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(NativeError::TypeError(
        "Illegal constructor: DataTransferItem is minted by DataTransfer".into(),
    ))
}

fn n_list_ctor(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Err(NativeError::TypeError(
        "Illegal constructor: DataTransferItemList is minted by DataTransfer".into(),
    ))
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    // Silent no-op in sloppy mode, TypeError in strict — the engine's own
    // readonly-set convention (a plain `Ok` lets sloppy writes no-op).
    Ok(Value::Undefined)
}

/// The stored string under a transfer's hidden slot, falling back to
/// its type (every transfer carries "none"/"none" from the mint).
fn stored_str(heap: &mut Heap, this: Value, key: &str) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(type_error("DataTransfer getter: not an object receiver"));
    };
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Str(s) => Ok(Value::Str(s)),
            _ => js_string(heap, "none"),
        },
        None => js_string(heap, "none"),
    }
}

/// `dropEffect` / `effectAllowed` setter: coerce to string, store
/// verbatim under the hidden slot (v1 accepts any string; the
/// divergence is documented in the module docs).
fn set_stored_str(heap: &mut Heap, this: Value, key: &str, v: Value) -> Result<Value, NativeError> {
    let Value::Object(_) = this else {
        return Err(type_error("DataTransfer setter: not an object receiver"));
    };
    let s = arg_to_string(heap, v)?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    let st = heap.alloc_str(&s).map_err(|_| oom())?;
    heap.define_property_str(
        obj,
        key,
        Property {
            value: Value::Str(st),
            writable: true,
            enumerable: false,
            configurable: false,
        },
    )?;
    Ok(Value::Undefined)
}

fn n_drop_get(_heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    stored_str(_heap, this, DTL_DROP_KEY)
}

fn n_drop_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    set_stored_str(heap, this, DTL_DROP_KEY, arg(args, 0))
}

fn n_allow_get(_heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    stored_str(_heap, this, DTL_ALLOW_KEY)
}

fn n_allow_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    set_stored_str(heap, this, DTL_ALLOW_KEY, arg(args, 0))
}

/// `types`: a fresh dense Array of the unique type strings, in
/// insertion order (a *new* array each read; nothing aliases the
/// store).
fn n_types_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = resolve_transfer(heap, this, "types")?;
    let types = types_of(ctx, id);
    // Use the engine's dense-array constructor so the result inherits
    // `Array.prototype` (page code calls `dt.types.join(...)`).
    let arr = heap.new_dense_array().map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for t in types {
            let st = heap.alloc_str(&t).map_err(|_| oom())?;
            heap.dense_push(arr, Value::Str(st))?;
        }
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(arr))
}

/// `files`: always a fresh empty Array in v1 (cloning File objects
/// into the store is out of scope; the pin asserts emptiness, not a
/// `FileList`).
fn n_files_get(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    // A fresh Array with `Array.prototype` (v1: no File entries).
    let arr = heap.new_dense_array().map_err(|_| oom())?;
    Ok(Value::Object(arr))
}

/// `items`: the [SameObject] list. First read mints and caches it
/// under the instance's [`DTL_LIST_KEY`] slot; later reads return the
/// cached object. The cache slot roots the list through the owning
/// `DataTransfer` object.
fn n_items_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = resolve_transfer(heap, this, "items")?;
    let Value::Object(obj) = this else {
        unreachable!()
    };
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(DTL_LIST_KEY))
        && matches!(p.value, Value::Object(_))
    {
        return Ok(p.value);
    }
    let list = mint_list(heap, ctx, id)?;
    def_hidden(heap, obj, DTL_LIST_KEY, list)?;
    Ok(list)
}

fn n_set_data(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = resolve_transfer(heap, this, "setData")?;
    let tipe = type_arg_at(heap, args, 0, "setData")?;
    if args.len() <= 1 {
        return Err(type_error(
            "setData: 2 arguments required, but only 1 present",
        ));
    }
    let data = arg_to_string(heap, arg(args, 1))?;
    set_entry(ctx, id, tipe, data, "setData")?;
    sync_list_of_transfer(heap, this)?;
    Ok(Value::Undefined)
}

fn n_get_data(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = resolve_transfer(heap, this, "getData")?;
    let tipe = type_arg_at(heap, args, 0, "getData")?;
    let found = HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .and_then(|host| host.stores.get(&id))
            .and_then(|store| {
                store
                    .entries
                    .iter()
                    .find(|(t, _)| *t == tipe)
                    .map(|(_, d)| d.clone())
            })
    });
    match found {
        Some(d) => js_string(heap, &d),
        None => js_string(heap, ""),
    }
}

fn n_clear_data(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, id) = resolve_transfer(heap, this, "clearData")?;
    // Only a MISSING argument means "clear everything". An explicit
    // empty string is a type name that matches no entry, i.e. a no-op
    // (spec §7.5); conflating the two would silently wipe the store.
    let tipe = if args.is_empty() {
        None
    } else {
        Some(arg_to_string(heap, arg(args, 0))?.to_lowercase())
    };
    clear_entries(ctx, id, tipe, "clearData")?;
    sync_list_of_transfer(heap, this)?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// List mirrors after any mutation
// ---------------------------------------------------------------------------

/// Resync the cached list of a `DataTransfer` receiver after a
/// mutation that went through the transfer (`setData`/`clearData`).
/// The list object is rooted under the instance's [`DTL_LIST_KEY`]
/// slot; a transfer whose list was never read has nothing to resync.
fn sync_list_of_transfer(heap: &mut Heap, this: Value) -> Result<(), NativeError> {
    let Value::Object(obj) = this else {
        return Ok(());
    };
    if let Some(p) = heap.get_property(obj, Wtf8::from_str(DTL_LIST_KEY))
        && let Value::Object(list_obj) = p.value
        && let Ok(list) = resolve_list(heap, Value::Object(list_obj), "items")
    {
        resync_list(heap, list_obj, &list)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Item natives
// ---------------------------------------------------------------------------

fn item_not_ours(what: &str) -> NativeError {
    type_error(format!(
        "Illegal invocation: {what} called on incompatible receiver"
    ))
}

fn n_item_kind_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(item_not_ours("kind"));
    };
    match heap.get_property(obj, Wtf8::from_str(DTL_KIND_KEY)) {
        Some(p) => Ok(p.value),
        None => Err(item_not_ours("kind")),
    }
}

fn n_item_type_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(item_not_ours("type"));
    };
    match heap.get_property(obj, Wtf8::from_str(DTL_TYPE_KEY)) {
        Some(p) => Ok(p.value),
        None => Err(item_not_ours("type")),
    }
}

/// `getAsString(callback)`: invoke `callback` with the entry's data
/// when the item's entry is still live and readable; otherwise do not
/// invoke. Synchronous (v1; documented divergence), `this` =
/// `undefined` inside the callback.
fn n_item_get_as_string(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Some((ctx, id, idx)) = resolve_item(heap, this) else {
        return Err(item_not_ours("getAsString"));
    };
    if args.is_empty() {
        return Err(type_error(
            "getAsString: 1 argument required, but only 0 present",
        ));
    }
    let cb = arg(args, 0);
    if !is_callable(cb) {
        return Err(type_error("getAsString: argument 1 is not callable"));
    }
    let Some((_, data)) = entry_at(ctx, id, idx) else {
        // Removed entry: do not invoke (the captured-kind divergence).
        return Ok(Value::Undefined);
    };
    let s = js_string(heap, &data)?;
    crate::builtin_object_array::call_function(heap, cb, Value::Undefined, &[s])?;
    Ok(Value::Undefined)
}

/// `getAsFile()`: `null` in v1 (no file-drag surface yet).
fn n_item_get_as_file(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    if resolve_item(heap, this).is_none() {
        return Err(item_not_ours("getAsFile"));
    }
    Ok(Value::Null)
}

// ---------------------------------------------------------------------------
// List natives
// ---------------------------------------------------------------------------

fn n_list_length_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let list = resolve_list(heap, this, "length")?;
    Ok(Value::Int(
        i32::try_from(len_of(list.ctx, list.id)).unwrap_or(i32::MAX),
    ))
}

/// `add(data, type)`: the string variant only. `add(file)` (a Blob
/// value) reports the documented `NotSupportedError`; other first
/// arguments coerce to string per WebIDL.
fn n_list_add(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let list = resolve_list(heap, this, "add")?;
    let Value::Object(list_obj) = this else {
        return Err(item_not_ours("add"));
    };
    if args.is_empty() {
        return Err(type_error("add: 1 argument required, but only 0 present"));
    }
    if crate::bindings_blob::is_blob_value(heap, arg(args, 0)) {
        return Err(dom_error(
            "NotSupportedError",
            "add: adding File entries is not supported in this build",
        ));
    }
    if args.len() < 2 {
        return Err(type_error("add: 2 arguments required, but only 1 present"));
    }
    let data = arg_to_string(heap, arg(args, 0))?;
    let tipe = type_arg_at(heap, args, 1, "add")?;
    set_entry(list.ctx, list.id, tipe.clone(), data, "add")?;
    resync_list(heap, list_obj, &list)?;
    let idx = len_of(list.ctx, list.id) - 1;
    mint_item(heap, list.ctx, list.id, idx, &tipe)
}

/// `remove(index)`: remove the entry at `index`, or an
/// `IndexSizeError`-shaped TypeError when out of range.
fn n_list_remove(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let list = resolve_list(heap, this, "remove")?;
    let Value::Object(list_obj) = this else {
        return Err(item_not_ours("remove"));
    };
    if args.is_empty() {
        return Err(type_error(
            "remove: 1 argument required, but only 0 present",
        ));
    }
    let len = len_of(list.ctx, list.id);
    let idx_f = crate::builtin_object_array::to_number(arg(args, 0))
        .map_err(|_| type_error("remove: argument 1 is not a number"))?;
    if !idx_f.is_finite() || idx_f < 0.0 || idx_f.fract() != 0.0 || idx_f >= len as f64 {
        return Err(dom_error(
            "IndexSizeError",
            format!("remove: index is out of range for a list of length {len}"),
        ));
    }
    let idx = idx_f as usize;
    with_store_mut(list.ctx, list.id, "remove", |entries| {
        if idx < entries.len() {
            entries.remove(idx);
        }
    })?;
    resync_list(heap, list_obj, &list)?;
    Ok(Value::Undefined)
}

/// `clear()`: drop every entry.
fn n_list_clear(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let list = resolve_list(heap, this, "clear")?;
    let Value::Object(list_obj) = this else {
        return Err(item_not_ours("clear"));
    };
    clear_entries(list.ctx, list.id, None, "clear")?;
    resync_list(heap, list_obj, &list)?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// `proto[Symbol.toStringTag] = tag`: non-writable, non-enumerable,
/// configurable, under the real well-known symbol key (the
/// `bindings_blob` twin — the `builtin_collections` helper is private).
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

/// Build one interface pair: a native function object registered as a
/// constructor whose body throws the spec-shaped `Illegal constructor`
/// (the `NodeList` house style — registered so the VM's `new` gate
/// lets the call *reach* our throw instead of the engine's own
/// wording), plus a prototype on `Object.prototype` carrying `methods`
/// and `accessors`, linking back via `constructor`.
///
/// Returns `(ctor, proto)`. Neither is rooted on return: the caller
/// holds the ctor in a temp root until its `def(global, …)` lands
/// (which roots the pair through ctor.prototype / proto.constructor).
fn install_interface(
    heap: &mut Heap,
    name: &str,
    ctor_body: NativeFn,
    methods: &[(&str, NativeFn)],
    accessors: &[(&str, NativeFn, NativeFn)],
) -> Result<(Gc<Object>, Gc<Object>), ApiError> {
    let ctor = heap
        .alloc_object(Object::new(ObjectKind::NativeFunction(ctor_body)))
        .map_err(ApiError::from)?;
    heap.mark_native_constructor(ctor_body);
    // Hold the ctor across the proto build and the ctor's own
    // property definitions below (each can allocate).
    let (proto,) = with_temp_root(
        heap,
        Value::Object(ctor),
        |heap| -> Result<(Gc<Object>,), ApiError> {
            let proto = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .map_err(ApiError::from)?;
            with_temp_root(
                heap,
                Value::Object(proto),
                |heap| -> Result<(), AllocError> {
                    if let Some(op) = heap.object_prototype {
                        heap.set_prototype(proto, Value::Object(op));
                    }
                    def(heap, proto, "constructor", Value::Object(ctor))?;
                    for (name, f) in methods {
                        def_native(heap, proto, name, *f)?;
                    }
                    for (name, get, set) in accessors {
                        def_accessor(heap, proto, name, *get, *set)?;
                    }
                    // `name`/`length` on the ctor so it reads like a spec
                    // interface object (Configurable, per WebIDL).
                    let name_str = heap.alloc_str(name)?;
                    heap.define_property_str(
                        ctor,
                        "name",
                        Property {
                            value: Value::Str(name_str),
                            writable: false,
                            enumerable: false,
                            configurable: true,
                        },
                    )?;
                    heap.define_property_str(
                        ctor,
                        "length",
                        Property {
                            value: Value::Int(0),
                            writable: false,
                            enumerable: false,
                            configurable: true,
                        },
                    )?;
                    Ok(())
                },
            )?;
            heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
            Ok((proto,))
        },
    )?;
    Ok((ctor, proto))
}

/// Install `DataTransfer`, `DataTransferItem`, and
/// `DataTransferItemList` on `global`, each as a non-constructible
/// function object with its prototype (an own `Symbol.toStringTag` per
/// interface), and stash the prototypes in the host table for
/// [`new_data_transfer`] and the wrapper mint paths.
pub fn install_dtl(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    HOSTS.with(|h| {
        h.borrow_mut().insert(ctx.0, DtlHost::new());
    });

    // Every ctor/proto pair is unrooted until its global definition
    // lands, so hold each ctor across the later builds and the final
    // `def(global, …)` batch (the `install_range` nesting discipline).
    let (dtl_ctor, dtl_proto) = install_interface(
        heap,
        "DataTransfer",
        n_dt_ctor,
        &[
            ("setData", n_set_data),
            ("getData", n_get_data),
            ("clearData", n_clear_data),
        ],
        &[
            ("dropEffect", n_drop_get, n_drop_set),
            ("effectAllowed", n_allow_get, n_allow_set),
            ("types", n_types_get, n_readonly_set),
            ("files", n_files_get, n_readonly_set),
            ("items", n_items_get, n_readonly_set),
        ],
    )?;
    // `dtl_ctor` (and with it `dtl_proto`, via `.prototype`) stays
    // temp-rooted across the two later builds; each later ctor is
    // likewise held across its successor, and everything lands in the
    // global at the end.
    let (item_proto, list_proto) = with_temp_root(
        heap,
        Value::Object(dtl_ctor),
        |heap| -> Result<(Gc<Object>, Gc<Object>), ApiError> {
            let (item_ctor, item_proto) = install_interface(
                heap,
                "DataTransferItem",
                n_item_ctor,
                &[
                    ("getAsString", n_item_get_as_string),
                    ("getAsFile", n_item_get_as_file),
                ],
                &[
                    ("kind", n_item_kind_get, n_readonly_set),
                    ("type", n_item_type_get, n_readonly_set),
                ],
            )?;
            with_temp_root(heap, Value::Object(item_ctor), |heap| {
                let (list_ctor, list_proto) = install_interface(
                    heap,
                    "DataTransferItemList",
                    n_list_ctor,
                    &[
                        ("add", n_list_add),
                        ("remove", n_list_remove),
                        ("clear", n_list_clear),
                    ],
                    &[("length", n_list_length_get, n_readonly_set)],
                )?;
                with_temp_root(heap, Value::Object(list_ctor), |heap| {
                    define_to_string_tag(heap, dtl_proto, "DataTransfer")?;
                    define_to_string_tag(heap, item_proto, "DataTransferItem")?;
                    define_to_string_tag(heap, list_proto, "DataTransferItemList")?;
                    // Root the whole interface graph: from here on every
                    // ctor/proto pair is reachable through the global.
                    def(heap, global, "DataTransfer", Value::Object(dtl_ctor))?;
                    def(heap, global, "DataTransferItem", Value::Object(item_ctor))?;
                    def(
                        heap,
                        global,
                        "DataTransferItemList",
                        Value::Object(list_ctor),
                    )?;
                    Ok::<(), ApiError>(())
                })?;
                Ok((item_proto, list_proto))
            })
        },
    )?;
    HOSTS.with(|h| {
        if let Some(host) = h.borrow_mut().get_mut(&ctx.0) {
            host.dtl_proto = Some(dtl_proto);
            host.item_proto = Some(item_proto);
            host.list_proto = Some(list_proto);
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
    use crate::vm::Vm;

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: `WebApis` holds the document only as a
        // `Weak`, so dropping this `Rc` strands every DOM binding (the
        // `bindings_range` fixture idiom).
        #[allow(dead_code)]
        doc: std::rc::Rc<std::cell::RefCell<bowser_dom::Document>>,
        ctx: ContextId,
        #[allow(dead_code)] // keep the realm global rooted for the page bindings
        global: Gc<Object>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_dtl_context(self.ctx);
        }
    }

    /// The production page-context fixture: a real
    /// `install_page_web_apis` realm (so `document` and the element
    /// prototype exist) plus this module's install.
    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) =
            bowser_dom::Document::parse_html(b"<!DOCTYPE html><html><body></body></html>");
        let doc = std::rc::Rc::new(std::cell::RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("page web apis install"),
        );
        let global = match vm.get_global("globalThis") {
            Some(Value::Object(g)) => g,
            _ => panic!("globalThis"),
        };
        install_dtl(vm.heap_mut(), global, ctx).expect("install_dtl");
        Fx {
            vm,
            doc,
            ctx,
            global,
        }
    }

    /// A minted `DataTransfer` bound to the JS-visible global `dt`.
    fn fresh_dt(fx: &mut Fx) -> Value {
        let dt = new_data_transfer(fx.vm.heap_mut(), fx.ctx).expect("mint");
        let v = Value::Object(dt);
        fx.vm.set_global("dt", v);
        v
    }

    /// Eval, unwrapping failure.
    fn eval_value(fx: &mut Fx, src: &str) -> Value {
        fx.vm
            .eval(src)
            .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"))
    }

    /// Eval to a string via `'' + (...)`.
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

    /// Evaluate an expression under `try`/`catch`, returning either
    /// `"no-throw"` or `"TypeError:<message>"` / `"Other:<value>"`.
    /// Assert via `String::starts_with`, never `join()` (it renders
    /// `null`/`undefined` as `""`).
    fn eval_catch(fx: &mut Fx, src: &str) -> String {
        let script = format!(
            "(function () {{ try {{ ({src}); return 'no-throw'; }} \
             catch (e) {{ return e instanceof TypeError \
             ? 'TypeError:' + e.message : 'Other:' + e; }} }})()"
        );
        match eval_value(fx, &script) {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected string from {src:?}, got {other:?}"),
        }
    }

    // -- construction and surface ------------------------------------------

    #[test]
    fn ctor_new_throws_illegal_constructor() {
        let mut fx = setup();
        assert_eq!(
            eval_catch(&mut fx, "new DataTransfer()"),
            "TypeError:Illegal constructor: DataTransfer is minted by drag events"
        );
    }

    #[test]
    fn plain_call_and_sibling_ctors_throw() {
        let mut fx = setup();
        assert_eq!(
            eval_catch(&mut fx, "DataTransfer()"),
            "TypeError:Illegal constructor: DataTransfer is minted by drag events"
        );
        assert_eq!(
            eval_catch(&mut fx, "new DataTransferItem()"),
            "TypeError:Illegal constructor: DataTransferItem is minted by DataTransfer"
        );
        assert_eq!(
            eval_catch(&mut fx, "new DataTransferItemList()"),
            "TypeError:Illegal constructor: DataTransferItemList is minted by DataTransfer"
        );
    }

    #[test]
    fn surface_function_shape_and_to_string_tags() {
        let mut fx = setup();
        assert_eq!(eval_str(&mut fx, "typeof DataTransfer"), "function");
        assert_eq!(
            eval_str(
                &mut fx,
                "DataTransfer.prototype[Symbol.toStringTag] === 'DataTransfer' ? 'yes' : 'no'"
            ),
            "yes"
        );
        assert_eq!(
            eval_str(
                &mut fx,
                "DataTransferItem.prototype[Symbol.toStringTag] === 'DataTransferItem' ? 'yes' : 'no'"
            ),
            "yes"
        );
        assert_eq!(
            eval_str(
                &mut fx,
                "DataTransferItemList.prototype[Symbol.toStringTag] === 'DataTransferItemList' ? 'yes' : 'no'"
            ),
            "yes"
        );
        // `name`/`length` read like a spec interface object.
        assert_eq!(eval_str(&mut fx, "DataTransfer.name"), "DataTransfer");
        assert_eq!(eval_int(&mut fx, "DataTransfer.length"), 0);
    }

    #[test]
    fn instanceof_all_three_interfaces() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        assert!(eval_bool(
            &mut fx,
            "dt instanceof DataTransfer && dt.items instanceof DataTransferItemList"
        ));
        assert!(eval_bool(
            &mut fx,
            "dt.setData('text/plain', 'x'); dt.items[0] instanceof DataTransferItem"
        ));
    }

    // -- defaults and props -------------------------------------------------

    #[test]
    fn defaults_and_effect_props() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        assert_eq!(eval_str(&mut fx, "dt.dropEffect"), "none");
        assert_eq!(eval_str(&mut fx, "dt.effectAllowed"), "none");
        assert_eq!(eval_int(&mut fx, "dt.types.length"), 0);
        assert_eq!(eval_int(&mut fx, "dt.files.length"), 0);
        assert!(eval_bool(&mut fx, "Array.isArray(dt.types) === true"));
        assert!(eval_bool(&mut fx, "Array.isArray(dt.files) === true"));
        // Fresh reads: two `types` reads never alias.
        assert!(eval_bool(&mut fx, "dt.types !== dt.types"));
        // Setters accept and read back any string (v1 divergence:
        // no enumerated-value validation).
        fx.vm
            .eval("dt.dropEffect = 'copy'; dt.effectAllowed = 'all';")
            .expect("set effects");
        assert_eq!(eval_str(&mut fx, "dt.dropEffect"), "copy");
        assert_eq!(eval_str(&mut fx, "dt.effectAllowed"), "all");
    }

    // -- setData/getData/clearData -----------------------------------------

    #[test]
    fn set_get_round_trip_and_case_folding() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("dt.setData('TEXT/PLAIN', 'hello')")
            .expect("setData");
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "hello");
        assert_eq!(eval_str(&mut fx, "dt.getData('Text/Plain')"), "hello");
        assert_eq!(eval_int(&mut fx, "dt.types.length"), 1);
        assert_eq!(eval_str(&mut fx, "dt.types[0]"), "text/plain");
        // Overwrite in place keeps insertion order.
        fx.vm
            .eval("dt.setData('text/plain', 'bye'); dt.setData('text/html', '<b>');")
            .expect("more");
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "bye");
        assert_eq!(
            eval_str(&mut fx, "dt.types.join(',')"),
            "text/plain,text/html"
        );
    }

    #[test]
    fn get_data_unknown_type_is_empty_string() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "");
        fx.vm.eval("dt.setData('text/plain', 'x')").expect("set");
        assert_eq!(eval_str(&mut fx, "dt.getData('text/html')"), "");
    }

    #[test]
    fn clear_data_selective_and_all() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("dt.setData('text/plain', 'a'); dt.setData('text/html', 'b'); dt.setData('x-custom', 'c');")
            .expect("set all");
        fx.vm.eval("dt.clearData('TEXT/HTML')").expect("clear one");
        assert_eq!(
            eval_str(&mut fx, "dt.types.join(',')"),
            "text/plain,x-custom"
        );
        assert_eq!(eval_str(&mut fx, "dt.getData('text/html')"), "");
        // An unknown or empty type is a no-op.
        fx.vm
            .eval("dt.clearData('application/zip')")
            .expect("unknown");
        fx.vm.eval("dt.clearData('')").expect("empty type");
        assert_eq!(eval_int(&mut fx, "dt.types.length"), 2);
        fx.vm.eval("dt.clearData()").expect("clear all");
        assert_eq!(eval_int(&mut fx, "dt.types.length"), 0);
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "");
    }

    #[test]
    fn set_data_empty_or_missing_type_throws() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        assert!(eval_catch(&mut fx, "dt.setData('', 'x')").starts_with("TypeError"));
        assert!(eval_catch(&mut fx, "dt.setData()").starts_with("TypeError"));
        // Missing data argument.
        assert!(eval_catch(&mut fx, "dt.setData('text/plain')").starts_with("TypeError"));
    }

    #[test]
    fn types_insertion_order_not_sorted() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("dt.setData('text/html', 'a'); dt.setData('TEXT/PLAIN', 'b'); dt.setData('text/uri-list', 'c'); dt.setData('text/plain', 'd');")
            .expect("set");
        // Spec: insertion order of unique types, NOT sorted.
        assert_eq!(
            eval_str(&mut fx, "dt.types.join(',')"),
            "text/html,text/plain,text/uri-list"
        );
    }

    // -- items live mirror ---------------------------------------------------

    #[test]
    fn items_same_object_and_setdata_mirror() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        // [SameObject]: repeated reads return one list (v1 divergence,
        // spec silent; pinned here).
        assert!(eval_bool(&mut fx, "dt.items === dt.items"));
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 0);
        fx.vm.eval("dt.setData('text/plain', 'x')").expect("set");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 1);
        assert!(eval_bool(
            &mut fx,
            "dt.items[0] instanceof DataTransferItem"
        ));
        assert_eq!(eval_str(&mut fx, "dt.items[0].kind"), "string");
        assert_eq!(eval_str(&mut fx, "dt.items[0].type"), "text/plain");
    }

    #[test]
    fn items_add_updates_getdata_and_types() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("var it = dt.items.add('data', 'application/json');")
            .expect("add");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 1);
        assert_eq!(eval_str(&mut fx, "dt.getData('APPLICATION/JSON')"), "data");
        assert_eq!(eval_str(&mut fx, "dt.types[0]"), "application/json");
        assert!(eval_bool(&mut fx, "it instanceof DataTransferItem"));
        assert_eq!(eval_str(&mut fx, "it.kind"), "string");
        assert_eq!(eval_str(&mut fx, "it.type"), "application/json");
    }

    #[test]
    fn items_remove_and_clear_through_the_list() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("dt.items.add('a', 'text/plain'); dt.items.add('b', 'text/html'); dt.items.add('c', 'x/y');")
            .expect("add 3");
        fx.vm.eval("dt.items.remove(1)").expect("remove");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 2);
        assert_eq!(eval_str(&mut fx, "dt.types.join(',')"), "text/plain,x/y");
        assert_eq!(eval_str(&mut fx, "dt.getData('text/html')"), "");
        assert_eq!(eval_str(&mut fx, "dt.items[0].type"), "text/plain");
        assert_eq!(eval_str(&mut fx, "dt.items[1].type"), "x/y");
        fx.vm.eval("dt.items.clear()").expect("clear");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 0);
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "");
    }

    #[test]
    fn items_remove_out_of_range_throws_index_size_error() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm.eval("dt.setData('text/plain', 'x')").expect("set");
        assert!(eval_catch(&mut fx, "dt.items.remove(2)").starts_with("TypeError:IndexSizeError"));
        assert!(eval_catch(&mut fx, "dt.items.remove(-1)").starts_with("TypeError:IndexSizeError"));
        // Non-integer index too.
        assert!(
            eval_catch(&mut fx, "dt.items.remove(0.5)").starts_with("TypeError:IndexSizeError")
        );
    }

    #[test]
    fn items_add_duplicate_type_updates_in_place() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval("dt.items.add('first', 'text/plain'); dt.items.add('second', 'TEXT/PLAIN');")
            .expect("add twice");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 1);
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "second");
    }

    #[test]
    fn items_add_plain_object_coerces_to_string() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        // A non-Blob object first argument goes through WebIDL string
        // coercion (the `arg_to_string` boundary), not the File arm.
        fx.vm
            .eval("dt.items.add({}, 'text/plain')")
            .expect("add plain object stringifies");
        assert_eq!(
            eval_str(&mut fx, "dt.getData('text/plain')"),
            "[object Object]"
        );
    }

    #[test]
    fn get_as_string_invokes_synchronously_with_data() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval(
                "dt.setData('text/plain', 'payload');\
                 var log = '';\
                 dt.items[0].getAsString(function (s) {\
                     'use strict';\
                     log += (this === undefined ? 'undef-this;' : 'bound-this;') + s + ';';\
                 });\
                 // Synchronous divergence: the callback has already run.
                 log += 'after;'",
            )
            .expect("getAsString");
        assert_eq!(eval_str(&mut fx, "log"), "undef-this;payload;after;");
        // A non-callable argument throws; a live entry stays readable.
        assert!(eval_catch(&mut fx, "dt.items[0].getAsString('nope')").starts_with("TypeError"));
    }

    #[test]
    fn get_as_file_returns_null() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm.eval("dt.setData('text/plain', 'x')").expect("set");
        // `null`, not `undefined` — assert with `===` semantics.
        assert!(eval_bool(&mut fx, "dt.items[0].getAsFile() === null"));
    }

    #[test]
    fn stale_item_after_removal_keeps_snapshot() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        fx.vm
            .eval(
                "dt.setData('text/plain', 'x');\
                 var it = dt.items[0];\
                 dt.clearData('text/plain');",
            )
            .expect("set + clear");
        // The captured kind/type survive the removal; getAsString
        // refuses to invoke on the dead entry (documented divergence).
        assert_eq!(eval_str(&mut fx, "it.kind"), "string");
        assert_eq!(eval_str(&mut fx, "it.type"), "text/plain");
        let mut called = Value::Bool(false);
        fx.vm.set_global("called", called);
        fx.vm
            .eval("it.getAsString(function (s) { called = true; });")
            .expect("getAsString on stale");
        called = fx.vm.get_global("called").expect("called");
        assert_eq!(called, Value::Bool(false));
    }

    #[test]
    fn readonly_store_refuses_setters() {
        let mut fx = setup();
        let dt = fresh_dt(&mut fx);
        let Value::Object(obj) = dt else {
            unreachable!()
        };
        fx.vm
            .eval("dt.setData('text/plain', 'x')")
            .expect("seed before ro");
        // The future drag-event wiring flips read-only through the
        // production seam (host store + mirrored hidden slot).
        set_transfer_read_only(fx.vm.heap_mut(), obj, true).expect("stamp read-only");
        let r = eval_catch(&mut fx, "dt.setData('text/html', 'y')");
        assert!(r.starts_with("TypeError:InvalidStateError"), "{r}");
        assert!(
            eval_catch(&mut fx, "dt.items.add('z', 'a/b')")
                .starts_with("TypeError:InvalidStateError")
        );
        assert!(eval_catch(&mut fx, "dt.clearData()").starts_with("TypeError:InvalidStateError"));
        // Readers still read.
        assert_eq!(eval_str(&mut fx, "dt.getData('text/plain')"), "x");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 1);
    }

    #[test]
    fn store_caps_at_max_entries() {
        let mut fx = setup();
        fresh_dt(&mut fx);
        // Fill to the cap (unique types; overwrites do not consume).
        let mut src = String::new();
        src.push_str(
            "(function () { for (var i = 0; i < 256; i++) { dt.setData('t' + i, 'v'); } })();",
        );
        fx.vm.eval(&src).expect("fill");
        assert_eq!(eval_int(&mut fx, "dt.items.length"), 256);
        // One more unique type throws.
        assert!(
            eval_catch(&mut fx, "dt.setData('overflow', 'x')")
                .starts_with("TypeError:InvalidModificationError")
        );
        // Overwriting an existing type is still fine.
        fx.vm.eval("dt.setData('t0', 'new')").expect("overwrite ok");
        assert_eq!(eval_str(&mut fx, "dt.getData('t0')"), "new");
    }
}
