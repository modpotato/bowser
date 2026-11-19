//! `URL.createObjectURL` / `URL.revokeObjectURL` (File API §2.2) — the
//! object-URL *registry*, as a bindings island.
//!
//! An object URL is a short opaque string that names a `Blob` (or `File`)
//! for as long as the document keeps the registration alive. Browsers
//! mint `blob:<origin>/<uuid>`, remember the mapping in a per-document
//! table, and drop it on `revokeObjectURL`. That is exactly what this
//! module implements, with two structural differences forced by the
//! engine:
//!
//! * The table stores **POD only** — the blob's `(ContextId, handle)`
//!   identity plus its content type — never a `Gc` handle or a JS value.
//!   This is why the module keeps no holder object on the global: there
//!   is nothing to root (contrast [`bindings_blob`](crate::bindings_blob)
//!   and [`bindings_idb`](crate::bindings_idb), whose tables index
//!   thenables and therefore need a hidden dense array to keep them
//!   alive). The only hidden keys are two stamps on the `URL`
//!   constructor, and the state lives in a
//!   thread-local [`HashMap`] keyed by [`ContextId`].
//! * The URL string is minted from the document origin captured at
//!   install time (`WebApis::base_url`, the same URL the `URL`
//!   constructor resolves relatives against) plus a v4 UUID drawn from
//!   `bowser_net::crypto::fill_random`, the entropy source
//!   `crypto.getRandomValues` uses.
//!
//! # What is real
//!
//! * `URL.createObjectURL(blob)` mints a fresh `blob:` URL per call,
//!   even for the same blob (spec: each call generates its own UUID —
//!   verified against Chrome 141, which does not dedupe either).
//! * `File` instances are accepted: a `File` carries the blob identity
//!   slots (see [`bindings_blob::attach_blob_payload`]), so the same
//!   brand check that accepts a `Blob` accepts a `File`.
//! * `URL.revokeObjectURL(url)` unregisters the mapping. It is
//!   deliberately forgiving, matching Chrome: an unknown, already
//!   revoked, or non-`blob:` string is a silent no-op, and `undefined`
//!   stringifies to `"undefined"` and is likewise a no-op. Only a
//!   missing argument or a value whose `ToString` throws (a `Symbol`)
//!   is a `TypeError`.
//! * `createObjectURL.length === 1` and `revokeObjectURL.length === 1`,
//!   the browser-reported arities.
//! * The receiver is ignored, again matching Chrome:
//!   `URL.createObjectURL.call({}, blob)` mints normally.
//!
//! # The registry is a registration, not a byte copy
//!
//! `createObjectURL` records the blob's identity; it does **not** copy
//! its bytes. The bytes stay in the [`bindings_blob`] table, which owns
//! them for the life of the context, so a registration can never
//! dangle: the worst case is a registration that names a handle whose
//! context has been torn down, which resolves to nothing (see
//! [`resolve_object_url`]).
//!
//! # Deliberate divergences (documented rather than faked)
//!
//! * **Nothing serves the URL yet.** The engine's network stack accepts
//!   `http`/`https` only (`bowser_net::fetch` returns
//!   `FetchError::UnsupportedScheme` for anything else) and there is no
//!   `<img>`/`<video>` loader that consults an object-URL table, so
//!   `fetch(createObjectURL(blob))` fails and `img.src = <object url>`
//!   loads nothing. The mapping is real and queryable through
//!   [`resolve_object_url`]; wiring one consumer is a `bindings.rs`
//!   change, not a change here (see the module's Wiring section).
//! * **No `MediaSource` overload.** `createObjectURL` takes `Blob` or
//!   `MediaSource`; this engine has no `MediaSource` interface at all,
//!   so every non-`Blob` argument is rejected with the same
//!   "overload resolution failed" `TypeError` Chrome reports in a realm
//!   where the `MediaSource` overload does not match. That is the
//!   honest answer rather than a second fake branch.
//! * **Revocation is immediate.** The spec marks an entry for revocation
//!   and lets in-flight loads finish; with no consumer there is nothing
//!   in flight, so the entry is dropped at once.
//! * **Per-context, not per-origin.** Each [`ContextId`] owns its table,
//!   so two tabs never see each other's object URLs. Browsers scope the
//!   registry to the document (and share blob URLs across same-origin
//!   documents in the same agent cluster); a Bowser page is
//!   single-document, so the two coincide except for cross-tab sharing.
//! * **The brand check is the engine's, so a forged blob is possible.**
//!   A page that hand-writes the hidden `"\0bowser:blob-…"` slots onto
//!   its own object can mint a URL naming a handle it does not own.
//!   Both parties are the same script in the same context, so this
//!   crosses no isolation boundary — it is the same trust domain Chrome
//!   gives object URLs within one origin.
//! * **One cap browsers do not have**: [`MAX_OBJECT_URLS_PER_CTX`]. See
//!   below.
//! * Content types longer than [`MAX_CONTENT_TYPE_BYTES`] are dropped
//!   from the entry (kept `None`) rather than stored: the type is only a
//!   hint for a future consumer, and a pathological `options.type`
//!   should not be multiplied by the URL count.
//!
//! # Caps
//!
//! * [`MAX_OBJECT_URLS_PER_CTX`] = 1024 live registrations. The 1025th
//!   `createObjectURL` throws `TypeError`. Browsers have no cap because
//!   the registry dies with the document; a Rust-side table needs one,
//!   exactly as the blob/idb/Web-Locks tables do. Because one blob may
//!   be registered many times, this bounds registrations, not blobs.
//! * [`MAX_UUID_ATTEMPTS`] = 8 draws before a mint gives up. Collisions
//!   are astronomically unlikely (122 random bits); the retry exists so
//!   a broken entropy source cannot silently hand out a duplicate URL
//!   that would make `revokeObjectURL` ambiguous.
//!
//! # Wiring (orchestrator)
//!
//! This is an unwired island: it edits no other file. Two lines belong
//! in `bindings.rs`, one in `lib.rs` (item 4 is a later wave, not
//! required for the surface to work):
//!
//! 1. `lib.rs`: `mod bindings_object_url;` (alphabetical, after
//!    `bindings_navigator_details`).
//! 2. `bindings.rs`, in `install_web_apis_inner` — **after** the
//!    `crate::bindings_url::install_url(...)` call, because this module
//!    patches the `URL` constructor that call installs:
//!    `crate::bindings_object_url::install_object_url(heap, global, ContextId(id))?;`
//! 3. `bindings.rs`, in `remove_context`:
//!    `crate::bindings_object_url::remove_object_url_context(id);`
//! 4. To serve the URLs (a separate wave), the consumer calls
//!    [`resolve_object_url`] with the page's `ContextId` and the URL
//!    string, then reads the bytes out of the blob table. The blob side
//!    of that read is already `pub(crate)`
//!    ([`bindings_blob::fetch_body_bytes_of`]) but takes a `Value`, so a
//!    by-handle byte read wants a new
//!    `bindings_blob::bytes_of_handle(ctx: ContextId, handle: u32) ->
//!    Option<Vec<u8>>` seam (~6 lines next to that module's private
//!    `fn host`, which is the only place `BlobHost::blobs` is
//!    reachable). This module cannot add it: `bindings_blob.rs` is owned
//!    elsewhere.
//!
//! # Missing seam this module works around
//!
//! [`bindings_blob`] identifies a `Blob` through its hidden
//! `BLOB_CTX_KEY`/`BLOB_ID_KEY` pair, but the only `pub(crate)` readers
//! are `is_blob_value` (a bool) and `fetch_body_bytes_of` (which copies
//! the payload). Neither is usable here: this module needs the *identity*
//! and must not copy 64 MiB to mint a 50-byte string. So
//! [`blob_identity_of`] mirrors the three hidden key literals below and
//! reads the slots directly. The exact wiring hook that removes the
//! mirror: promote `bindings_blob`'s existing private
//! `fn blob_identity_of(heap: &Heap, obj: Gc<Object>) ->
//! Result<(ContextId, u32), NativeError>` to `pub(crate)`, promote
//! `BLOB_TYPE_KEY`'s reader to a small
//! `pub(crate) fn blob_content_type_of(heap, obj) -> Option<String>`,
//! then delete the two functions in this file and call those. The
//! literals must stay in sync until then (they are non-configurable
//! engine-written slots, so the engine is the only writer).

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::bindings::{ApiError, ContextId, arg_to_string, err_type, web_apis, with_temp_root};
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden stamp on the `URL` constructor carrying the [`ContextId`] that
/// installed this module.
///
/// Deliberately *not* the engine's shared [`CTX_KEY`](crate::bindings::CTX_KEY):
/// stamping that on `URL` would make `URL` look like a context-carrying
/// host object to every `apis_rc(this)` caller in the crate, which is a
/// behaviour change this island has no business making. This key is read
/// by [`resolve_ctx`] only.
const URL_CTX_KEY: &str = "\u{0}bowser:object-url-ctx";

/// Hidden `BLOB_CTX_KEY` mirror — see the module docs' "Missing seam"
/// section. Must match [`bindings_blob`]'s private literal.
const BLOB_CTX_KEY: &str = "\u{0}bowser:blob-ctx";

/// Hidden `BLOB_ID_KEY` mirror; same caveat as [`BLOB_CTX_KEY`].
const BLOB_ID_KEY: &str = "\u{0}bowser:blob-id";

/// Hidden `BLOB_TYPE_KEY` mirror; same caveat as [`BLOB_CTX_KEY`].
const BLOB_TYPE_KEY: &str = "\u{0}bowser:blob-type";

/// Live object-URL registrations per context. The 1025th
/// `createObjectURL` throws; see the module docs' caps section.
pub const MAX_OBJECT_URLS_PER_CTX: usize = 1024;

/// UUID draws per mint before giving up. A collision needs two equal
/// 122-bit draws, so this never fires in practice; it exists so a broken
/// entropy source cannot mint the *same* URL twice (which would make
/// `revokeObjectURL` ambiguous — revoking one registration would
/// appear to revoke the other).
pub const MAX_UUID_ATTEMPTS: u32 = 8;

/// Longest content type carried in a registration. Anything longer is
/// stored as `None` (see the divergences list): the type is a hint for
/// a future consumer, not part of the URL.
pub const MAX_CONTENT_TYPE_BYTES: usize = 256;

/// One live object-URL registration.
#[derive(Clone, Debug, PartialEq)]
struct ObjectUrlEntry {
    /// Context that owns the *bytes* (the blob's context — a blob from a
    /// sibling realm keeps its own table; see the module docs).
    blob_ctx: u32,
    /// Handle into that context's blob table.
    handle: u32,
    /// The blob's `type` at mint time, or `None` when it was empty or
    /// over [`MAX_CONTENT_TYPE_BYTES`].
    content_type: Option<String>,
}

/// Per-context object-URL state: the registrations and the origin
/// serialization captured at install time.
///
/// Holds **no `Gc` handles and no JS values** — see the module docs. That
/// is what lets the module skip a holder object entirely.
struct ObjectUrlHost {
    /// The origin baked into every URL this context mints: the
    /// serialization of the document base URL's origin, or `"null"` for
    /// an opaque origin (`file:`, `data:`, a bare test heap).
    origin: String,
    /// Live registrations, keyed by the minted URL string.
    entries: HashMap<String, ObjectUrlEntry>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, ObjectUrlHost>> = RefCell::new(HashMap::new());
}

/// Borrow a context's host, or fail the call the way a torn-down context
/// must (the caller is page script in a tab that no longer exists).
fn host<R>(ctx: u32, f: impl FnOnce(&mut ObjectUrlHost) -> R) -> Result<R, NativeError> {
    HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("URL.createObjectURL: context is gone"))
    })
}

// ---------------------------------------------------------------------------
// Installation / teardown / queries
// ---------------------------------------------------------------------------

/// Install `URL.createObjectURL` and `URL.revokeObjectURL`.
///
/// Must run **after** [`install_url`](crate::bindings_url::install_url):
/// the module adds the two methods to the `URL` constructor that call
/// creates, and does nothing (returns `Ok`) when there is no `URL` to
/// extend — a realm without the URL binding has no object-URL surface
/// either, and inventing a second `URL` here would shadow the real one.
///
/// Re-installing for the same `ctx` replaces the host, so a page that
/// re-parses starts from an empty registry (the `context is gone` path
/// in [`host`] is only for a *removed* context).
pub fn install_object_url(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    // Resolve the origin from the registered context's base URL. A bare
    // heap with no registered context (a unit-test fixture that installed
    // URLs by hand) falls back to the opaque origin `"null"`, which is
    // what Chrome reports on `about:blank`-adjacent pages too.
    let origin = match web_apis(ctx) {
        Some(apis) => {
            let url = apis.borrow().base_url.clone();
            url.origin_serialized()
        }
        None => "null".to_string(),
    };

    HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            ObjectUrlHost {
                origin: origin.clone(),
                entries: HashMap::new(),
            },
        );
    });

    let Some(Value::Object(url_ctor)) = heap
        .get_property(global, Wtf8::from_str("URL"))
        .map(|p| p.value)
    else {
        // No `URL` in this realm: nothing to extend. The host stays
        // installed so a later re-install after `install_url` works
        // without a second call.
        return Ok(());
    };

    with_temp_root(
        heap,
        Value::Object(url_ctor),
        |heap| -> Result<(), ApiError> {
            // The methods are rebuilt per install (not shared), so their
            // `length`/`name` are the browser-reported ones rather than the
            // engine's bare `NativeFunction` defaults.
            let create = new_native_function(heap, "createObjectURL", n_create_object_url, 1)
                .map_err(|_| ApiError::OutOfMemory)?;
            let revoke = new_native_function(heap, "revokeObjectURL", n_revoke_object_url, 1)
                .map_err(|_| ApiError::OutOfMemory)?;
            with_temp_root(heap, Value::Object(create), |heap| {
                with_temp_root(heap, Value::Object(revoke), |heap| {
                    heap.define_property_str(
                        url_ctor,
                        "createObjectURL",
                        Property::data(Value::Object(create)),
                    )?;
                    heap.define_property_str(
                        url_ctor,
                        "revokeObjectURL",
                        Property::data(Value::Object(revoke)),
                    )?;
                    // `URL.createObjectURL.length` is read-only in browsers
                    // (`{writable: false, enumerable: true, configurable:
                    // true}`, like every other static interface method);
                    // `Property::data` is writable, so pin the two the spec
                    // reports as non-writable. The function's own `length`
                    // is already set by `new_native_function`.
                    pin_non_writable(heap, create, "length")?;
                    pin_non_writable(heap, revoke, "length")?;
                    Ok::<(), ApiError>(())
                })
            })?;
            Ok::<(), ApiError>(())
        },
    )?;

    // Stamp the realm identity on the constructor. Internal
    // (non-enumerable) and overwritten on re-install, so a second
    // `install_web_apis` on the same global replaces rather than fails
    // (the `def_locked_data` shape in `bindings.rs`). The origin itself
    // lives only in the host — see [`resolve_ctx`] for why the natives
    // do not need a per-constructor copy.
    with_temp_root(heap, Value::Object(url_ctor), |heap| {
        heap.define_property_str(url_ctor, URL_CTX_KEY, hidden_data(Value::Int(ctx.0 as i32)))?;
        Ok::<(), ApiError>(())
    })?;
    Ok(())
}

/// Make an already-defined own data property non-writable while leaving
/// its enumerable/configurable flags as they are (the `Function.length`
/// attribute set browsers report). `define_property_str` overwrites
/// regardless of attributes, so this really re-defines rather than
/// failing.
fn pin_non_writable(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
) -> Result<(), crate::gc::AllocError> {
    if let Some(prop) = heap.get_property(obj, Wtf8::from_str(name)) {
        heap.define_property_str(
            obj,
            name,
            Property {
                value: prop.value,
                writable: false,
                enumerable: prop.enumerable,
                configurable: prop.configurable,
            },
        )?;
    }
    Ok(())
}

/// A hidden slot: non-enumerable, non-writable, non-configurable — the
/// `def_hidden` shape the sibling islands use for engine-written state.
fn hidden_data(val: Value) -> Property {
    Property {
        value: val,
        writable: false,
        enumerable: false,
        configurable: false,
    }
}

/// Drop a context's object-URL registrations. Call alongside
/// [`remove_context`](crate::bindings::remove_context) when the tab
/// closes. Safe for a context that never installed the module, and
/// idempotent.
///
/// Nothing else needs undoing: the registry holds no timers and no GC
/// handles, and the blob bytes belong to [`bindings_blob`], which has its
/// own teardown.
pub fn remove_object_url_context(ctx: ContextId) {
    HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
}

/// Resolve an object URL back to the blob it names: `(blob context,
/// blob handle, content type)`.
///
/// `None` means "no live registration in this context" — an unknown
/// string, a non-`blob:` string, a URL already revoked, or a context that
/// never installed the module. This is the seam a future consumer
/// (`<img src>`, `fetch`, `<video src>`) calls; see the module docs'
/// Wiring section for the byte-read half.
///
/// The returned context is the **blob's**, which need not be the caller's
/// (a `Blob` built in a sibling realm keeps its own table), so the caller
/// must resolve bytes against the returned id rather than its own.
pub fn resolve_object_url(ctx: ContextId, url: &str) -> Option<(ContextId, u32, Option<String>)> {
    let found = HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .and_then(|h| h.entries.get(url).cloned())
    })?;
    Some((ContextId(found.blob_ctx), found.handle, found.content_type))
}

/// Number of live registrations in a context; `0` when it never installed
/// the module. Exposed for tests and for a future consumer that wants to
/// bound its own work.
pub fn object_url_count(ctx: ContextId) -> usize {
    HOSTS.with(|hosts| hosts.borrow().get(&ctx.0).map_or(0, |h| h.entries.len()))
}

// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------

/// `URL.createObjectURL(blob)` → a fresh `blob:<origin>/<uuid>` string and
/// a new entry in this context's registry.
///
/// Check order mirrors what a page can observe in Chrome: argument
/// presence, then overload resolution (the `Blob` brand), then the
/// module's own cap. The receiver is ignored — `URL.createObjectURL` used
/// as a bare function mints normally — so the realm is resolved from the
/// `URL` constructor when it is the receiver and from the sole installed
/// context otherwise (see [`resolve_ctx`]).
fn n_create_object_url(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Some(arg) = args.first().copied() else {
        return Err(err_type(
            "URL.createObjectURL: 1 argument required, but only 0 present",
        ));
    };
    let ctx = resolve_ctx(heap, this)?;
    // `Blob` brand: the engine-written hidden identity pair. `File`
    // instances carry it too (a `File` *is* a `Blob`), which is why the
    // one check serves both overloads the spec allows.
    let Some((blob_ctx, handle)) = blob_identity_of(heap, arg) else {
        // The specification's other overload takes a `MediaSource`,
        // which this engine does not implement. Chrome's own message in
        // that situation is the terse "Overload resolution failed."; the
        // message here names both interfaces so a page author can tell
        // "not a Blob" from "MediaSource does not exist yet".
        return Err(err_type(
            "URL.createObjectURL: argument does not implement any of Blob or MediaSource (this engine has no MediaSource)",
        ));
    };
    let content_type = blob_content_type_of(heap, arg);

    let url = host(ctx.0, |h| {
        if h.entries.len() >= MAX_OBJECT_URLS_PER_CTX {
            return Err(err_type(format!(
                "URL.createObjectURL: this context exceeds the {}-object-URL cap",
                MAX_OBJECT_URLS_PER_CTX
            )));
        }
        // Each call mints a fresh URL, even for the same blob (the spec
        // generates a new UUID per call; Chrome does not dedupe).
        let mut minted = None;
        for _ in 0..MAX_UUID_ATTEMPTS {
            let candidate = format!("blob:{}/{}", h.origin, mint_uuid()?);
            if !h.entries.contains_key(&candidate) {
                minted = Some(candidate);
                break;
            }
        }
        let Some(url) = minted else {
            // Unreachable with a working entropy source; refusing is
            // better than handing out a duplicate the page cannot
            // revoke independently.
            return Err(err_type(
                "URL.createObjectURL: could not mint a unique UUID",
            ));
        };
        h.entries.insert(
            url.clone(),
            ObjectUrlEntry {
                blob_ctx: blob_ctx.0,
                handle,
                content_type,
            },
        );
        Ok(url)
    })??;
    Ok(Value::Str(heap.alloc_str(&url)?))
}

/// `URL.revokeObjectURL(url)` → `undefined`. Unregisters the mapping for
/// `url`; unknown, foreign, already-revoked, and non-`blob:` strings are
/// silent no-ops (Chrome parity — revoking twice is not an error).
///
/// Only two things can fail: a missing argument, and a value whose
/// `ToString` throws (a `Symbol`).
fn n_revoke_object_url(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Some(arg) = args.first().copied() else {
        return Err(err_type(
            "URL.revokeObjectURL: 1 argument required, but only 0 present",
        ));
    };
    let ctx = resolve_ctx(heap, this)?;
    // `ToString` first: `undefined` becomes `"undefined"` (a harmless
    // no-op, as in Chrome), while a `Symbol` throws.
    let url = arg_to_string(heap, arg)?;
    // A miss is not an error: the entry may never have existed, or this
    // may be the second revoke of the same URL.
    host(ctx.0, |h| {
        h.entries.remove(&url);
    })?;
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Resolve the calling realm for a `URL` static.
///
/// In order:
/// 1. the receiver's [`URL_CTX_KEY`] stamp (the normal path — the method
///    is called as `URL.createObjectURL(...)`);
/// 2. the sole installed context, because `createObjectURL` used as a
///    bare function has no receiver at all and Chrome still mints. With
///    more than one page context installed the realm is genuinely
///    ambiguous, so this fails closed with a `TypeError` rather than
///    guessing another tab's origin.
fn resolve_ctx(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    if let Value::Object(obj) = this
        && let Some(ctx) = read_hidden_int(heap, obj, URL_CTX_KEY)
    {
        return Ok(ContextId(ctx as u32));
    }
    let sole = HOSTS.with(|hosts| {
        let hosts = hosts.borrow();
        if hosts.len() == 1 {
            hosts.keys().next().copied()
        } else {
            None
        }
    });
    sole.map(ContextId).ok_or_else(|| {
        err_type("URL.createObjectURL: cannot resolve the calling realm (call it as URL.createObjectURL)")
    })
}

/// `(blob context, handle)` off a `Blob`/`File` instance's hidden slots,
/// or `None` for anything else.
///
/// Mirrors [`bindings_blob`]'s private `blob_identity_of` — see the module
/// docs' "Missing seam" section for the one-line promotion that removes
/// this copy.
fn blob_identity_of(heap: &Heap, v: Value) -> Option<(ContextId, u32)> {
    let Value::Object(obj) = v else {
        return None;
    };
    let ctx = read_hidden_int(heap, obj, BLOB_CTX_KEY)?;
    let handle = read_hidden_int(heap, obj, BLOB_ID_KEY)?;
    Some((ContextId(ctx as u32), handle as u32))
}

/// The blob's `type` leg, when it is worth carrying: a non-empty string
/// no longer than [`MAX_CONTENT_TYPE_BYTES`]. Read from the instance's
/// hidden slot rather than re-derived, so a doctored `type` getter cannot
/// lie to a future consumer (the `fetch_body_bytes_of` discipline).
fn blob_content_type_of(heap: &Heap, v: Value) -> Option<String> {
    let Value::Object(obj) = v else {
        return None;
    };
    let Property { value, .. } = heap.get_property(obj, Wtf8::from_str(BLOB_TYPE_KEY))?;
    let Value::Str(s) = value else {
        return None;
    };
    let ty = s.as_wtf8().to_string();
    if ty.is_empty() || ty.len() > MAX_CONTENT_TYPE_BYTES {
        None
    } else {
        Some(ty)
    }
}

/// A hidden int property, `None` when absent or non-int.
fn read_hidden_int(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<i32> {
    match heap.get_property(obj, Wtf8::from_str(key))? {
        Property {
            value: Value::Int(i),
            ..
        } => Some(i),
        _ => None,
    }
}

/// Mint a canonical v4 UUID string (36 chars, hyphens after byte groups
/// 4/2/2/2, version nibble `4`, variant bits `10`) from OS entropy.
///
/// The same shape `crypto.randomUUID` produces, drawn from the same
/// `bowser_net::crypto::fill_random` source — a blob URL is not a secret,
/// but it must be unpredictable enough that one document cannot guess
/// another's (the spec's reasoning for UUID-over-counter).
fn mint_uuid() -> Result<String, NativeError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; 16];
    bowser_net::crypto::fill_random(&mut bytes)
        .map_err(|e| err_type(format!("URL.createObjectURL: no entropy source: {e}")))?;
    let mut s = String::with_capacity(36);
    for (i, byte) in bytes.iter().enumerate() {
        let byte = match i {
            6 => (byte & 0x0F) | 0x40,
            8 => (byte & 0x3F) | 0x80,
            _ => *byte,
        };
        s.push(HEX[(byte >> 4) as usize] as char);
        s.push(HEX[(byte & 0x0F) as usize] as char);
        if matches!(i, 3 | 5 | 7 | 9) {
            s.push('-');
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{CTX_KEY, remove_context};
    use crate::bindings_blob::{attach_blob_payload, install_blob, remove_blob_context};
    use crate::value::ObjectKind;
    use crate::vm::Vm;
    use std::rc::Rc;

    /// A bare-heap fixture: no `Vm`, no `install_page_web_apis`. The two
    /// natives only need the heap, a `URL` constructor to hang them on,
    /// and the blob identity slots.
    ///
    /// `WebApis` is deliberately *not* registered here, so
    /// [`install_object_url`] bakes the opaque origin `"null"` — the same
    /// origin Chrome reports for a `file:`/`about:blank` document. That
    /// keeps the minted URL shape checkable without a full page install;
    /// [`page_urls_carry_the_document_origin`] covers the real-origin
    /// path.
    struct Fx {
        heap: Heap,
        url_ctor: Gc<Object>,
        ctx: u32,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_object_url_context(ContextId(self.ctx));
            remove_blob_context(ContextId(self.ctx));
        }
    }

    struct NoopInvoker;

    impl crate::bindings::JsInvoker for NoopInvoker {
        fn call(
            &self,
            _heap: &mut Heap,
            _func: Value,
            _this: Value,
            _args: &[Value],
        ) -> Result<Value, crate::bindings::InvokeError> {
            Ok(Value::Undefined)
        }
    }

    /// The stub `URL`'s own call behaviour is irrelevant here; it only has
    /// to be a function object so the global looks like a realm with a
    /// `URL` static namespace.
    fn n_stub(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
        Ok(Value::Undefined)
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = 4242u32;
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx as i32)))
            .unwrap();
        let url_ctor = heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(n_stub)))
            .unwrap();
        heap.define_property_str(global, "URL", Property::data(Value::Object(url_ctor)))
            .unwrap();
        install_blob(
            &mut heap,
            global,
            ContextId(ctx),
            Rc::new(crate::event_loop::EventLoop::new()),
            Rc::new(RefCell::new(NoopInvoker)),
        )
        .unwrap();
        install_object_url(&mut heap, global, ContextId(ctx)).unwrap();
        Fx {
            heap,
            url_ctor,
            ctx,
        }
    }

    /// A `Blob`-branded object carrying the engine-written identity slots,
    /// built through the same seam `File` uses
    /// ([`attach_blob_payload`]) rather than by hand.
    ///
    /// The value is protected for the rest of the test: a Rust-local
    /// handle is not a GC root, and these tests allocate.
    fn make_blob(fx: &mut Fx, bytes: &[u8], ty: &str) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap.protect(Value::Object(obj));
        attach_blob_payload(&mut fx.heap, ContextId(fx.ctx), obj, bytes, ty)
            .expect("attach blob payload");
        Value::Object(obj)
    }

    fn get_method(fx: &mut Fx, name: &str) -> Value {
        fx.heap
            .get_property(fx.url_ctor, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    /// Call one of the installed statics with `URL` as the receiver (the
    /// page-shaped call), returning its result.
    fn call_ok(fx: &mut Fx, name: &str, args: &[Value]) -> Value {
        let f = get_method(fx, name);
        crate::builtin_object_array::call_function(
            &mut fx.heap,
            f,
            Value::Object(fx.url_ctor),
            args,
        )
        .unwrap_or_else(|e| panic!("{name} failed: {e:?}"))
    }

    /// Call and expect a `TypeError`-class failure; returns the message.
    fn call_err(fx: &mut Fx, name: &str, args: &[Value]) -> String {
        let f = get_method(fx, name);
        match crate::builtin_object_array::call_function(
            &mut fx.heap,
            f,
            Value::Object(fx.url_ctor),
            args,
        ) {
            Ok(v) => panic!("{name} unexpectedly succeeded: {v:?}"),
            Err(NativeError::OutOfMemory) => panic!("{name} ran out of memory"),
            Err(e) => format!("{e:?}"),
        }
    }

    fn str_of(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected a string, got {other:?}"),
        }
    }

    /// `blob:<origin>/<uuid>` with the canonical v4 shape: 36-character
    /// hyphenated body, version nibble `4`, variant in `[89ab]`.
    fn assert_object_url_shape(fx: &Fx, url: &str) {
        assert!(url.starts_with("blob:null/"), "unexpected prefix: {url}");
        let body = &url["blob:null/".len()..];
        assert_eq!(body.len(), 36, "uuid length in {url}");
        let groups: Vec<&str> = body.split('-').collect();
        assert_eq!(
            groups.iter().map(|g| g.len()).collect::<Vec<_>>(),
            vec![8, 4, 4, 4, 12],
            "uuid grouping in {url}"
        );
        assert_eq!(groups[2].as_bytes()[0], b'4', "version nibble in {url}");
        assert!(
            matches!(groups[3].as_bytes()[0], b'8' | b'9' | b'a' | b'b'),
            "variant nibble in {url}"
        );
        assert!(
            body.chars().all(|c| c == '-' || c.is_ascii_hexdigit()),
            "non-hex character in {url}"
        );
        assert_eq!(object_url_count(ContextId(fx.ctx)), 1);
    }

    // -- minting ---------------------------------------------------------

    #[test]
    fn create_mints_a_blob_url_for_a_real_blob() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "text/plain");
        let url = str_of(call_ok(&mut fx, "createObjectURL", &[blob]));
        assert_object_url_shape(&fx, &url);
        let resolved = resolve_object_url(ContextId(fx.ctx), &url).expect("registered");
        assert_eq!(resolved.0, ContextId(fx.ctx));
        assert_eq!(resolved.2.as_deref(), Some("text/plain"));
    }

    #[test]
    fn each_call_mints_a_distinct_url_for_the_same_blob() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "");
        let a = str_of(call_ok(&mut fx, "createObjectURL", &[blob]));
        let b = str_of(call_ok(&mut fx, "createObjectURL", &[blob]));
        assert_ne!(a, b, "the spec mints one UUID per call");
        assert_eq!(object_url_count(ContextId(fx.ctx)), 2);
        // Both resolve to the same blob identity (same handle).
        let ra = resolve_object_url(ContextId(fx.ctx), &a).expect("a");
        let rb = resolve_object_url(ContextId(fx.ctx), &b).expect("b");
        assert_eq!(ra.1, rb.1, "same blob handle behind both URLs");
        // An empty type is stored as `None`, not `Some("")`.
        assert_eq!(ra.2, None);
    }

    #[test]
    fn arities_are_one() {
        let mut fx = setup();
        for name in ["createObjectURL", "revokeObjectURL"] {
            let f = get_method(&mut fx, name);
            let Value::Object(o) = f else {
                panic!("{name} is not a function object");
            };
            let len = fx
                .heap
                .get_property(o, Wtf8::from_str("length"))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined);
            assert_eq!(len, Value::Int(1), "{name}.length");
            // `Function.length` is non-writable, matching browsers.
            let prop = fx.heap.get_property(o, Wtf8::from_str("length")).unwrap();
            assert!(!prop.writable, "{name}.length must be non-writable");
        }
    }

    #[test]
    fn create_rejects_a_non_blob_with_a_type_error() {
        let mut fx = setup();
        // A plain object, a string, a number, `null`, and `undefined` are
        // all outside both overloads (`Blob` and the unimplemented
        // `MediaSource`).
        let orphan = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        for (label, arg) in [
            ("plain object", Value::Object(orphan)),
            ("string", Value::Str(fx.heap.alloc_str("x").unwrap())),
            ("number", Value::Int(1)),
            ("null", Value::Null),
            ("undefined", Value::Undefined),
        ] {
            let msg = call_err(&mut fx, "createObjectURL", &[arg]);
            assert!(msg.contains("Blob"), "{label}: unexpected message {msg}");
        }
        assert_eq!(object_url_count(ContextId(fx.ctx)), 0);
    }

    #[test]
    fn create_without_an_argument_is_a_type_error() {
        let mut fx = setup();
        let msg = call_err(&mut fx, "createObjectURL", &[]);
        assert!(msg.contains("1 argument required"), "{msg}");
    }

    // -- revocation ------------------------------------------------------

    #[test]
    fn revoke_drops_the_registration() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "");
        let url_value = call_ok(&mut fx, "createObjectURL", &[blob]);
        let url = str_of(url_value);
        assert!(resolve_object_url(ContextId(fx.ctx), &url).is_some());

        let ret = call_ok(&mut fx, "revokeObjectURL", &[url_value]);
        assert_eq!(ret, Value::Undefined, "revoke returns undefined");
        assert!(
            resolve_object_url(ContextId(fx.ctx), &url).is_none(),
            "the entry must be gone after revoke"
        );
        assert_eq!(object_url_count(ContextId(fx.ctx)), 0);

        // Revoking again is a silent no-op, not an error.
        let ret = call_ok(&mut fx, "revokeObjectURL", &[url_value]);
        assert_eq!(ret, Value::Undefined);
    }

    #[test]
    fn revoke_is_lenient_about_unknown_strings() {
        let mut fx = setup();
        for (label, text) in [
            (
                "a blob URL never minted",
                "blob:null/00000000-0000-4000-8000-000000000000",
            ),
            ("an http URL", "http://example.com/x"),
            ("the string undefined", "undefined"),
            ("an empty string", ""),
        ] {
            let arg = Value::Str(fx.heap.alloc_str(text).unwrap());
            let ret = call_ok(&mut fx, "revokeObjectURL", &[arg]);
            assert_eq!(ret, Value::Undefined, "{label} must be a no-op");
        }
        // `undefined` stringifies to "undefined" and is likewise a no-op.
        let ret = call_ok(&mut fx, "revokeObjectURL", &[Value::Undefined]);
        assert_eq!(ret, Value::Undefined);
        let ret = call_ok(&mut fx, "revokeObjectURL", &[Value::Null]);
        assert_eq!(ret, Value::Undefined);
        // `revokeObjectURL` without an argument is the one hard error.
        let msg = call_err(&mut fx, "revokeObjectURL", &[]);
        assert!(msg.contains("1 argument required"), "{msg}");
    }

    #[test]
    fn revoke_does_not_touch_a_sibling_registration() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "");
        let first = str_of(call_ok(&mut fx, "createObjectURL", &[blob]));
        let second = str_of(call_ok(&mut fx, "createObjectURL", &[blob]));
        let second_arg = Value::Str(fx.heap.alloc_str(&second).unwrap());
        call_ok(&mut fx, "revokeObjectURL", &[second_arg]);
        assert!(
            resolve_object_url(ContextId(fx.ctx), &first).is_some(),
            "revoking one URL must not revoke the other"
        );
        assert!(resolve_object_url(ContextId(fx.ctx), &second).is_none());
        assert_eq!(object_url_count(ContextId(fx.ctx)), 1);
    }

    // -- caps, realm resolution, teardown --------------------------------

    #[test]
    fn the_cap_stops_runaway_minting() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"a", "");
        for _ in 0..MAX_OBJECT_URLS_PER_CTX {
            call_ok(&mut fx, "createObjectURL", &[blob]);
        }
        assert_eq!(object_url_count(ContextId(fx.ctx)), MAX_OBJECT_URLS_PER_CTX);
        // The 1025th mint throws, and throws *before* mutating the table.
        let msg = call_err(&mut fx, "createObjectURL", &[blob]);
        assert!(msg.contains("cap"), "{msg}");
        assert_eq!(object_url_count(ContextId(fx.ctx)), MAX_OBJECT_URLS_PER_CTX);
    }

    #[test]
    fn a_bare_call_mints_through_the_sole_context() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "");
        // No receiver at all: the module falls back to the one installed
        // context instead of throwing.
        let f = get_method(&mut fx, "createObjectURL");
        let url = str_of(
            crate::builtin_object_array::call_function(&mut fx.heap, f, Value::Undefined, &[blob])
                .expect("bare call works with exactly one context"),
        );
        assert_object_url_shape(&fx, &url);
    }

    #[test]
    fn teardown_forgets_the_registry_and_fails_closed() {
        let mut fx = setup();
        let blob = make_blob(&mut fx, b"abc", "");
        let url_value = call_ok(&mut fx, "createObjectURL", &[blob]);
        let url = str_of(url_value);
        remove_object_url_context(ContextId(fx.ctx));
        assert_eq!(object_url_count(ContextId(fx.ctx)), 0);
        assert!(resolve_object_url(ContextId(fx.ctx), &url).is_none());
        // The natives now report the context as gone rather than minting
        // into a table nobody will ever tear down again.
        let msg = call_err(&mut fx, "createObjectURL", &[blob]);
        assert!(msg.contains("context is gone"), "{msg}");
        // Teardown is idempotent.
        remove_object_url_context(ContextId(fx.ctx));
    }

    // -- the production realm -------------------------------------------

    /// The production fixture: a real `Vm` with `install_page_web_apis`,
    /// so this module patches the *engine's* `URL` (with its real origin)
    /// instead of the stub the bare fixture builds. The document `Rc` is
    /// kept alive because the registry holds only a weak handle.
    struct PageFx {
        vm: Vm,
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    impl Drop for PageFx {
        fn drop(&mut self) {
            remove_object_url_context(self.ctx);
            remove_context(self.ctx);
        }
    }

    fn page_setup() -> PageFx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("https://example.com/app/index.html", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install page APIs"),
        );
        // The orchestrator's wiring lives outside this module; the tests
        // drive the install directly on the production heap, the same way
        // the sibling islands' fixtures do.
        let Value::Object(global) = vm.eval("globalThis").expect("globalThis") else {
            panic!("globalThis is not an object");
        };
        install_object_url(vm.heap_mut(), global, ctx).expect("install object URL");
        PageFx { vm, doc, ctx }
    }

    fn eval_str(fx: &mut PageFx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_string(),
            other => panic!("expected a string from {src:?}, got {other:?}"),
        }
    }

    #[test]
    fn page_urls_carry_the_document_origin() {
        let mut fx = page_setup();
        let url = eval_str(
            &mut fx,
            "URL.createObjectURL(new Blob(['abc'], {type: 'text/plain'}))",
        );
        assert!(
            url.starts_with("blob:https://example.com/"),
            "expected the document origin, got {url}"
        );
        let body = &url["blob:https://example.com/".len()..];
        assert_eq!(body.len(), 36, "uuid length in {url}");
        assert_eq!(
            resolve_object_url(fx.ctx, &url)
                .and_then(|r| r.2)
                .as_deref(),
            Some("text/plain")
        );
    }

    #[test]
    fn page_accepts_a_file_and_parseable_url_round_trip() {
        let mut fx = page_setup();
        // A minted URL must parse back through the realm's own `URL`.
        // Chrome decomposes `blob:https://example.com/<uuid>` as
        // `protocol "blob:"`, `pathname "https://example.com/<uuid>"`
        // (four `/`-separated pieces) and `origin "https://example.com"`.
        // `bowser_url` agrees on protocol and pathname but reports the
        // *opaque* origin for every `blob:` URL; that divergence is the
        // URL crate's and is out of scope here (pinned so it cannot drift
        // silently).
        let s = eval_str(
            &mut fx,
            "var u = URL.createObjectURL(new File(['xy'], 'a.txt', {type: 'text/plain'})); \
             var p = new URL(u); \
             [p.protocol, p.origin, p.pathname.split('/').length, u === URL.createObjectURL(new Blob(['z']))].join('|')",
        );
        assert_eq!(s, "blob:|null|4|false");
        assert_eq!(object_url_count(fx.ctx), 2);
        // A `File` is a `Blob`: its `type` reaches the entry.
        let url = eval_str(
            &mut fx,
            "URL.createObjectURL(new File([''], 'x.bin', {type: 'application/octet-stream'}))",
        );
        assert_eq!(
            resolve_object_url(fx.ctx, &url)
                .and_then(|r| r.2)
                .as_deref(),
            Some("application/octet-stream")
        );
    }

    #[test]
    fn page_revoke_round_trip_and_error_surface() {
        let mut fx = page_setup();
        let s = eval_str(
            &mut fx,
            "var u = URL.createObjectURL(new Blob(['abc'])); \
             URL.revokeObjectURL(u); \
             var errs = []; \
             for (const f of [() => URL.createObjectURL(), \
                              () => URL.createObjectURL({}), \
                              () => URL.revokeObjectURL()]) { \
               try { f(); errs.push('none'); } catch (e) { errs.push(e instanceof TypeError ? 'TypeError' : 'other'); } \
             } \
             [typeof URL.createObjectURL, URL.createObjectURL.length, URL.revokeObjectURL.length, \
              errs.join(','), typeof URL.revokeObjectURL(u)].join('|')",
        );
        assert_eq!(s, "function|1|1|TypeError,TypeError,TypeError|undefined");
        assert_eq!(object_url_count(fx.ctx), 0);
    }
}
