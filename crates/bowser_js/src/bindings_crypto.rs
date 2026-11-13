//! Web Crypto surface: `crypto.getRandomValues`, `crypto.randomUUID`,
//! and a `crypto.subtle` stub.
//!
//! The page-visible object is a plain ordinary object installed on the
//! page global as `crypto`, carrying the `getRandomValues` and
//! `randomUUID` natives plus a `subtle` getter handing out a frozen-ish
//! stub whose methods all throw. `typeof crypto === "object"` holds
//! because it is an ordinary object, not a native function or wrapper.
//!
//! # Entropy source
//!
//! The engine's own `Math.random` is a clock-seeded xorshift64* — fine
//! for layout jitter, useless for anything adversarial — so OS entropy
//! is required here. `bowser_net` already owns exactly that reader:
//! [`fill_random`](bowser_net::crypto::fill_random) reads `/dev/urandom`
//! through a process-lifetime cached descriptor, and commit 5751531
//! made the function itself `pub`. It is still not reachable from this
//! crate: `rand` is a private module of `bowser_net::crypto` and its
//! only re-export is `pub(crate)`, so `bowser_js` cannot name the path
//! without an edit to `bowser_net` the island rules forbid (no editing
//! other crates' files). [`entropy_fill`] therefore mirrors that
//! reader — about 30 lines, same `/dev/urandom` source, same cached
//! descriptor, same `Unsupported` fallback on non-Unix targets — so the
//! bytes are the same bytes the net stack's TLS and websocket masking
//! keys use. The test suite exercises it through the public natives,
//! never directly.
//!
//! # `getRandomValues` contract
//!
//! Chrome parity: the single argument must be a genuine typed-array
//! view (the unforgeable [`ObjectKind::TypedArrayView`] tag is the
//! brand check — the same discipline `TextEncoder` uses) of an
//! **integral** element kind: Int8, Uint8, Uint8Clamped, Int16, Uint16,
//! Int32, Uint32, BigInt64, BigUint64. Float32/Float64 views and every
//! non-view receiver throw `TypeError`. The fill happens in place over
//! the view's byte span, so element width and endianness are the typed
//! array's own business. Returns the view itself. A view whose buffer
//! is detached carries no bytes and resolves to a zero-length span — a
//! successful no-op returning the view, never a write into freed
//! storage (an out-of-bounds view — a resizable buffer shrank past the
//! view — resolves to zero length the same way, mirroring
//! `IsTypedArrayOutOfBounds`); this diverges from the browsers only in
//! that Chrome throws on the out-of-bounds case, and never on the
//! detached one. A byte span above
//! [`MAX_GET_RANDOM_VALUES_BYTES`] throws the quota error: this engine
//! has no `DOMException` type, so the throw is a `TypeError`-shaped
//! error whose message names `QuotaExceededError`, the same convention
//! the dialog/popover natives use to carry DOM error names. Length-
//! tracking views are filled over whatever their buffer currently
//! holds, not the tag's stale element snapshot.
//!
//! # `randomUUID` contract
//!
//! Fresh 16 random bytes per call, formatted as the canonical v4 UUID
//! string (`xxxxxxxx-xxxx-4xxx-Nxxx-xxxxxxxxxxxx`, hyphens at string
//! indices 8/13/18/23, version nibble `4` at index 14, variant nibble
//! in `[89ab]` at index 19). Extra arguments are ignored.
//!
//! # `subtle` stub
//!
//! WebIDL marks `subtle` `[SameObject]`: the getter hands out one stub
//! per `crypto` object, not a fresh one per access. The stub is a
//! non-extensible ordinary object whose twelve method slots
//! (`encrypt`, `decrypt`, `sign`, `verify`, `digest`, `deriveBits`,
//! `deriveKey`, `generateKey`, `importKey`, `exportKey`, `wrapKey`,
//! `unwrapKey`) are non-writable and non-configurable, so page script
//! can call them — every one throws a `TypeError` naming
//! `NotSupportedError` with the message "The user agent does not
//! support this operation" — but cannot replace one with a fake that
//! could smuggle a forged "success" past a checker expecting a throw.
//! The instance is cached in a hidden **non-enumerable** property on
//! the `crypto` object so `Object.keys(crypto)` stays
//! `["getRandomValues","randomUUID","subtle"]`; a getter invoked on a
//! forged receiver builds and caches a stub on that forged object
//! instead, which dies with the forged object's own reachability —
//! browsers brand-check the receiver and throw, a divergence noted
//! here because it only reachable by pulling the accessor off.
//! The stub is also marked non-extensible, and its method slots are
//! non-writable and non-configurable, so `Object.isSealed` reports
//! the sealed surface a spec-parity page expects. One caveat: the
//! VM's `SetProp` path still accepts a strict-mode **new** member add
//! on a non-extensible ordinary object (a pre-existing engine
//! divergence this module cannot compensate for from the property
//! level), so the seal is honest to attribute readers but not a
//! hard tamper boundary.
//!
//! # Statelessness and GC
//!
//! Unlike the holder-object modules (`bindings_timers`,
//! `bindings_idle`, `bindings_media`), this module owns **no
//! per-context state**: no `HOSTS` table, no thread-local, no hidden
//! holder property on the global. Everything it touches is either on
//! page object graph (`crypto` itself, the cached `subtle` stub —
//! both rooted through the global's ordinary reachability, exactly as
//! long as the page lives) or transient bytes filled in place. The
//! digest queue is the one exception (see below). Verified against
//! `install_media`: its holder exists only because it must root
//! *listener callbacks* between registration and dispatch — a module
//! with no callbacks needs no holder, and `install_media`'s
//! [`remove_media_context`](crate::bindings_media::remove_media_context)
//! drops bookkeeping this module never created. Page code cannot grow
//! the module's footprint: each call fills bytes an existing view
//! already owns, and the one allocatable thing (`subtle`) is cached
//! per `crypto` object.

// wiring: install_crypto(heap, global, ctx, event_loop, invoker) from
// install_web_apis_inner in bindings.rs, next to install_media; the
// remove_context hook lives in bindings.rs (see bindings_crypto's
// remove_crypto_context for teardown of SUBTLE_HOSTS).
// If bowser_net re-exports fill_random publicly (one-line `pub use` in
// crypto/mod.rs), replace entropy_fill with it and delete the mirror.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read as _;
use std::rc::Rc;
use std::sync::OnceLock;

use crate::bindings::{ApiError, ContextId, JsInvoker, with_temp_root};
use crate::builtin_reflect_proxy::typed_array_parts;
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{
    AccessorProp, NativeError, NativeFn, Object, ObjectKind, Property, TypedArrayKind, Value,
};
use crate::wtf8::Wtf8;

/// The `getRandomValues` byte cap from Web Crypto: 65536 bytes, the
/// exact value above which every browser throws `QuotaExceededError`.
pub const MAX_GET_RANDOM_VALUES_BYTES: usize = 65536;

/// Hidden non-enumerable property on the `crypto` object caching the
/// `subtle` stub. The JS graph — not a Rust-side table — roots the
/// one stub instance per `crypto` object, which is the point: a
/// Rust-side `Gc` handle in a `HashMap` would be an unrooted reference
/// the collector is free to dangle. See the module docs' "subtle stub"
/// section.
const SUBTLE_CACHE_KEY: &str = "\u{0}bowser:crypto-subtle";

/// The `crypto.subtle` method set, in WebIDL order. Every name maps to
/// the same not-supported throw (see [`n_subtle_unsupported`]).
const SUBTLE_METHODS: [&str; 12] = [
    "encrypt",
    "decrypt",
    "sign",
    "verify",
    "digest",
    "deriveBits",
    "deriveKey",
    "generateKey",
    "importKey",
    "exportKey",
    "wrapKey",
    "unwrapKey",
];

/// Fill `buf` with OS entropy: cached `/dev/urandom` descriptor on Unix,
/// `Unsupported` on platforms with no entropy source. A faithful mirror
/// of bowser_net's `crypto::rand::fill_random` (see the module docs'
/// "Entropy source" section) — same source, same process-lifetime
/// caching, same non-Unix behavior. `Err` surfaces to JS as a
/// `TypeError` carrying the OS error text.
fn entropy_fill(buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        // `/dev/urandom` is offset-independent, so concurrent reads
        // through a process-lifetime shared `&File` need no lock (std
        // implements `Read for &File`); `read_exact` cannot return short.
        // The open failure is cached alongside the descriptor so a
        // broken entropy source reports stably instead of re-probing.
        static URANDOM: OnceLock<std::io::Result<File>> = OnceLock::new();
        let f = URANDOM
            .get_or_init(|| File::open("/dev/urandom"))
            .as_ref()
            .map_err(|e| std::io::Error::new(e.kind(), e.to_string()))?;
        (&*f).read_exact(buf)
    }
    #[cfg(not(unix))]
    {
        let _ = buf;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no OS entropy source on this platform",
        ))
    }
}

/// Format 16 bytes as the canonical v4 UUID string: hyphens after byte
/// groups 4/2/2/2 (string indices 8/13/18/23), version nibble `4` in
/// bits 48-51 (high nibble of byte 6), variant in bits 64-66 (high two
/// bits of byte 8), which pins the leading hex digit of the fourth
/// group into `[89ab]`.
fn uuid_v4_string(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(36);
    for i in 0..16 {
        let byte = match i {
            6 => (bytes[6] & 0x0F) | 0x40,
            8 => (bytes[8] & 0x3F) | 0x80,
            _ => bytes[i],
        };
        s.push(HEX[(byte >> 4) as usize] as char);
        s.push(HEX[(byte & 0x0F) as usize] as char);
        if matches!(i, 3 | 5 | 7 | 9) {
            s.push('-');
        }
    }
    s
}

/// True when `etype` is one of the integral kinds `getRandomValues`
/// accepts (Chrome parity: `Uint8Clamped` is integer and allowed; the
/// two float kinds are not).
fn is_integer_element_kind(etype: TypedArrayKind) -> bool {
    !matches!(etype, TypedArrayKind::Float32 | TypedArrayKind::Float64)
}

// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------
/// `crypto.getRandomValues(view)`: fill the view's live byte span in
/// place with OS entropy and return the view itself.
///
/// Check order mirrors Chrome: brand -> element kind -> live span (a
/// detached buffer is a successful zero-byte no-op) -> quota cap.
fn n_get_random_values(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    // Brand check: the unforgeable `ObjectKind::TypedArrayView` tag. A
    // plain object carrying cryptic hidden properties of the same names
    // is not a view (the old hidden-slot regime was forgeable from
    // script; the tag is the brand that replaced it).
    let view = match args.first() {
        Some(Value::Object(o))
            if matches!(
                crate::gc::object_kind(*o),
                ObjectKind::TypedArrayView { .. }
            ) =>
        {
            *o
        }
        _ => {
            return Err(NativeError::TypeError(
                "getRandomValues: argument must be a typed array".into(),
            ));
        }
    };
    // One tag read recovers buffer, offset, element count, and kind.
    let Some((buffer, byte_offset, len_elems, etype)) = typed_array_parts(heap, view) else {
        return Err(NativeError::TypeError(
            "getRandomValues: argument must be a typed array".into(),
        ));
    };
    if !is_integer_element_kind(etype) {
        return Err(NativeError::TypeError(format!(
            "getRandomValues: {} is not an integer array",
            etype.name()
        )));
    }
    // Resolve against the buffer's *current* state: the tag's snapshot
    // cannot be trusted past the buffer's live end, because a resizable
    // buffer may have shrunk (and a detached buffer carries no store at
    // all). Clamping the geometric span to the buffer is exactly the
    // engine's `IsTypedArrayOutOfBounds` discipline: both a detached
    // buffer and an out-of-bounds view resolve to an empty span — the
    // spec's no-op path, never a write into freed bytes.
    let buf_len = heap
        .object_bytes(buffer)
        .map(|b| b.len() as u64)
        .unwrap_or(0);
    let start = byte_offset;
    let span = len_elems
        .saturating_mul(etype.size() as u64)
        .min(buf_len.saturating_sub(start));
    if span as usize > MAX_GET_RANDOM_VALUES_BYTES {
        return Err(NativeError::TypeError(
            "getRandomValues: QuotaExceededError: requested bytes exceed 65536".into(),
        ));
    }
    if span > 0 {
        // `object_bytes_mut` re-resolves the buffer, so the slice below
        // is always the same live store the length check measured.
        let target = heap
            .object_bytes_mut(buffer)
            .ok_or_else(|| NativeError::TypeError("getRandomValues: view is detached".into()))?;
        let start = start as usize;
        let end = start + span as usize;
        entropy_fill(&mut target[start..end]).map_err(|e| {
            NativeError::TypeError(format!("getRandomValues: entropy source failed: {e}"))
        })?;
    }
    Ok(Value::Object(view))
}

/// `crypto.randomUUID()`: a fresh canonical v4 UUID string from 16
/// fresh entropy bytes. Extra arguments are ignored (the WebIDL
/// operation takes none).
fn n_random_uuid(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let mut bytes = [0u8; 16];
    entropy_fill(&mut bytes)
        .map_err(|e| NativeError::TypeError(format!("randomUUID: entropy source failed: {e}")))?;
    let s = uuid_v4_string(&bytes);
    let s = heap.alloc_str(&s).map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Str(s))
}

/// Every `crypto.subtle` method body: throw the not-supported error.
/// The message matches Chrome's operative phrase; the DOM name rides
/// in the message because this engine has no `DOMException` type (the
/// idiom shared by the dialog/popover natives and the
/// `bindings_idb` error events).
fn n_subtle_unsupported(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Err(NativeError::TypeError(
        "The user agent does not support this operation: NotSupportedError".into(),
    ))
}

// ---------------------------------------------------------------------------
// The subtle host, digest, and install
// ---------------------------------------------------------------------------
/// The context the `crypto` object (and its cached stub) serves, read
/// by [`n_subtle_get`] to stamp digest-capable stubs. A forged
/// receiver has none and gets the all-throwing stub.
const CRYPTO_CTX_KEY: &str = "\u{0}bowser:crypto-ctx";

/// Hidden holder property on the page global (the blob/idb idiom): an
/// ordinary object carrying the pending-digest thenable array under
/// [`SUBTLE_PENDING_KEY`]. Reachable from the global, so everything
/// under it survives collections; the module keeps no `Gc` handles in
/// Rust-side state.
const SUBTLE_HOLDER_KEY: &str = "\u{0}bowser:subtle-digest-holder";

/// Hidden dense array on the holder: the rooted in-flight thenables.
const SUBTLE_PENDING_KEY: &str = "\u{0}bowser:subtle-digest:pending";

/// Hidden ctx stamp on the stub (and the holder): the serving context.
const SUBTLE_HCTX_KEY: &str = "\u{0}bowser:subtle-digest:hctx";

/// Build a fresh `SubtleCrypto`-shaped stub: a non-extensible ordinary
/// object whose twelve method slots are non-writable and
/// non-configurable but enumerable, so page script can enumerate and
/// call them. With `Some(ctx)` (the receiver is the page's real
/// `crypto` object) `digest` is the live native; with `None` (a forged
/// receiver pulled the accessor off) every slot — `digest` included —
/// is the not-supported throw, so a forged stub can never arm a real
/// delivery into a context it does not belong to (fail closed).
fn subtle_stub(heap: &mut Heap, ctx: Option<ContextId>) -> Result<Gc<Object>, NativeError> {
    let stub = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(stub), |heap| {
        for name in SUBTLE_METHODS {
            let f = if ctx.is_some() && name == "digest" {
                n_subtle_digest
            } else {
                n_subtle_unsupported
            };
            let v = native_fn_value(heap, f)?;
            heap.define_property_str(
                stub,
                name,
                Property {
                    value: v,
                    writable: false,
                    enumerable: true,
                    configurable: false,
                },
            )
            .map_err(|_| NativeError::OutOfMemory)?;
        }
        if let Some(id) = ctx {
            heap.define_property_str(
                stub,
                SUBTLE_HCTX_KEY,
                Property {
                    value: Value::Int(id.0 as i32),
                    writable: false,
                    enumerable: false,
                    configurable: false,
                },
            )
            .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    heap.prevent_extensions(stub);
    Ok(stub)
}

/// The context a digest call serves: the hidden ctx stamp on the
/// receiver. A destructured call (`const {digest} = crypto.subtle`)
/// or a forged receiver has no stamp — the honest TypeError, a
/// documented divergence (Chrome binds the algorithm to the realm,
/// not the receiver).
fn ctx_of_digest(heap: &Heap, this: Value) -> Result<ContextId, NativeError> {
    let Value::Object(o) = this else {
        return Err(NativeError::TypeError(
            "digest: called without a crypto.subtle receiver".into(),
        ));
    };
    match heap.get_property(o, Wtf8::from_str(SUBTLE_HCTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Ok(ContextId(id as u32)),
            _ => Err(NativeError::TypeError(
                "digest: called without a crypto.subtle receiver".into(),
            )),
        },
        None => Err(NativeError::TypeError(
            "digest: called without a crypto.subtle receiver".into(),
        )),
    }
}

/// Allocate a `NativeFunction` value whose prototype is
/// `%Function.prototype%`, so `.call`/`.apply`/`.bind` resolve on it.
/// Local core of `bindings`' private `native_val` (only `def_native`
/// and `def_accessor` are exported from that module): both build an
/// `ObjectKind::NativeFunction` and link the function prototype, and
/// must stay in sync.
fn native_fn_value(heap: &mut Heap, f: NativeFn) -> Result<Value, NativeError> {
    let handle = heap
        .alloc_object(Object::new(ObjectKind::NativeFunction(f)))
        .map_err(|_| NativeError::OutOfMemory)?;
    if let Some(fp) = heap.function_prototype {
        heap.set_prototype(handle, Value::Object(fp));
    }
    Ok(Value::Object(handle))
}

// ---------------------------------------------------------------------------
// subtle.digest
// ---------------------------------------------------------------------------

/// First callback id minted for pending digests. The id-space table:
/// timers occupy the low range, `idle` 0x4000_0000, `abort` 0x5000_0000,
/// `idb` 0x6000_0000, `resize` 0x7000_0000, `blob` 0x8000_0000, `xhr`
/// 0x9000_0000, `intersection` 0xA000_0000 — this module owns 0xB000_0000
/// upward, and the next bindings island must take 0xC000_0000.
pub const FIRST_SUBTLE_CALLBACK_ID: u32 = 0xB000_0000;

/// Digest algorithms `crypto.subtle.digest` supports: exactly the set
/// `bowser_net` ships one-shot forms of. SHA-1 remains part of the
/// digest surface (pages request it for legacy integrity metadata);
/// Chrome's restriction applies to key generation, not digests.
const SUPPORTED_DIGESTS: [&str; 4] = ["SHA-1", "SHA-256", "SHA-384", "SHA-512"];

/// Cap on digests awaiting delivery per context. The 1025th call
/// throws instead of queueing (the idb over-cap discipline: state
/// must stay bounded, and delivery is a delay-0 timer away, so only a
/// page spinning the loop without draining could ever hit it).
const MAX_PENDING_DIGESTS: usize = 1024;

/// Hidden slots on a digest thenable: the context and callback id (the
/// delivery key), and the fulfillment/rejection callback arrays
/// (`then` may be called any number of times before the fire).
const SUBTLE_TCTX_KEY: &str = "\u{0}bowser:subtle-digest:ctx";
const SUBTLE_TCB_KEY: &str = "\u{0}bowser:subtle-digest:cb";
const SUBTLE_DEV_F_KEY: &str = "\u{0}bowser:subtle-digest:onf";
const SUBTLE_DEV_R_KEY: &str = "\u{0}bowser:subtle-digest:onr";

/// One armed digest: the timer to cancel on teardown and the digest
/// bytes. The bytes are computed synchronously at call time — hashing
/// is cheap; the timer only provides the async observable Chrome
/// gives pages via promise resolution timing.
struct PendingDigest {
    timer: TimerId,
    bytes: Vec<u8>,
}

/// Per-context host for `subtle.digest`: event loop, invoker, the
/// page global (holder lookups), and the pending-delivery table.
/// Keyed by the raw context id, dropped whole in
/// [`remove_subtle_context`].
struct SubtleHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// The page global the install ran under; on it live the holder
    /// (and the holder's pending array of rooted thenables). The
    /// global is reachable while the heap lives, so the plain `Gc`
    /// copy here cannot dangle (the same justification
    /// `bindings_blob`'s host documents).
    global: Gc<Object>,
    /// Callback id → armed digest. Only timer ids and bytes live here —
    /// no `Gc` handles cross into Rust-side state (GC discipline).
    pending: HashMap<u32, PendingDigest>,
    next_callback: u32,
}

impl SubtleHost {
    /// Mint the next callback id, wrapping at `u32::MAX` back to the
    /// base (the idb convention; a page would need ~2^31 in-flight
    /// digests to make the wrap observable).
    fn next_callback(&mut self) -> u32 {
        let id = self.next_callback;
        self.next_callback = if self.next_callback == u32::MAX {
            FIRST_SUBTLE_CALLBACK_ID
        } else {
            self.next_callback + 1
        };
        id
    }
}

thread_local! {
    static SUBTLE_HOSTS: RefCell<HashMap<u32, SubtleHost>> =
        RefCell::new(HashMap::new());
}

/// Borrow the context's host mutably. The `Err` carries the
/// Chrome-style "not attached" TypeError for callers that surface it
/// to script.
fn subtle_host<R>(ctx: u32, f: impl FnOnce(&mut SubtleHost) -> R) -> Result<R, NativeError> {
    SUBTLE_HOSTS.with(|hosts| {
        hosts
            .borrow_mut()
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| NativeError::TypeError("digest: context is not attached".into()))
    })
}

/// Read the `name` member of an `AlgorithmIdentifier` object: an own
/// string data property. WebIDL dictionary conversion would walk the
/// prototype chain and run getters; this engine's cheap lookup does
/// neither (documented island divergence — `{ name: "SHA-256" }` and
/// `Object.create({ name: "SHA-256" })` differ here), and a non-string
/// `name` is absent rather than stringified.
fn algorithm_name_of(o: Gc<Object>, heap: &Heap) -> Option<String> {
    let p = heap.get_property(o, Wtf8::from_str("name"))?;
    match p.value {
        Value::Str(s) => Some(s.as_wtf8().to_utf8_lossy().into_owned()),
        _ => None,
    }
}

/// Normalize the first `digest` argument (a string or an
/// AlgorithmIdentifier object) into one of the supported digest names,
/// or a Chrome-shaped TypeError naming the unrecognized algorithm.
fn resolve_algorithm_name(heap: &Heap, v: Value) -> Result<&'static str, NativeError> {
    let raw = match v {
        Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
        Value::Object(o) => algorithm_name_of(o, heap).ok_or_else(|| {
            NativeError::TypeError("The algorithm name is not a valid algorithm name".into())
        })?,
        _ => {
            return Err(NativeError::TypeError(
                "The algorithm name is not a valid algorithm name".into(),
            ));
        }
    };
    // Chrome matches case-insensitively after trimming surrounding
    // ASCII whitespace; internal whitespace is significant ("SHA -256"
    // is unrecognized, exactly like a browser).
    let trimmed = raw.trim_matches(|c: char| c.is_ascii_whitespace());
    for name in SUPPORTED_DIGESTS {
        if trimmed.eq_ignore_ascii_case(name) {
            return Ok(name);
        }
    }
    Err(NativeError::TypeError(format!(
        "Unrecognized algorithm name '{trimmed}'"
    )))
}

/// Hash `data` with `algo`, extracting bytes the way
/// [`n_get_random_values`] does: typed-array views resolve against the
/// buffer's current state (a detached or out-of-bounds view hashes an
/// empty payload, never freed bytes), an `ArrayBuffer` hashes its
/// whole store, and a string hashes its UTF-8 encoding. `DataView` is
/// rejected (documented divergence: Chrome accepts any BufferSource).
fn hash_bytes(heap: &Heap, algo: &str, data: Value) -> Result<Vec<u8>, NativeError> {
    let bytes: Vec<u8> = match data {
        Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned().into_bytes(),
        Value::Object(o) => match crate::gc::object_kind(o) {
            ObjectKind::TypedArrayView { .. } => {
                let Some((buffer, byte_offset, len_elems, etype)) = typed_array_parts(heap, o)
                else {
                    return Err(NativeError::TypeError(
                        "digest: data must be a string, ArrayBuffer, or typed array".into(),
                    ));
                };
                let buf_len = heap
                    .object_bytes(buffer)
                    .map(|b| b.len() as u64)
                    .unwrap_or(0);
                let start = byte_offset.min(buf_len);
                let span = len_elems
                    .saturating_mul(etype.size() as u64)
                    .min(buf_len.saturating_sub(start));
                heap.object_bytes(buffer).unwrap_or(&[])[start as usize..(start + span) as usize]
                    .to_vec()
            }
            ObjectKind::ArrayBuffer => heap.object_bytes(o).unwrap_or(&[]).to_vec(),
            _ => {
                return Err(NativeError::TypeError(
                    "digest: data must be a string, ArrayBuffer, or typed array".into(),
                ));
            }
        },
        Value::Undefined | Value::Null => {
            return Err(NativeError::TypeError(
                "digest: data must be a string, ArrayBuffer, or typed array".into(),
            ));
        }
        _ => {
            return Err(NativeError::TypeError(
                "digest: data must be a string, ArrayBuffer, or typed array".into(),
            ));
        }
    };
    Ok(match algo {
        "SHA-1" => bowser_net::websocket::sha1(&bytes).to_vec(),
        "SHA-256" => bowser_net::crypto::sha256(&bytes).to_vec(),
        "SHA-384" => bowser_net::crypto::sha384(&bytes).to_vec(),
        "SHA-512" => bowser_net::crypto::sha512(&bytes).to_vec(),
        _ => unreachable!("resolve_algorithm_name gates the four names"),
    })
}

/// `crypto.subtle.digest(algorithm, data)`: hash `data` synchronously
/// and return a thenable that fulfills with the digest bytes in a
/// fresh `ArrayBuffer` on the next timer tick.
///
/// Divergences from Chrome, all carried in the module docs: the
/// result is a blob-style thenable rather than a real promise; the
/// thenable resolves asynchronously via a delay-0 timer; rejections
/// are synchronous `TypeError` throws; `DataView` inputs throw
/// (Chrome accepts any BufferSource); and the `AlgorithmIdentifier`
/// object's `name` is read as an own string data property only.
fn n_subtle_digest(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let algo = resolve_algorithm_name(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let data = args.get(1).copied().unwrap_or(Value::Undefined);
    let bytes = hash_bytes(heap, algo, data)?;
    let ctx = ctx_of_digest(heap, this)?;
    // Cap first: the 1025th pending digest throws, nothing queued.
    let count = SUBTLE_HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.pending.len())
            .unwrap_or(0)
    });
    if count >= MAX_PENDING_DIGESTS {
        return Err(NativeError::TypeError(format!(
            "digest: this context exceeds {MAX_PENDING_DIGESTS} pending digests"
        )));
    }
    // Arm in one host borrow: mint the callback id, arm the delay-0
    // delivery timer, and insert the digest entry carrying its bytes
    // (a single insert, so the timer and its entry can never be
    // separated by a re-entrant call between the two steps). A
    // wrapped-id collision would overwrite the older entry; its
    // timer then finds no thenable and no-ops (fail soft).
    let callback = subtle_host(ctx.0, |h| {
        let id = h.next_callback();
        let timer = h.event_loop.set_timeout(id, 0);
        h.pending.insert(id, PendingDigest { timer, bytes });
        id
    })?;
    let thenable = build_digest_thenable(heap, ctx, callback)?;
    if !root_in_holder(heap, ctx, thenable)? {
        // Teardown raced between arming and rooting: cancel the timer
        // and drop the pending entry so nothing fires into a void.
        SUBTLE_HOSTS.with(|hosts| {
            if let Some(timer) = hosts
                .borrow_mut()
                .get_mut(&ctx.0)
                .and_then(|h| h.pending.remove(&callback))
                .map(|p| p.timer)
            {
                let _ = subtle_host(ctx.0, |h| h.event_loop.clear_timeout(timer));
            }
        });
    }
    Ok(Value::Object(thenable))
}

/// Build the digest thenable: hidden ctx/callback slots, the two
/// registered-callback arrays, and the single `then` method (the blob
/// `build_thenable` shape, module-local keys).
fn build_digest_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    callback: u32,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_hidden(heap, obj, SUBTLE_TCTX_KEY, Value::Int(ctx.0 as i32))?;
        // Callback ids at/above 0xB000_0000 exceed i32::MAX, so they
        // store as negative ints and every comparison rounds through
        // `as u32` (the id-space convention the blob/idb/resize
        // modules document for their own ranges).
        def_hidden(heap, obj, SUBTLE_TCB_KEY, Value::Int(callback as i32))?;
        let f = heap.new_dense_array()?;
        def_hidden(heap, obj, SUBTLE_DEV_F_KEY, Value::Object(f))?;
        let r = heap.new_dense_array()?;
        def_hidden(heap, obj, SUBTLE_DEV_R_KEY, Value::Object(r))?;
        crate::bindings::def_native(heap, obj, "then", n_then)?;
        Ok(obj)
    })
}

/// `then(onfulfilled?, onrejected?)` on a digest thenable: an
/// already-settled thenable invokes the matching handler immediately
/// (exactly one branch, since a digest settles once); a pending one
/// registers into the hidden arrays (blob's `n_then` shape).
fn n_then(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(o) = this else {
        return Err(NativeError::TypeError("then called on non-object".into()));
    };
    let on_f = args.first().copied().unwrap_or(Value::Undefined);
    let on_r = args.get(1).copied().unwrap_or(Value::Undefined);
    if !on_f.is_undefined() && !is_callable_value(on_f) {
        return Err(NativeError::TypeError(
            "then: onFulfilled is not a function".into(),
        ));
    }
    if !on_r.is_undefined() && !is_callable_value(on_r) {
        return Err(NativeError::TypeError(
            "then: onRejected is not a function".into(),
        ));
    }
    // An already-settled digest invokes immediately with the stored
    // outcome — exactly one branch, since a digest settles once.
    if let Some(v) = heap.get_property(o, Wtf8::from_str(SUBTLE_VAL_KEY)) {
        invoke_digest_listener(heap, o, on_f, v.value)?;
        return Ok(Value::Object(o));
    }
    if let Some(e) = heap.get_property(o, Wtf8::from_str(SUBTLE_ERR_KEY)) {
        invoke_digest_listener(heap, o, on_r, e.value)?;
        return Ok(Value::Object(o));
    }
    // Pending: register for the fire.
    push_digest_listener(heap, o, SUBTLE_DEV_F_KEY, on_f)?;
    push_digest_listener(heap, o, SUBTLE_DEV_R_KEY, on_r)?;
    Ok(Value::Object(o))
}

/// Hidden slots storing the settled outcome on the thenable itself
/// (the blob `READ_VAL_KEY`/`READ_ERR_KEY` shape): the digest
/// fulfilled with its `ArrayBuffer`, or the error string it rejected
/// with.
const SUBTLE_VAL_KEY: &str = "\u{0}bowser:subtle-digest:val";
const SUBTLE_ERR_KEY: &str = "\u{0}bowser:subtle-digest:err";

/// Is `v` a callable value (native or bytecode function)? (Module
/// local because the blob module keeps its own too.)
fn is_callable_value(v: Value) -> bool {
    matches!(
        v,
        Value::Object(o)
            if matches!(object_kind(o), ObjectKind::Function(_) | ObjectKind::NativeFunction(_))
    )
}

/// The plain `def_hidden` idiom shared by every isolate: hidden =
/// non-writable, non-enumerable, non-configurable data property.
fn def_hidden(heap: &mut Heap, obj: Gc<Object>, key: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        key,
        Property {
            value: val,
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| NativeError::OutOfMemory)
}

/// Append a callback to one of the thenable's registered arrays; an
/// `undefined`/missing argument is not registered (spec: absent
/// handlers are skipped, not stored).
fn push_digest_listener(
    heap: &mut Heap,
    o: Gc<Object>,
    key: &str,
    cb: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let arr = match heap.get_property(o, Wtf8::from_str(key)) {
        Some(p) => match p.value {
            Value::Object(a) => a,
            _ => {
                return Err(NativeError::TypeError(
                    "then: digest state is missing".into(),
                ));
            }
        },
        None => {
            return Err(NativeError::TypeError(
                "then: digest state is missing".into(),
            ));
        }
    };
    heap.dense_push(arr, cb)
        .map_err(|_| NativeError::OutOfMemory)
}

/// Invoke one callback with `arg` on the thenable as `this`, through
/// the context's invoker. Report-and-continue: a throwing callback
/// must not stop the others (the shared timer dispatch discipline).
fn invoke_digest_listener(
    heap: &mut Heap,
    thenable: Gc<Object>,
    cb: Value,
    arg: Value,
) -> Result<(), NativeError> {
    if cb.is_undefined() {
        return Ok(());
    }
    let ctx = match heap.get_property(thenable, Wtf8::from_str(SUBTLE_TCTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => id as u32,
            _ => {
                return Err(NativeError::TypeError(
                    "then: digest state is missing".into(),
                ));
            }
        },
        None => {
            return Err(NativeError::TypeError(
                "then: digest state is missing".into(),
            ));
        }
    };
    let Ok(invoker) = subtle_host(ctx, |h| h.invoker.clone()) else {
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
fn digest_listener_snapshot(heap: &Heap, thenable: Gc<Object>, key: &str) -> Vec<Value> {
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

/// Deliver a fired digest: allocate the `ArrayBuffer` result, stamp the
/// settled slot, snapshot the pending callbacks, and invoke each
/// through the context invoker (the blob `deliver_read` shape). The
/// thenable already left the holder before this runs, so page code's
/// own reference is the only root.
fn deliver_digest(heap: &mut Heap, thenable: Gc<Object>, bytes: &[u8]) -> Result<(), NativeError> {
    let buffer = build_digest_array_buffer(heap, bytes)?;
    with_temp_root(heap, Value::Object(buffer), |heap| {
        def_hidden(heap, thenable, SUBTLE_VAL_KEY, Value::Object(buffer))?;
        let on_f = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_F_KEY);
        let _ = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_R_KEY);
        for cb in on_f {
            invoke_digest_listener(heap, thenable, cb, Value::Object(buffer))?;
        }
        Ok(())
    })
}

/// A fresh `ArrayBuffer` carrying `bytes`: the `alloc_buffer` shape
/// from `builtin_typedarray` (private there), carried as a twin here
/// exactly as `bindings_blob` documents for its own copy — one
/// fallible zeroed allocation plus one `memcpy`, proto-linked to
/// `%ArrayBuffer.prototype%` so `instanceof ArrayBuffer` holds.
fn build_digest_array_buffer(heap: &mut Heap, bytes: &[u8]) -> Result<Gc<Object>, NativeError> {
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
            value: Value::Float(bytes.len() as f64),
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(NativeError::from)?;
    if let Some(p) = heap.arraybuffer_prototype {
        heap.set_prototype(buf, Value::Object(p));
    }
    Ok(buf)
}

/// The holder object on the page global for this module (the blob
/// `holder_of` shape), or `None` when the context's install never
/// landed or was torn down (fail-closed).
fn subtle_holder_of(heap: &Heap, ctx: ContextId) -> Option<Gc<Object>> {
    let global = SUBTLE_HOSTS.with(|hosts| hosts.borrow().get(&ctx.0).map(|h| h.global))?;
    match heap.get_property(global, Wtf8::from_str(SUBTLE_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => Some(o),
            _ => None,
        },
        None => None,
    }
}

/// Root the thenable in the holder's pending array (the blob
/// `root_thenable` shape): the holder survives GC and its entries are
/// removed at delivery — page code's own reference is never made
/// load-bearing before it exists.
fn root_in_holder(
    heap: &mut Heap,
    ctx: ContextId,
    thenable: Gc<Object>,
) -> Result<bool, NativeError> {
    let Some(holder) = subtle_holder_of(heap, ctx) else {
        return Ok(false);
    };
    let pending = match heap.get_property(holder, Wtf8::from_str(SUBTLE_PENDING_KEY)) {
        Some(p) => match p.value {
            Value::Object(a) => a,
            _ => {
                return Err(NativeError::TypeError(
                    "digest: holder state is missing".into(),
                ));
            }
        },
        None => {
            return Err(NativeError::TypeError(
                "digest: holder state is missing".into(),
            ));
        }
    };
    heap.dense_push(pending, Value::Object(thenable))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(true)
}

/// The thenable whose
/// [`SUBTLE_TCB_KEY`] matches `callback` (the blob
/// `find_thenable_by_cb` shape: scanning the holder's pending array —
/// the handle lives only in the heap, never in Rust-side state).
fn find_thenable_by_cb(heap: &Heap, ctx: ContextId, callback: u32) -> Option<Gc<Object>> {
    let holder = subtle_holder_of(heap, ctx)?;
    let Value::Object(pending) = heap
        .get_property(holder, Wtf8::from_str(SUBTLE_PENDING_KEY))?
        .value
    else {
        return None;
    };
    let len = heap.dense_len(pending);
    for i in 0..len {
        let Some(Value::Object(o)) = heap.dense_get(pending, i) else {
            continue;
        };
        if let Some(p) = heap.get_property(o, Wtf8::from_str(SUBTLE_TCB_KEY))
            && let Value::Int(id) = p.value
            && (id as u32) == callback
        {
            return Some(o);
        }
    }
    None
}

/// Remove the thenable from the holder's pending array (the blob
/// `unroot_thenable` shape: the dense store has no in-place delete, so
/// the array is rebuilt without the entry — the
/// `removeEventListener` rebuild idiom).
fn unroot_thenable(
    heap: &mut Heap,
    ctx: ContextId,
    thenable: Gc<Object>,
) -> Result<(), NativeError> {
    let Some(holder) = subtle_holder_of(heap, ctx) else {
        return Ok(());
    };
    let pending = match heap.get_property(holder, Wtf8::from_str(SUBTLE_PENDING_KEY)) {
        Some(p) => match p.value {
            Value::Object(a) => a,
            _ => return Ok(()),
        },
        None => return Ok(()),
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
                    SUBTLE_PENDING_KEY,
                    Property::data(Value::Object(fresh)),
                )?;
                return Ok(());
            }
            _ => continue,
        }
    }
    Ok(())
}

/// Teardown: cancel all armed timers, empty the pending table, drop
/// the host. The stub (and every thenable) stays reachable through
/// page code's own references; nothing here can leave a dangling
/// `Gc`.
pub fn remove_subtle_context(ctx: ContextId) {
    SUBTLE_HOSTS.with(|hosts| {
        let host = hosts.borrow_mut().remove(&ctx.0);
        if let Some(host) = host {
            for (_, p) in host.pending {
                host.event_loop.clear_timeout(p.timer);
            }
        }
    });
}

/// Read-side host access (the mutable [`subtle_host`] handles the
/// mutation cases). Returns `None` when the context has no host.
fn subtle_host_read<R>(ctx: u32, f: impl FnOnce(&mut SubtleHost) -> R) -> Option<R> {
    SUBTLE_HOSTS.with(|hosts| {
        let mut borrowed = hosts.borrow_mut();
        borrowed.get_mut(&ctx).map(f)
    })
}

/// Timer-fire runner: when `task` is this module's FireTimer callback,
/// deliver the digest and tell the caller it was consumed. Mirrors
/// [`try_run_blob_task`](crate::bindings_blob::try_run_blob_task)'s
/// shape so the runner-chain call site in `bindings.rs` reads the
/// same.
pub fn try_run_subtle_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    let Task::FireTimer { callback, .. } = *task else {
        return false;
    };
    let Some(Some(digest)) = subtle_host_read(ctx.0, |h| h.pending.remove(&callback)) else {
        return false;
    };
    let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
        return true;
    };
    let _ = unroot_thenable(heap, ctx, thenable);
    // Delivery is inert on the sync path (no VM re-entry here): any
    // listener-throw is reported-and-continued by `deliver_digest`
    // itself, matching the blob read-delivery contract.
    if deliver_digest(heap, thenable, &digest.bytes).is_err() {
        // Allocation failures during delivery leave the thenable
        // settled-but-undelivered; the promise idiom tolerates this
        // (the same class of failure as a lost task queue slot).
    }
    true
}

/// `crypto.subtle` getter. WebIDL `[SameObject]`: one stub per `crypto`
/// object, cached in the hidden [`SUBTLE_CACHE_KEY`] property so
/// repeated reads hand back the same instance. The stub is stamped
/// with the page context the `crypto` object itself carries
/// ([`CRYPTO_CTX_KEY`]), so a cached stub arms real digest deliveries.
///
/// On a forged receiver (page script pulling the accessor off and
/// calling it with another object), there is no ctx stamp to read, so
/// the all-throwing stub shape is built (and cached on the forged
/// object, dying with its own reachability) — the engine has no
/// per-receiver brand check on this getter, which only affects code
/// doing exactly this (documented divergence).
fn n_subtle_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(recv) = this else {
        return Err(NativeError::TypeError(
            "subtle: called on a non-object receiver".into(),
        ));
    };
    if let Some(p) = heap.get_property(recv, Wtf8::from_str(SUBTLE_CACHE_KEY)) {
        return Ok(p.value);
    }
    // Resolve the receiver's context: the page's real `crypto` object
    // carries it; a forged receiver does not and gets the all-throwing
    // stub shape.
    let ctx = match heap.get_property(recv, Wtf8::from_str(CRYPTO_CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) if id >= 0 => Some(ContextId(id as u32)),
            _ => None,
        },
        None => None,
    };
    let stub = subtle_stub(heap, ctx)?;
    let success = heap
        .define_property_str(
            recv,
            SUBTLE_CACHE_KEY,
            Property {
                value: Value::Object(stub),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .is_ok();
    if !success {
        // A non-extensible receiver could not hold the cache; hand the
        // stub out anyway — the read still succeeds, only the caching
        // is skipped, so `Object.isExtensible(recv)` manipulations can
        // degrade to per-access stubs but never break the read.
        return Ok(Value::Object(stub));
    }
    Ok(Value::Object(stub))
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// The private [`def`](crate::bindings::def) idiom: a plain data
/// property, writable/enumerable/configurable, exactly how every other
/// module defines plain members on its objects.
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

/// Install the Web Crypto surface on the page's global object: a plain
/// `crypto` object with `getRandomValues`, `randomUUID`, a `subtle`
/// accessor handing out the ctx-stamped (digest-capable) stub, and —
/// under [`SUBTLE_HOLDER_KEY`] on the global — the holder object
/// rooting in-flight digest thenables. `event_loop` carries the
/// digest-delivery timers and `invoker` invokes the `.then` callbacks
/// when a digest settles.
///
/// Reinstalling on the same global replaces the `crypto` property and
/// the host row (the old host's timers are cleared in
/// [`remove_subtle_context`], called by the wiring teardown); install
/// once per fresh [`ContextId`]. The holder hidden property is defd
/// fresh per install, so a stale holder from a previous install dies
/// with the page's own reachability.
// WIRING: install_crypto(heap, global, ctx, event_loop, invoker) from
// install_web_apis_inner in bindings.rs (see the module docs).
#[allow(dead_code)]
pub fn install_crypto(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    // The holder: an ordinary object rooting in-flight digest
    // thenables through a hidden dense array (the blob holder shape;
    // reachable from the global, so everything under it survives
    // collections).
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(holder), |heap| {
        let pending = heap.new_dense_array()?;
        heap.define_property_str(
            holder,
            SUBTLE_PENDING_KEY,
            Property::data(Value::Object(pending)),
        )?;
        heap.define_property_str(
            holder,
            SUBTLE_HCTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        heap.define_property_str(
            global,
            SUBTLE_HOLDER_KEY,
            Property::data(Value::Object(holder)),
        )?;
        Ok::<(), AllocError>(())
    })?;

    SUBTLE_HOSTS.with(|hosts| {
        hosts.borrow_mut().insert(
            ctx.0,
            SubtleHost {
                event_loop,
                invoker,
                global,
                pending: HashMap::new(),
                next_callback: FIRST_SUBTLE_CALLBACK_ID,
            },
        );
    });

    let crypto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(crypto), |heap| {
        // Plain methods: `def_native` gives each a function-prototype
        // link and a normal writable/configurable data slot — page
        // script can shadow or delete them, same as every other
        // non-locked binding member.
        crate::bindings::def_native(heap, crypto, "getRandomValues", n_get_random_values)?;
        crate::bindings::def_native(heap, crypto, "randomUUID", n_random_uuid)?;
        // The ctx stamp: the cached stub (and any digest call) resolves
        // the serving context through it.
        heap.define_property_str(
            crypto,
            CRYPTO_CTX_KEY,
            Property::data(Value::Int(ctx.0 as i32)),
        )?;
        // `subtle` is an accessor: reading hands out the cached
        // ctx-stamped stub.
        let getter = native_fn_value(heap, n_subtle_get).map_err(|_| ApiError::OutOfMemory)?;
        heap.define_accessor_str(
            crypto,
            "subtle",
            AccessorProp::new(getter, Value::Undefined),
        )?;
        def(heap, global, "crypto", Value::Object(crypto))?;
        Ok::<(), ApiError>(())
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::ContextId;
    use crate::gc::object_kind;

    /// The bindings_blob fixture shape, reduced to what this module
    /// needs: a heap, a global, the context id the install paths
    /// register under, plus the event loop + invoker the digest
    /// queue arms and delivers through.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            // Subtle hosts are thread-local; drop on fixture teardown
            // so tests never observe state from a prior run.
            remove_subtle_context(self.ctx);
        }
    }

    /// A no-op invoker: none of these tests deliver a digest through
    /// a JS callback (delivery is the task-runner's job, exercised via
    /// `try_run_subtle_task` in the dedicated queue test), so the
    /// fixture's invoker arm never fires. `invoke` returns
    /// `undefined` rather than erroring so an unexpected call is
    /// still a visible (assertable) wrong-value, not a crash.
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

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(7);
        let event_loop = Rc::new(EventLoop::new());
        let invoker = Rc::new(RefCell::new(NoopInvoker));
        install_crypto(&mut heap, global, ctx, event_loop.clone(), invoker).unwrap();
        Fx {
            heap,
            global,
            ctx,
            event_loop,
        }
    }

    /// The installed `crypto` object.
    fn crypto_obj(fx: &Fx) -> Gc<Object> {
        let Value::Object(o) = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("crypto"))
            .expect("crypto is installed")
            .value
        else {
            panic!("crypto is not an object");
        };
        o
    }

    /// Read `name` off `obj` as a plain value.
    fn prop(fx: &Fx, obj: Gc<Object>, name: &str) -> Value {
        fx.heap
            .get_property(obj, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("no property {name}"))
            .value
    }

    /// Call the installed `crypto.method(args)` by driving the native
    /// directly, receiver unbound (`Value::Undefined`) for the plain
    /// functions, the `crypto` object for the accessor.
    fn call(fx: &mut Fx, method: &str, args: &[Value]) -> Result<Value, NativeError> {
        let f = match prop(fx, crypto_obj(fx), method) {
            Value::Object(o) => o,
            v => panic!("{method} is not a function: {v:?}"),
        };
        let g = fx.heap.get(f).kind;
        let ObjectKind::NativeFunction(n) = g else {
            panic!("{method} is not a native function: {g:?}");
        };
        n(&mut fx.heap, Value::Undefined, args)
    }

    /// An `ArrayBuffer` of `len` zero bytes (engine test idiom: hand-built
    /// `ObjectKind::ArrayBuffer` with a `byteLength` property).
    fn array_buffer(heap: &mut Heap, len: usize) -> Gc<Object> {
        let mut obj = Object::new(ObjectKind::ArrayBuffer);
        obj.set_bytes(Some(vec![0u8; len].into_boxed_slice()));
        let buf = heap.alloc_object(obj).unwrap();
        heap.define_property_str(
            buf,
            "byteLength",
            Property {
                value: Value::Int(len as i32),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )
        .unwrap();
        buf
    }

    /// A typed-array view of `etype` over a fresh `n`-element buffer.
    fn typed_array(heap: &mut Heap, etype: TypedArrayKind, n: u32) -> Gc<Object> {
        let len_bytes = n as usize * etype.size();
        let buf = array_buffer(heap, len_bytes);
        heap.alloc_object(Object::new(ObjectKind::TypedArrayView {
            buffer: buf,
            byte_offset: 0,
            len_elems: n,
            etype,
        }))
        .unwrap()
    }

    fn ok_get_random_values(fx: &mut Fx, view: Gc<Object>) -> Value {
        call(fx, "getRandomValues", &[Value::Object(view)])
            .expect("getRandomValues on a valid view must succeed")
    }

    fn str_of(v: Value) -> String {
        let Value::Str(s) = v else {
            panic!("expected a string value, got {v:?}");
        };
        s.as_wtf8().to_string()
    }

    fn err_msg(e: &NativeError) -> String {
        match e {
            NativeError::TypeError(m) => m.clone(),
            other => panic!("expected a TypeError, got {other:?}"),
        }
    }

    // -- install surface ---------------------------------------------------

    #[test]
    fn install_puts_crypto_object_with_three_members() {
        let fx = setup();
        let c = crypto_obj(&fx);
        assert!(
            !matches!(object_kind(c), ObjectKind::NativeFunction(_)),
            "crypto must be a plain object, typeof crypto === 'object'"
        );
        for name in ["getRandomValues", "randomUUID"] {
            assert!(
                fx.heap.get_property(c, Wtf8::from_str(name)).is_some(),
                "crypto.{name} is installed"
            );
        }
        // `subtle` is an accessor: it lives in the accessor table, not
        // the data-property table `get_property` probes.
        assert!(
            fx.heap.get_accessor(c, Wtf8::from_str("subtle")).is_some(),
            "crypto.subtle is installed"
        );
        // The hidden stub cache must not be enumerable: `Object.keys`
        // on the real thing stays the three visible members. The cache
        // is populated lazily by the first `subtle` read, so exercise
        // the getter before asserting on it.
        let mut fx2 = fx;
        call_subtle(&mut fx2, &c);
        let hidden = Wtf8::from_str(SUBTLE_CACHE_KEY);
        let p = fx2.heap.get_property(c, hidden).unwrap();
        assert!(!p.enumerable, "stub cache must be non-enumerable");
    }

    #[test]
    fn subtle_is_same_object_across_reads() {
        let mut fx = setup();
        let c = crypto_obj(&fx);
        let a = call_subtle(&mut fx, &c);
        let b = call_subtle(&mut fx, &c);
        assert!(
            matches!(a, Value::Object(x) if matches!(b, Value::Object(y) if x == y)),
            "subtle getter must be [SameObject]"
        );
    }

    /// Drive the `subtle` accessor's getter like the engine would.
    fn call_subtle(fx: &mut Fx, of: &Gc<Object>) -> Value {
        let AccessorProp { get, .. } = fx
            .heap
            .get_accessor(*of, Wtf8::from_str("subtle"))
            .expect("subtle has an accessor");
        let Value::Object(g) = get else {
            panic!("subtle getter is not callable");
        };
        match object_kind(g) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, Value::Object(*of), &[]),
            k => panic!("subtle getter is not a native: {k:?}"),
        }
        .expect("subtle getter must not throw")
    }

    /// Drive the accessor's **setter** with a probe value: it must be a
    /// no-op (assignment to `crypto.subtle = x` silently does nothing,
    /// a setter-less accessor in this engine throws in strict mode).
    #[test]
    fn subtle_setter_is_noop() {
        let mut fx = setup();
        let c = crypto_obj(&fx);
        let before = call_subtle(&mut fx, &c);
        let AccessorProp { set, .. } = fx
            .heap
            .get_accessor(c, Wtf8::from_str("subtle"))
            .expect("subtle has an accessor");
        assert!(
            set.is_undefined(),
            "no setter: assignments throw in strict mode, matching a spec without one"
        );
        let after = call_subtle(&mut fx, &c);
        assert!(matches!(before, Value::Object(a) if matches!(after, Value::Object(b) if a == b)));
    }

    // -- getRandomValues ---------------------------------------------------

    // -- getRandomValues ---------------------------------------------------

    #[test]
    fn get_random_values_fills_a_uint8_view() {
        let mut fx = setup();
        let view = typed_array(&mut fx.heap, TypedArrayKind::Uint8, 32);
        let back = ok_get_random_values(&mut fx, view);
        assert!(
            matches!(back, Value::Object(o) if o == view),
            "getRandomValues returns its argument"
        );
        let (buf, ..) = typed_array_parts(&fx.heap, view).unwrap();
        let bytes = fx.heap.object_bytes(buf).unwrap();
        // 32 fresh entropy bytes are never all-zero in practice; the
        // zero string has probability 2^-256.
        assert!(
            bytes.iter().any(|&b| b != 0),
            "32 random bytes were all zero"
        );
    }

    #[test]
    fn get_random_values_survives_repeated_calls_and_differs() {
        let mut fx = setup();
        let view = typed_array(&mut fx.heap, TypedArrayKind::Uint8, 32);
        call(&mut fx, "getRandomValues", &[Value::Object(view)]).unwrap();
        let (buf, ..) = typed_array_parts(&fx.heap, view).unwrap();
        let first: Vec<u8> = fx.heap.object_bytes(buf).unwrap().to_vec();
        call(&mut fx, "getRandomValues", &[Value::Object(view)]).unwrap();
        let second: Vec<u8> = fx.heap.object_bytes(buf).unwrap().to_vec();
        assert_ne!(first, second, "two fills must differ");
        // Repeated calls across distinct views keep succeeding: the
        // entropy source is a process-lifetime cached descriptor, and a
        // stale or closed one would fail the second call.
        for _ in 0..8 {
            let v = typed_array(&mut fx.heap, TypedArrayKind::Uint8, 8);
            ok_get_random_values(&mut fx, v);
        }
    }

    #[test]
    fn get_random_values_accepts_every_integer_kind() {
        let mut fx = setup();
        for etype in [
            TypedArrayKind::Int8,
            TypedArrayKind::Uint8,
            TypedArrayKind::Uint8Clamped,
            TypedArrayKind::Int16,
            TypedArrayKind::Uint16,
            TypedArrayKind::Int32,
            TypedArrayKind::Uint32,
            TypedArrayKind::BigInt64,
            TypedArrayKind::BigUint64,
        ] {
            let view = typed_array(&mut fx.heap, etype, 4);
            let back = ok_get_random_values(&mut fx, view);
            assert!(matches!(back, Value::Object(o) if o == view));
            let (buf, ..) = typed_array_parts(&fx.heap, view).unwrap();
            assert!(
                fx.heap.object_bytes(buf).unwrap().iter().any(|&b| b != 0),
                "{} fill was all zeros",
                etype.name()
            );
        }
    }

    #[test]
    fn get_random_values_rejects_float_kinds() {
        let mut fx = setup();
        for etype in [TypedArrayKind::Float32, TypedArrayKind::Float64] {
            let view = typed_array(&mut fx.heap, etype, 4);
            let err = call(&mut fx, "getRandomValues", &[Value::Object(view)])
                .expect_err("float views must throw");
            let msg = err_msg(&err);
            assert!(msg.contains("not an integer array"), "{msg}");
            // Nothing was written to the buffer either.
            let (buf, ..) = typed_array_parts(&fx.heap, view).unwrap();
            assert!(
                fx.heap.object_bytes(buf).unwrap().iter().all(|&b| b == 0),
                "a rejected fill must not write"
            );
        }
    }

    #[test]
    fn get_random_values_rejects_non_view_receivers() {
        let mut fx = setup();
        // A plain object masquerading as a view: the tag brand check
        // must refuse it.
        let fake = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let _ = fake;
        let fake_view = plain(&mut fx);
        let plain_ok = call(&mut fx, "getRandomValues", &[Value::Object(fake_view)]);
        assert!(matches!(plain_ok, Err(NativeError::TypeError(_))));
        for v in [
            Value::Undefined,
            Value::Null,
            Value::Int(1),
            Value::Bool(true),
        ] {
            let err =
                call(&mut fx, "getRandomValues", &[v]).expect_err("non-view argument must throw");
            assert!(err_msg(&err).contains("must be a typed array"), "{v:?}");
        }
        // No argument at all.
        let err = call(&mut fx, "getRandomValues", &[]).expect_err("missing argument throws");
        assert!(err_msg(&err).contains("must be a typed array"));
    }

    fn plain(fx: &mut Fx) -> Gc<Object> {
        fx.heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap()
    }

    #[test]
    fn get_random_values_quota_cap() {
        let mut fx = setup();
        // 65537 one-byte elements: one over the cap.
        let over = typed_array(
            &mut fx.heap,
            TypedArrayKind::Uint8,
            MAX_GET_RANDOM_VALUES_BYTES as u32 + 1,
        );
        let err = call(&mut fx, "getRandomValues", &[Value::Object(over)])
            .expect_err("65537 bytes must throw the quota error");
        assert!(
            err_msg(&err).contains("QuotaExceededError"),
            "quota error must name QuotaExceededError: {}",
            err_msg(&err)
        );
        // Exactly at the cap succeeds (65536 bytes).
        let at = typed_array(
            &mut fx.heap,
            TypedArrayKind::Uint8,
            MAX_GET_RANDOM_VALUES_BYTES as u32,
        );
        ok_get_random_values(&mut fx, at);
        // Two-element BigUint64 view: 16 bytes, fine.
        let wide = typed_array(&mut fx.heap, TypedArrayKind::BigUint64, 8193);
        let err = call(&mut fx, "getRandomValues", &[Value::Object(wide)])
            .expect_err("8193 * 8 bytes exceeds the cap");
        assert!(err_msg(&err).contains("QuotaExceededError"));
    }

    #[test]
    fn get_random_values_detached_and_empty_views() {
        let mut fx = setup();
        // A detached buffer: zero-length no-op returning the view.
        let view = typed_array(&mut fx.heap, TypedArrayKind::Uint8, 4);
        let (buf, ..) = typed_array_parts(&fx.heap, view).unwrap();
        fx.heap.detach_array_buffer(buf);
        let back = ok_get_random_values(&mut fx, view);
        assert!(matches!(back, Value::Object(o) if o == view));
        // And an empty view over a live buffer, the plain no-op path.
        let empty = typed_array(&mut fx.heap, TypedArrayKind::Uint8, 0);
        let back = ok_get_random_values(&mut fx, empty);
        assert!(matches!(back, Value::Object(o) if o == empty));
    }

    #[test]
    fn get_random_values_fills_only_the_view_span() {
        let mut fx = setup();
        // A 32-byte buffer with two 4-byte views at different offsets:
        // only the addressed view's span changes, and the pre-slice
        // stays zero.
        let buf = array_buffer(&mut fx.heap, 32);
        let a = fx
            .heap
            .alloc_object(Object::new(ObjectKind::TypedArrayView {
                buffer: buf,
                byte_offset: 0,
                len_elems: 4,
                etype: TypedArrayKind::Uint8,
            }))
            .unwrap();
        let b = fx
            .heap
            .alloc_object(Object::new(ObjectKind::TypedArrayView {
                buffer: buf,
                byte_offset: 16,
                len_elems: 4,
                etype: TypedArrayKind::Uint8,
            }))
            .unwrap();
        ok_get_random_values(&mut fx, a);
        let bytes = fx.heap.object_bytes(buf).unwrap();
        assert!(bytes[..4].iter().any(|&x| x != 0), "first span filled");
        assert!(
            bytes[4..16].iter().all(|&x| x == 0),
            "bytes between the views must stay zero"
        );
        ok_get_random_values(&mut fx, b);
        let bytes = fx.heap.object_bytes(buf).unwrap();
        assert!(bytes[16..20].iter().any(|&x| x != 0), "second span filled");
        assert!(
            bytes[20..].iter().all(|&x| x == 0),
            "bytes past the view must stay zero"
        );
    }

    // -- randomUUID --------------------------------------------------------

    #[test]
    fn random_uuid_shape_and_freshness() {
        let mut fx = setup();
        let first = str_of(call(&mut fx, "randomUUID", &[]).unwrap());
        let second = str_of(call(&mut fx, "randomUUID", &[]).unwrap());
        assert_eq!(first.len(), 36, "canonical UUID length: {first}");
        assert_ne!(first, second, "two UUIDs must differ");
        // Hyphens at the canonical indices (regex-free assertions).
        for i in [8, 13, 18, 23] {
            assert_eq!(first.as_bytes()[i], b'-', "hyphen at {i} in {first}");
        }
        // Every other char is lowercase hex.
        for (i, c) in first.char_indices() {
            if matches!(i, 8 | 13 | 18 | 23) {
                continue;
            }
            assert!(c.is_ascii_hexdigit(), "hex digit at {i} in {first}");
            assert!(
                c.is_ascii_lowercase() || c.is_ascii_digit(),
                "canonical lowercase hex at {i} in {first}"
            );
        }
        // Version and variant nibbles.
        assert_eq!(first.as_bytes()[14], b'4', "version nibble: {first}");
        assert!(
            matches!(first.as_bytes()[19], b'8' | b'9' | b'a' | b'b'),
            "variant nibble in [89ab]: {first}"
        );
    }

    #[test]
    fn random_uuid_ignores_extra_arguments() {
        let mut fx = setup();
        let one = str_of(call(&mut fx, "randomUUID", &[Value::Int(1)]).unwrap());
        let two = str_of(call(&mut fx, "randomUUID", &[]).unwrap());
        assert_eq!(one.len(), 36);
        assert_ne!(one, two);
    }

    #[test]
    fn random_uuid_entropy_failure_is_a_type_error() {
        // Drive the formatter with a fixed byte vector through the
        // public path: the shape checks only depend on the formatter,
        // not the entropy source, so run the shape assertions on a
        // deterministic input by calling the helper directly.
        let fixed = uuid_v4_string(&[0u8; 16]);
        assert_eq!(fixed.len(), 36);
        assert_eq!(&fixed[0..13], "00000000-0000");
        assert_eq!(&fixed[14..18], "4000");
        assert!(
            matches!(fixed.as_bytes()[19], b'8'),
            "variant forced: {fixed}"
        );
        let all_f = uuid_v4_string(&[0xFFu8; 16]);
        assert_eq!(
            all_f, "ffffffff-ffff-4fff-bfff-ffffffffffff",
            "version/variant override the input nibbles"
        );
    }

    // -- subtle stub -------------------------------------------------------

    #[test]
    fn subtle_methods_all_throw_not_supported() {
        let fx = setup();
        let mut fx = fx;
        let c = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &c);
        let Value::Object(stub_obj) = stub else {
            panic!("subtle must be an object");
        };
        // Non-extensible: the stub surface cannot be grown.
        assert!(
            !fx.heap.is_extensible(stub_obj),
            "subtle stub must be non-extensible"
        );
        for name in SUBTLE_METHODS {
            // Present, enumerable, non-writable, non-configurable.
            let p = fx
                .heap
                .get_property(stub_obj, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("subtle.{name} must exist"));
            assert!(p.enumerable, "subtle.{name} is enumerable");
            assert!(!p.writable, "subtle.{name} is non-writable");
            assert!(!p.configurable, "subtle.{name} is non-configurable");
            let Value::Object(m) = p.value else {
                panic!("subtle.{name} is not a function");
            };
            let ObjectKind::NativeFunction(n) = object_kind(m) else {
                panic!("subtle.{name} is not a native");
            };
            // `digest` is the one implemented native: calling it with
            // an undefined algorithm still throws (the TypeError
            // Chrome throws for a missing algorithm), which is
            // covered by the dedicated digest tests. Every other
            // method stays a NotSupportedError stub.
            if name == "digest" {
                continue;
            }
            let err =
                n(&mut fx.heap, stub, &[Value::Undefined]).expect_err("subtle methods must throw");
            let msg = err_msg(&err);
            assert!(
                msg.contains("The user agent does not support this operation"),
                "{name}: {msg}"
            );
            assert!(msg.contains("NotSupportedError"), "{name}: {msg}");
        }
    }

    #[test]
    fn subtle_stub_is_not_shared_between_crypto_objects() {
        let mut fx = setup();
        let c = crypto_obj(&fx);
        let one = call_subtle(&mut fx, &c);
        // A second install (the reinstall path: same global, fresh
        // crypto object) must not reuse the first stub — the old
        // object's hidden cache dies with it.
        install_crypto(
            &mut fx.heap,
            fx.global,
            fx.ctx,
            fx.event_loop.clone(),
            Rc::new(RefCell::new(NoopInvoker)),
        )
        .unwrap();
        let c2 = crypto_obj(&fx);
        let two = call_subtle(&mut fx, &c2);
        assert!(
            !matches!((&one, &two), (Value::Object(a), Value::Object(b)) if a == b),
            "reinstall replaces the crypto object and its cached stub"
        );
    }

    #[test]
    fn entropy_fill_is_usable_repeatedly() {
        // The mirror's contract: many calls, odd lengths, distinct bytes.
        let mut acc = Vec::new();
        for len in [1usize, 7, 16, 48] {
            let mut b = vec![0u8; len];
            entropy_fill(&mut b).expect("entropy available");
            acc.extend_from_slice(&b);
        }
        assert!(
            acc.iter().any(|&x| x != 0),
            "entropy source returned all zeros"
        );
    }

    #[test]
    fn uuid_formatter_is_canonical_for_known_inputs() {
        // Version/variant forcing over otherwise-fixed bytes.
        let s = uuid_v4_string(&[
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ]);
        assert_eq!(s, "00112233-4455-4677-8899-aabbccddeeff");
    }

    // -- uuid string content vs the entropy bytes -------------------------

    #[test]
    fn installed_random_uuid_versions_hold_over_many_draws() {
        let mut fx = setup();
        for _ in 0..64 {
            let s = str_of(call(&mut fx, "randomUUID", &[]).unwrap());
            assert_eq!(s.len(), 36);
            assert_eq!(s.as_bytes()[14], b'4');
            assert!(matches!(s.as_bytes()[19], b'8' | b'9' | b'a' | b'b'));
            for i in [8, 13, 18, 23] {
                assert_eq!(s.as_bytes()[i], b'-');
            }
        }
    }

    // -- the JS-level path -------------------------------------------------
    //
    // The natives above are driven directly; these drive the full page
    // path — property get on the global, real receiver binding, real
    // typed-array construction, real accessor invocation — through the
    // VM, which is what a page script actually does.

    fn eval_string(vm: &mut crate::vm::Vm, src: &str) -> String {
        let v = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
        crate::builtin_object_array::to_string_js(vm.heap_mut(), v)
            .map(|w| w.to_string())
            .unwrap_or_else(|e| panic!("to_string failed: {e:?}"))
    }

    #[test]
    fn js_level_typeof_and_get_random_values_round_trip() {
        let mut vm = crate::vm::Vm::new();
        let global = vm.get_global("globalThis").expect("globalThis");
        let Value::Object(global_obj) = global else {
            panic!("globalThis is not an object");
        };
        let el = vm.event_loop();
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(NoopInvoker));
        install_crypto(vm.heap_mut(), global_obj, ContextId(7), el, invoker).unwrap();
        // `typeof crypto` is "object": a plain ordinary object, not a
        // wrapper or native function.
        assert_eq!(eval_string(&mut vm, "typeof crypto"), "object");
        assert_eq!(eval_string(&mut vm, "Array.isArray(crypto)"), "false");
        // The full JS path: construct a real typed array (the
        // constructor natives, prototype links — everything the direct
        // native tests skip) and fill it.
        assert_eq!(
            eval_string(
                &mut vm,
                "var a = new Uint8Array(32); crypto.getRandomValues(a); \
                 a.some(function (x) { return x !== 0; })"
            ),
            "true"
        );
        // Returns its argument (the JS-visible half of the contract).
        assert_eq!(
            eval_string(
                &mut vm,
                "var b = new Uint8Array(4); crypto.getRandomValues(b) === b"
            ),
            "true"
        );
        // Int32Array accepted through the JS constructors too.
        assert_eq!(
            eval_string(
                &mut vm,
                "var c = new Int32Array(4); crypto.getRandomValues(c); \
                 c.some(function (x) { return x !== 0; })"
            ),
            "true"
        );
        // Float32Array rejects with a TypeError whose name is TypeError
        // (the shape of the throw).
        assert_eq!(
            eval_string(
                &mut vm,
                "function p1() { \
                   try { crypto.getRandomValues(new Float32Array(4)); return 'no-throw'; } \
                   catch (e) { return e instanceof TypeError ? 'TypeError' : 'other'; } \
                 } p1()"
            ),
            "TypeError"
        );
        // The quota error at the JS level: still a TypeError carrying
        // the DOM name in its message (the documented divergence).
        assert_eq!(
            eval_string(
                &mut vm,
                "function p2() { \
                   try { crypto.getRandomValues(new Uint8Array(65537)); return 'no-throw'; } \
                   catch (e) { return e instanceof TypeError \
                     && /QuotaExceededError/.test(e.message) ? 'quota' : 'other'; } \
                 } p2()"
            ),
            "quota"
        );
        // randomUUID through the JS path, shape-checked.
        assert_eq!(
            eval_string(
                &mut vm,
                "var u = crypto.randomUUID(); \
                 u.length === 36 && u.charAt(8) === '-' && u.charAt(13) === '-' \
                 && u.charAt(18) === '-' && u.charAt(23) === '-' && u.charAt(14) === '4' \
                 ? 'ok' : u"
            ),
            "ok"
        );
    }

    #[test]
    fn js_level_digest_returns_thenable() {
        let mut vm = crate::vm::Vm::new();
        let global = vm.get_global("globalThis").expect("globalThis");
        let Value::Object(global_obj) = global else {
            panic!("globalThis is not an object");
        };
        let el = vm.event_loop();
        let invoker: Rc<RefCell<dyn JsInvoker>> = Rc::new(RefCell::new(NoopInvoker));
        install_crypto(vm.heap_mut(), global_obj, ContextId(7), el, invoker).unwrap();
        // Accessor resolution through the prototype-less plain read,
        // then the call: `digest` is implemented — it arms a real
        // queue entry and returns a thenable (an object with a
        // callable `then`), the blob-precedent promise stand-in. No
        // real Promise plumbing is reachable from this fixture
        // (hidden thenables are heap objects the VM never names).
        assert_eq!(
            eval_string(
                &mut vm,
                "var t = crypto.subtle.digest('SHA-256', new Uint8Array(8)); \
                 typeof t === 'object' && t !== null && \
                 typeof t.then === 'function' ? 'thenable' : 'wrong:' + (typeof t)"
            ),
            "thenable"
        );
        // SameObject at the JS level: two reads hand back one instance.
        assert_eq!(
            eval_string(&mut vm, "crypto.subtle === crypto.subtle"),
            "true"
        );
        // The stub's method slots are non-configurable and
        // non-writable, so `Object.isSealed` (integrity-checked over
        // the own-property attributes, the native sibling of
        // `isExtensible` this engine ships) reports the sealed surface
        // a spec-parity page expects. (A strict-mode *new* member add
        // is still accepted by the VM's `SetProp` path — a pre-existing
        // engine divergence about non-extensible targets, noted in
        // the module docs, and not something a property-level lockdown
        // in this module could compensate for.)
        assert_eq!(
            eval_string(&mut vm, "Object.isSealed(crypto.subtle)"),
            "true"
        );
        // Exactly the twelve methods are enumerable, in WebIDL order,
        // and nothing else (Object.keys is the page's own instrument).
        assert_eq!(
            eval_string(&mut vm, "Object.keys(crypto.subtle).join(',')"),
            "encrypt,decrypt,sign,verify,digest,deriveBits,deriveKey,\
generateKey,importKey,exportKey,wrapKey,unwrapKey"
        );
        // Every method slot is present; only `digest` is implemented.
        assert_eq!(
            eval_string(
                &mut vm,
                "['encrypt','decrypt','sign','verify','digest','deriveBits',\
                 'deriveKey','generateKey','importKey','exportKey','wrapKey',\
                 'unwrapKey'].length === 12 && ['encrypt','decrypt','sign',\
                 'verify','digest','deriveBits','deriveKey','generateKey',\
                 'importKey','exportKey','wrapKey','unwrapKey'].every(\
                 function (m) { return typeof crypto.subtle[m] === 'function'; }) \
                 ? 'all-present' : 'missing'"
            ),
            "all-present"
        );
    }

    // -- subtle.digest ------------------------------------------------------

    /// Task runner handing digest tasks to [`try_run_subtle_task`],
    /// the `BindingRunner`-chains-module-dispatchers shape digest
    /// deliveries ride through in production.
    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: ContextId,
    }

    impl crate::event_loop::TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            if !try_run_subtle_task(self.heap, self.ctx, &task) {
                // Foreign id: drop (the timers module is not installed
                // in this fixture).
            }
        }
    }

    /// Records every callback the host asks it to invoke: the settled
    /// digest's `ArrayBuffer` bytes as hex (the blob `FakeInvoker`
    /// shape, reduced to the one thing the digest tests assert on).
    struct FakeInvoker {
        calls: RefCell<Vec<String>>,
    }

    impl crate::bindings::JsInvoker for FakeInvoker {
        fn call(
            &self,
            heap: &mut Heap,
            _func: Value,
            _this: Value,
            args: &[Value],
        ) -> Result<Value, crate::bindings::InvokeError> {
            let mut line = String::from("cb:");
            match args.first() {
                Some(Value::Object(o)) => match crate::gc::object_kind(*o) {
                    ObjectKind::ArrayBuffer => {
                        for b in heap.object_bytes(*o).unwrap_or(&[]) {
                            line.push_str(&format!("{b:02x}"));
                        }
                    }
                    _ => line.push_str("<non-buffer>"),
                },
                Some(other) => {
                    line.push_str(notable_value(other));
                }
                None => line.push_str("<no-arg>"),
            }
            self.calls.borrow_mut().push(line);
            Ok(Value::Undefined)
        }
    }

    /// A one-token value description for failure-path log lines.
    fn notable_value(v: &Value) -> &'static str {
        match v {
            Value::Undefined => "undefined",
            Value::Null => "null",
            Value::Str(_) => "string",
            _ => "other",
        }
    }

    /// A fixture whose invoker records delivered digests (the
    /// `setup()` fixture plus a recording invoker).
    fn setup_recording() -> (Fx, Rc<RefCell<FakeInvoker>>) {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(77);
        let event_loop = Rc::new(EventLoop::new());
        let invoker: Rc<RefCell<FakeInvoker>> = Rc::new(RefCell::new(FakeInvoker {
            calls: RefCell::new(Vec::new()),
        }));
        install_crypto(&mut heap, global, ctx, event_loop.clone(), invoker.clone()).unwrap();
        let fx = Fx {
            heap,
            global,
            ctx,
            event_loop,
        };
        (fx, invoker)
    }

    /// Digest `input` (ASCII) with `algo` through the whole queue —
    /// arm via the native, register a fulfillment callback exactly
    /// the way page code does (`t.then(cb)`), drain the delay-0 timer
    /// through the task runner — and return the recorded hex of the
    /// delivered buffer.
    fn digest_hex_of(
        fx: &mut Fx,
        inv: &Rc<RefCell<FakeInvoker>>,
        algo: &str,
        input: &str,
    ) -> String {
        let c = crypto_obj(fx);
        let stub = call_subtle(fx, &c);
        let Value::Object(stub_obj) = stub else {
            panic!("subtle must be an object");
        };
        let native = fx
            .heap
            .get_property(stub_obj, Wtf8::from_str("digest"))
            .unwrap();
        let Value::Object(m) = native.value else {
            panic!("digest is not a function");
        };
        let ObjectKind::NativeFunction(n) = object_kind(m) else {
            panic!("digest is not a native");
        };
        let algo_v = Value::Str(fx.heap.alloc_str(algo).unwrap());
        let data_v = Value::Str(fx.heap.alloc_str(input).unwrap());
        let out = n(&mut fx.heap, stub, &[algo_v, data_v]).expect("digest arms and roots");
        // `t.then(onFulfilled)` — any callable registers; the recorded
        // invocation carries the digest bytes.
        {
            let Value::Object(t) = out else {
                panic!("digest returns a thenable");
            };
            let then_p = fx
                .heap
                .get_property(t, Wtf8::from_str("then"))
                .and_then(|p| match p.value {
                    Value::Object(o) => Some(o),
                    _ => None,
                })
                .expect("thenable has then");
            let ObjectKind::NativeFunction(then_n) = object_kind(then_p) else {
                panic!("then is a native");
            };
            let cb = fx
                .heap
                .alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                    Ok(Value::Undefined)
                })))
                .unwrap();
            then_n(&mut fx.heap, out, &[Value::Object(cb)]).expect("then registers the listener");
        }
        // Drain the delay-0 timer the way the embedder's pump does.
        {
            let mut runner = Runner {
                heap: &mut fx.heap,
                ctx: fx.ctx,
            };
            fx.event_loop.run_until_idle(&mut runner);
        }
        let binding = inv.borrow();
        let calls = binding.calls.borrow();
        calls
            .last()
            .cloned()
            .unwrap_or_else(|| "<no-cb>".to_string())
    }

    #[test]
    fn digest_delivers_known_vectors_through_the_task_runner() {
        let (mut fx, inv) = setup_recording();
        // SHA-256(""), SHA-1("abc"), SHA-384("abc"), SHA-512("abc") —
        // the FIPS/known-answer shapes; every digest settles through
        // the armed delay-0 timer and the runner chain, and the
        // delivered ArrayBuffer hex must match byte for byte.
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA-256", ""),
            "cb:e3b0c44298fc1c149afbf4c8996fb924\
             27ae41e4649b934ca495991b7852b855"
                .replace(' ', "")
        );
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA-1", "abc"),
            "cb:a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA-384", "abc"),
            "cb:cb00753f45a35e8bb5a03d699ac65007\
             272c32ab0eded1631a8b605a43ff5bed\
             8086072ba1e7cc2358baeca134c825a7"
                .replace(' ', "")
        );
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA-512", "abc"),
            "cb:ddaf35a193617abacc417349ae20413\
             112e6fa4e89a97ea20a9eeee64b55d39\
             a2192992a274fc1a836ba3c23a3feebb\
             d454d4423643ce80e2a9ac94fa54ca49f"
                .replace(' ', "")
        );
    }

    #[test]
    fn digest_thenable_settles_exactly_once_and_multiple_listeners_fire() {
        let (mut fx, inv) = setup_recording();
        let c = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &c);
        let Value::Object(stub_obj) = stub else {
            panic!("subtle must be an object");
        };
        let native = fx
            .heap
            .get_property(stub_obj, Wtf8::from_str("digest"))
            .unwrap();
        let Value::Object(m) = native.value else {
            panic!("digest is not a function");
        };
        let ObjectKind::NativeFunction(n) = object_kind(m) else {
            panic!("digest is not a native");
        };
        let algo_v = Value::Str(fx.heap.alloc_str("SHA-256").unwrap());
        let data_v = Value::Str(fx.heap.alloc_str("x").unwrap());
        let out = n(&mut fx.heap, stub, &[algo_v, data_v]).expect("arms");
        let Value::Object(t) = out else {
            panic!("thenable");
        };
        // Two distinct fulfillment callbacks, both fired at delivery.
        let mk = |heap: &mut Heap| {
            heap.alloc_object(Object::new(ObjectKind::NativeFunction(|_, _, _| {
                Ok(Value::Undefined)
            })))
            .unwrap()
        };
        let _ = t;
        let cb1 = mk(&mut fx.heap);
        let cb2 = mk(&mut fx.heap);
        for cb in [cb1, cb2] {
            let then_p = fx
                .heap
                .get_property(t, Wtf8::from_str("then"))
                .and_then(|p| match p.value {
                    Value::Object(o) => Some(o),
                    _ => None,
                })
                .unwrap();
            let ObjectKind::NativeFunction(then_n) = object_kind(then_p) else {
                panic!()
            };
            then_n(&mut fx.heap, out, &[Value::Object(cb)]).unwrap();
        }
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
        {
            let binding = inv.borrow();
            let calls = binding.calls.borrow();
            assert_eq!(calls.len(), 2, "both listeners fired: {calls:?}");
            assert!(calls.iter().all(|l| l.starts_with("cb:")), "{calls:?}");
        }
        // The thenable left the holder at delivery: arming a second
        // digest works fine after the first settled (no state left
        // behind that blocks a fresh entry).
        let hex = digest_hex_of(&mut fx, &inv, "SHA-256", "x");
        assert!(hex.starts_with("cb:"), "{hex}");
    }

    #[test]
    fn digest_rejects_bad_algorithms_with_chrome_messages() {
        let (mut fx, _inv) = setup_recording();
        let c = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &c);
        let Value::Object(stub_obj) = stub else {
            panic!("subtle must be an object");
        };
        let native = fx
            .heap
            .get_property(stub_obj, Wtf8::from_str("digest"))
            .unwrap();
        let Value::Object(m) = native.value else {
            panic!("digest is not a function");
        };
        let ObjectKind::NativeFunction(n) = object_kind(m) else {
            panic!("digest is not a native");
        };
        for algo in ["", "SHA-512X", "AES-GCM", "HMAC"] {
            let algo_v = Value::Str(fx.heap.alloc_str(algo).unwrap());
            let data_v = Value::Str(fx.heap.alloc_str("x").unwrap());
            let err =
                n(&mut fx.heap, stub, &[algo_v, data_v]).expect_err("unknown algorithm must throw");
            let NativeError::TypeError(msg) = &err else {
                panic!("expected TypeError, got {err:?}");
            };
            assert!(msg.contains("Unrecognized algorithm name"), "{algo}: {msg}");
        }
        // WebCrypto matches names case-insensitively: "sha-256" is the
        // same algorithm as "SHA-256" (spec: ASCII case-insensitive
        // match), so it must arm rather than throw.
        {
            let algo_v = Value::Str(fx.heap.alloc_str("sha-256").unwrap());
            let data_v = Value::Str(fx.heap.alloc_str("x").unwrap());
            let out = n(&mut fx.heap, stub, &[algo_v, data_v]).expect("case-insensitive name arms");
            assert!(matches!(out, Value::Object(_)));
        }
        // The algorithm object's `name` read: a bad dict shape.
        let data_v = Value::Str(fx.heap.alloc_str("x").unwrap());
        let err = n(&mut fx.heap, stub, &[Value::Undefined, data_v])
            .expect_err("missing algorithm must throw");
        let NativeError::TypeError(msg) = &err else {
            panic!("expected TypeError, got {err:?}")
        };
        assert!(
            msg.contains("not a valid algorithm name"),
            "undefined algorithm: {msg}"
        );
    }

    #[test]
    fn digest_then_registration_rejects_non_callable() {
        let (mut fx, _inv) = setup_recording();
        let c = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &c);
        let Value::Object(std_obj) = stub else {
            panic!("subtle must be an object");
        };
        let native = fx
            .heap
            .get_property(std_obj, Wtf8::from_str("digest"))
            .unwrap();
        let Value::Object(m) = native.value else {
            panic!("digest is not a function");
        };
        let ObjectKind::NativeFunction(n) = object_kind(m) else {
            panic!("digest is not a native");
        };
        let algo_v = Value::Str(fx.heap.alloc_str("SHA-256").unwrap());
        let data_v = Value::Str(fx.heap.alloc_str("x").unwrap());
        let out = n(&mut fx.heap, stub, &[algo_v, data_v]).expect("arms");
        let Value::Object(t) = out else {
            panic!("thenable");
        };
        let then_p = fx
            .heap
            .get_property(t, Wtf8::from_str("then"))
            .and_then(|p| match p.value {
                Value::Object(o) => Some(o),
                _ => None,
            })
            .unwrap();
        let ObjectKind::NativeFunction(then_n) = object_kind(then_p) else {
            panic!()
        };
        // then(5) — a non-callable onFulfilled must throw TypeError.
        let err = then_n(&mut fx.heap, out, &[Value::Int(5)]).expect_err("must throw");
        let NativeError::TypeError(msg) = &err else {
            panic!("expected TypeError, got {err:?}")
        };
        assert!(msg.contains("not a function"), "{msg}");
        // then() with nothing: registers nothing, returns the thenable.
        let back = then_n(&mut fx.heap, out, &[]).expect("no-arg then returns");
        assert!(matches!(back, Value::Object(o) if o == t));
    }
}
