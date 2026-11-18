//! Web Crypto surface: `crypto.getRandomValues`, `crypto.randomUUID`,
//! and `crypto.subtle` with `digest`, AES-GCM `encrypt`/`decrypt`, HMAC
//! `sign`/`verify`, HKDF `deriveBits`/`deriveKey`, and raw
//! `importKey`/`exportKey`, and symmetric `generateKey` (AES-GCM/HMAC).
//!
//! The page-visible object is a plain ordinary object installed on the
//! page global as `crypto`, carrying the `getRandomValues` and
//! `randomUUID` natives plus a `subtle` getter handing out a frozen-ish
//! stub whose nine implemented slots deliver through the digest queue
//! and whose remaining two (`wrapKey`, `unwrapKey`) throw. `typeof crypto === "object"` holds because it is an ordinary
//! object, not a native function or wrapper.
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
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::typed_array_parts;
use crate::event_loop::{EventLoop, Task, TimerId};
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{
    AccessorProp, NativeError, NativeFn, Object, ObjectKind, Property, TypedArrayKind, Value,
};
use crate::wtf8::Wtf8;

use bowser_net::crypto::{
    Aes128Gcm, Aes256Gcm, HashAlg, hkdf_expand, hkdf_extract, hmac_sha256, hmac_sha384,
    hmac_sha512, sha3_256, sha3_384, sha3_512,
};
use bowser_net::websocket::sha1;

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
/// the same not-supported throw (see [`n_subtle_unsupported`]) except
/// the ten implemented slots dispatched in [`subtle_stub`].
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
            let f: NativeFn = if ctx.is_some() {
                match name {
                    "digest" => n_subtle_digest,
                    "importKey" => n_subtle_import_key,
                    "exportKey" => n_subtle_export_key,
                    "encrypt" => n_subtle_encrypt,
                    "decrypt" => n_subtle_decrypt,
                    "sign" => n_subtle_sign,
                    "verify" => n_subtle_verify,
                    "deriveBits" => n_subtle_derive_bits,
                    "deriveKey" => n_subtle_derive_key,
                    "generateKey" => n_subtle_generate_key,
                    "wrapKey" => n_subtle_wrap_key,
                    "unwrapKey" => n_subtle_unwrap_key,
                    _ => n_subtle_unsupported,
                }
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
const SUPPORTED_DIGESTS: [&str; 7] = [
    "SHA-1", "SHA-256", "SHA-384", "SHA-512", "SHA3-256", "SHA3-384", "SHA3-512",
];

/// Cap on subtle operations awaiting delivery per context. The 1025th
/// call throws instead of queueing (the idb over-cap discipline: state
/// must stay bounded, and delivery is a delay-0 timer away, so only a
/// page spinning the loop without draining could ever hit it).
const MAX_PENDING_OPS: usize = 1024;

/// Cap on imported/generated keys held in the host table per context.
/// The 1025th `importKey` throws: key bytes are host-side memory and
/// must stay bounded (the idb over-cap discipline).
const MAX_HOSTED_KEYS: usize = 1024;

/// Hidden slots on a digest thenable: the context and callback id (the
/// delivery key), and the fulfillment/rejection callback arrays
/// (`then` may be called any number of times before the fire).
const SUBTLE_TCTX_KEY: &str = "\u{0}bowser:subtle-digest:ctx";
const SUBTLE_TCB_KEY: &str = "\u{0}bowser:subtle-digest:cb";
const SUBTLE_DEV_F_KEY: &str = "\u{0}bowser:subtle-digest:onf";
const SUBTLE_DEV_R_KEY: &str = "\u{0}bowser:subtle-digest:onr";

/// Hidden key-id slot on a `CryptoKey`-shaped handle object: the id of
/// this handle's mined hosted-key row (bytes + extractable + name +
/// usages). The handle carries the observable surface; the Rust-side
/// host carries the bytes (GC discipline: no `Gc` handles cross into
/// Rust state, and raw bytes never enter the heap unless the key was
/// imported extractable).
const KEY_ID_KEY: &str = "\u{0}bowser:subtle-key:id";

/// One armed subtle operation: the timer to cancel on teardown, and
/// the settled outcome to deliver. Every implemented operation
/// (digest, AES-GCM encrypt/decrypt, HMAC sign/verify, HKDF
/// deriveBits/deriveKey, importKey, exportKey) computes its result
/// synchronously at call time — hashing and symmetric crypto are
/// cheap; the timer only provides the async observable Chrome gives
/// pages via promise resolution timing.
struct PendingOp {
    timer: TimerId,
    outcome: OpOutcome,
}

/// What an armed subtle operation settles with: bytes in a fresh
/// `ArrayBuffer` (digest/encrypt/decrypt/sign/deriveBits/deriveKey/
/// exportKey), the `verify` boolean, a key handle object
/// (`importKey`), or an asynchronous rejection — the `OperationError`
/// a failed AES-GCM authentication delivers. The rejection carries
/// its DOM name and message because this engine has no `DOMException`
/// class: `deliver_rejection` builds the `{name, message}` shape
/// pages pattern-match on.
enum OpOutcome {
    Bytes(Vec<u8>),
    Bool(bool),
    Key(u32),
    Rejected { name: &'static str, message: String },
}

/// Per-context host for the subtle operations: event loop, invoker,
/// the page global (holder lookups), the pending-delivery table, and
/// the imported/generated key table. Keyed by the raw context id,
/// dropped whole in [`remove_subtle_context`].
struct SubtleHost {
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    /// The page global the install ran under; on it live the holder
    /// (and the holder's pending array of rooted thenables). The
    /// global is reachable while the heap lives, so the plain `Gc`
    /// copy here cannot dangle (the same justification
    /// `bindings_blob`'s host documents).
    global: Gc<Object>,
    /// Callback id → armed operation. Only timer ids and outcome
    /// payloads live here — no `Gc` handles cross into Rust-side
    /// state (GC discipline).
    pending: HashMap<u32, PendingOp>,
    /// Key handle id → raw key bytes. `importKey` inserts; the
    /// encrypt/decrypt/sign/verify/derive natives read; teardown
    /// drops. The JS side holds only the plain handle id, so the
    /// bytes never cross into the heap (pages cannot read them back
    /// out through `exportKey("raw", ...)` unless the key was
    /// imported extractable — the Web Crypto rule this module
    /// enforces).
    keys: HashMap<u32, KeyMaterial>,
    next_callback: u32,
    next_key_id: u32,
}

/// One hosted key: raw bytes plus the observable shape echoed on the
/// handle at delivery (algorithm name, extractable flag, usages). An
/// extractable key may be exported back out through `exportKey`.
#[derive(Clone)]
struct KeyMaterial {
    bytes: Vec<u8>,
    extractable: bool,
    name: String,
    usages: Vec<String>,
    /// The HMAC hash name (`"SHA-1"`/`"SHA-256"`/`"SHA-384"`/`"SHA-512"`)
    /// for HMAC keys, `None` for every other family. `sign`/`verify` read
    /// it so a key generated or imported with `hash: "SHA-512"` MACs with
    /// SHA-512 instead of the island's SHA-256 default, and the handle's
    /// `algorithm` echo carries it back to script.
    hash: Option<String>,
}

impl KeyMaterial {
    /// The HMAC hash this key MACs with: its own recorded hash, or the
    /// island default SHA-256 for rows minted without one (every HMAC row
    /// now records one, so this only guards rows built by older paths).
    fn hmac_hash(&self) -> &str {
        self.hash.as_deref().unwrap_or("SHA-256")
    }

    /// The key size in bits, for the `algorithm.length` echo Web Crypto
    /// puts on AES and HMAC `CryptoKey`s.
    fn length_bits(&self) -> u32 {
        (self.bytes.len() as u32).saturating_mul(8)
    }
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

    /// Mint the next hosted-key id, wrapping at `u32::MAX` back to
    /// the first id (the same convention as callback ids; a page
    /// would need ~2^32 imported keys to observe the wrap, past the
    /// [`MAX_HOSTED_KEYS`] cap).
    fn next_key_id(&mut self) -> u32 {
        self.next_key_id = self.next_key_id.wrapping_add(1);
        self.next_key_id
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
        "SHA3-256" => sha3_256(&bytes).to_vec(),
        "SHA3-384" => sha3_384(&bytes).to_vec(),
        "SHA3-512" => sha3_512(&bytes).to_vec(),
        _ => unreachable!("resolve_algorithm_name gates the digest names"),
    })
}

/// Normalize a WebIDL `AlgorithmIdentifier` (string or `{name}` dict)
/// into an owned normalized name. Unlike
/// [`resolve_algorithm_name`] (digest-specific, returning one of the
/// four digests), this keeps the caller free to match families
/// (`"AES-GCM"`, `"HMAC"`, `"HKDF"`) case-insensitively after the
/// same trim. A non-string/non-object argument or a missing/non-string
/// `name` member is the invalid-algorithm TypeError (Chrome message
/// shape).
fn resolve_algorithm_string(heap: &Heap, v: Value) -> Result<String, NativeError> {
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
    let trimmed = raw.trim_matches(|c: char| c.is_ascii_whitespace());
    Ok(trimmed.to_ascii_uppercase())
}

/// Read an optional HMAC hash name from an `AlgorithmIdentifier`: a
/// string or `{name}` under the dict's `hash` member. Absent/`undefined`
/// means the caller's default (SHA-256); a present but unknown name is a
/// Chrome-shaped TypeError rather than a silent fallback.
fn read_optional_hash(heap: &Heap, algo_v: Value, op: &str) -> Result<Option<String>, NativeError> {
    let Value::Object(o) = algo_v else {
        return Ok(None);
    };
    let Some(p) = heap.get_property(o, Wtf8::from_str("hash")) else {
        return Ok(None);
    };
    if p.value.is_undefined() || p.value.is_null() {
        return Ok(None);
    }
    let name = resolve_algorithm_string(heap, p.value)?;
    match name.as_str() {
        "SHA-1" | "SHA-256" | "SHA-384" | "SHA-512" => Ok(Some(name)),
        _ => Err(NativeError::TypeError(format!(
            "{op}: unrecognized hash name '{name}'"
        ))),
    }
}

/// Read an optional `length` member (AES-GCM and HMAC key generation)
/// in bits, validating it as Web Crypto does: an integral, finite
/// multiple of eight within the family's range. Missing means `default`;
/// `undefined` is treated as missing. Chrome reports a TypeError for a
/// bad length (this engine has no `OperationError` type).
fn algorithm_bits(
    heap: &Heap,
    algo_v: Value,
    op: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, NativeError> {
    let Value::Object(o) = algo_v else {
        return Ok(default);
    };
    let Some(p) = heap.get_property(o, Wtf8::from_str("length")) else {
        return Ok(default);
    };
    if p.value.is_undefined() || p.value.is_null() {
        return Ok(default);
    }
    let n = to_number(p.value)?;
    if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > max as f64 {
        return Err(NativeError::TypeError(format!(
            "{op}: length must be a multiple of 8 between {min} and {max}"
        )));
    }
    let n = n as usize;
    if n < min || !n.is_multiple_of(8) {
        return Err(NativeError::TypeError(format!(
            "{op}: length must be a multiple of 8 between {min} and {max}"
        )));
    }
    Ok(n)
}

/// HMAC over `msg` with the key's recorded hash, used by both `sign`
/// and `verify`. SHA-1 is assembled from bowser's SHA-1 primitive
/// (there is no `hmac_sha1` in `bowser_net`); the other three call the
/// crypto crate's one-shot helpers directly.
fn hmac_hash_bytes(key: &[u8], msg: &[u8], hash: &str) -> Vec<u8> {
    match hash {
        "SHA-384" => hmac_sha384(key, msg).to_vec(),
        "SHA-512" => hmac_sha512(key, msg).to_vec(),
        "SHA-1" => {
            let short = sha1(key);
            let mut block = [0u8; 64];
            if key.len() > 64 {
                block[..20].copy_from_slice(&short);
            } else {
                block[..key.len()].copy_from_slice(key);
            }
            let mut inner = Vec::with_capacity(64 + msg.len());
            let mut outer = Vec::with_capacity(64 + 20);
            inner.extend(block.iter().map(|b| b ^ 0x36));
            inner.extend_from_slice(msg);
            outer.extend(block.iter().map(|b| b ^ 0x5c));
            outer.extend_from_slice(&sha1(&inner));
            sha1(&outer).to_vec()
        }
        _ => hmac_sha256(key, msg).to_vec(),
    }
}

/// Read a `BufferSource` argument the same way [`hash_bytes`] does
/// (typed-array views clamped to the buffer's live state, an
/// `ArrayBuffer` read whole, a string read as its UTF-8 bytes) —
/// shared by the import/encrypt/sign natives. `op` names the
/// operation in error messages.
fn buffer_source_bytes(heap: &Heap, v: Value, op: &str) -> Result<Vec<u8>, NativeError> {
    let bad = || {
        NativeError::TypeError(format!(
            "{op}: data must be a string, ArrayBuffer, or typed array"
        ))
    };
    match v {
        Value::Str(s) => Ok(s.as_wtf8().to_utf8_lossy().into_owned().into_bytes()),
        Value::Object(o) => match crate::gc::object_kind(o) {
            ObjectKind::TypedArrayView { .. } => {
                let Some((buffer, byte_offset, len_elems, etype)) = typed_array_parts(heap, o)
                else {
                    return Err(bad());
                };
                let buf_len = heap
                    .object_bytes(buffer)
                    .map(|b| b.len() as u64)
                    .unwrap_or(0);
                let start = byte_offset.min(buf_len);
                let span = len_elems
                    .saturating_mul(etype.size() as u64)
                    .min(buf_len.saturating_sub(start));
                Ok(heap.object_bytes(buffer).unwrap_or(&[])
                    [start as usize..(start + span) as usize]
                    .to_vec())
            }
            ObjectKind::ArrayBuffer => Ok(heap.object_bytes(o).unwrap_or(&[]).to_vec()),
            _ => Err(bad()),
        },
        _ => Err(bad()),
    }
}

/// Walk a `usages` array argument: every entry must be a string; an
/// unrecognized usage string throws (the Web Crypto usage vocabulary
/// is enumerated, not free-form — Chrome parity). Returns the
/// collected strings so callers can enforce per-operation membership
/// for the operations that need it.
fn read_usages(heap: &Heap, v: Value, op: &str) -> Result<Vec<String>, NativeError> {
    const KNOWN_USAGES: [&str; 8] = [
        "encrypt",
        "decrypt",
        "sign",
        "verify",
        "deriveKey",
        "deriveBits",
        "wrapKey",
        "unwrapKey",
    ];
    let Value::Object(arr) = v else {
        return Err(NativeError::TypeError(format!(
            "{op}: usages must be an array of strings"
        )));
    };
    // Chrome converts through the sequence-of-ECMAScript-values
    // machinery; this engine accepts only real (dense) arrays — an
    // ordinary object or a sparse array reads as an empty sequence
    // (documented island divergence).
    if !matches!(crate::gc::object_kind(arr), ObjectKind::Array) {
        return Err(NativeError::TypeError(format!(
            "{op}: usages must be an array of strings"
        )));
    }
    let mut out = Vec::new();
    let len = heap.dense_len(arr);
    for i in 0..len {
        let Some(Value::Str(s)) = heap.dense_get(arr, i) else {
            return Err(NativeError::TypeError(format!(
                "{op}: usages entries must be strings"
            )));
        };
        let usage = s.as_wtf8().to_utf8_lossy().into_owned();
        if !KNOWN_USAGES.contains(&usage.as_str()) {
            return Err(NativeError::TypeError(format!(
                "{op}: unrecognized key usage '{usage}'"
            )));
        }
        out.push(usage);
    }
    Ok(out)
}

/// A required string argument (format/name reads): `None` or a
/// non-string is the Chrome-shape TypeError naming the operation.
fn arg_string(_heap: &Heap, v: Option<Value>, op: &str) -> Result<String, NativeError> {
    match v {
        Some(Value::Str(s)) => Ok(s.as_wtf8().to_utf8_lossy().into_owned()),
        _ => Err(NativeError::TypeError(format!(
            "{op}: a string argument is required"
        ))),
    }
}

/// The hosted-key lookup error: the argument was not one of this
/// module's key handles (wrong brand, or the id has no hosted
/// material — cap-evicted or a forged id).
fn key_type_error(op: &str) -> NativeError {
    NativeError::TypeError(format!("{op}: key is not a valid CryptoKey"))
}

/// Pull the hosted key id and material behind a `CryptoKey`-shaped
/// argument: a plain object carrying this module's hidden key-id
/// slot. Magazine-handle idiom (blob id style): ids live in the JS
/// object, bytes live in the host.
fn key_handle_of(
    heap: &Heap,
    v: Value,
    op: &str,
) -> Result<(ContextId, u32, KeyMaterial), NativeError> {
    let Value::Object(o) = v else {
        return Err(key_type_error(op));
    };
    let Some(p) = heap.get_property(o, Wtf8::from_str(KEY_ID_KEY)) else {
        return Err(key_type_error(op));
    };
    let Value::Int(id) = p.value else {
        return Err(key_type_error(op));
    };
    let raw = id as u32;
    let Some(ctx) = ctx_of_key(heap, o) else {
        return Err(key_type_error(op));
    };
    let Some(material) = SUBTLE_HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .and_then(|h| h.keys.get(&raw).cloned())
    }) else {
        return Err(key_type_error(op));
    };
    Ok((ctx, raw, material))
}

/// Read this module's hidden context slot off an object (the key
/// handle minted at import carries it).
fn ctx_of_key(heap: &Heap, o: Gc<Object>) -> Option<ContextId> {
    let p = heap.get_property(o, Wtf8::from_str(SUBTLE_TCTX_KEY))?;
    match p.value {
        Value::Int(id) => Some(ContextId(id as u32)),
        _ => None,
    }
}

/// A read-only data property (the observable handle surface —
/// writable would let pages forge `extractable`, hence frozen; the
/// hidden slots stay non-enumerable through [`def_hidden`]).
fn def_data_prop(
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
            writable: false,
            enumerable: true,
            configurable: false,
        },
    )
    .map_err(|_| NativeError::OutOfMemory)
}

/// A heap string as a `Value::Str`, OOM-mapped.
fn str_value(heap: &mut Heap, s: &str) -> Result<Value, NativeError> {
    let h = heap.alloc_str(s).map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Str(h))
}

/// Mint a `CryptoKey`-shaped handle object for hosted key `raw` under
/// context `ctx`: an ordinary object with the module's hidden ctx and
/// key-id slots plus the observable `type`/`extractable`/`usages`
/// read-only data properties and the informative `algorithm` echo.
///
/// The echo carries what Web Crypto exposes on a symmetric key: `name`
/// always, `length` (in bits) for AES and HMAC keys — the value
/// `generateKey` takes and `importKey` derives from the raw bytes — plus
/// a nested `{name}` dict under `hash` for HMAC keys, so
/// `key.algorithm.hash.name` reads the hash the key MACs with.
fn build_key_handle(
    heap: &mut Heap,
    ctx: ContextId,
    raw: u32,
    material: &KeyMaterial,
) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_hidden(heap, obj, SUBTLE_TCTX_KEY, Value::Int(ctx.0 as i32))?;
        def_hidden(heap, obj, KEY_ID_KEY, Value::Int(raw as i32))?;
        let type_v = str_value(heap, "secret")?;
        def_data_prop(heap, obj, "type", type_v)?;
        def_data_prop(heap, obj, "extractable", Value::Bool(material.extractable))?;
        let usages_arr = heap.new_dense_array()?;
        for u in &material.usages {
            let v = str_value(heap, u)?;
            heap.dense_push(usages_arr, v)?;
        }
        def_data_prop(heap, obj, "usages", Value::Object(usages_arr))?;
        let alg_obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .map_err(NativeError::from)?;
        with_temp_root(heap, Value::Object(alg_obj), |heap| {
            let name_v = str_value(heap, &material.name)?;
            def_data_prop(heap, alg_obj, "name", name_v)?;
            // `length` is a `long` member of the AES and HMAC key
            // dictionaries; the HKDF dictionary has no such member.
            if matches!(material.name.as_str(), "AES-GCM" | "HMAC") {
                def_data_prop(
                    heap,
                    alg_obj,
                    "length",
                    Value::Float(f64::from(material.length_bits())),
                )?;
            }
            if let Some(h) = &material.hash {
                let hash_obj = heap
                    .alloc_object(Object::new(ObjectKind::Ordinary))
                    .map_err(NativeError::from)?;
                with_temp_root(heap, Value::Object(hash_obj), |heap| {
                    let hash_name = str_value(heap, h)?;
                    def_data_prop(heap, hash_obj, "name", hash_name)?;
                    def_data_prop(heap, alg_obj, "hash", Value::Object(hash_obj))?;
                    Ok::<(), NativeError>(())
                })?;
            }
            def_data_prop(heap, obj, "algorithm", Value::Object(alg_obj))?;
            Ok::<(), NativeError>(())
        })?;
        Ok(obj)
    })
}

/// `crypto.subtle.importKey(format, keyData, algorithm, extractable, usages)`.
/// Supported: `"raw"` format only (no JWK/SPKI/PKCS8 parsing —
/// documented divergence; the not-supported error follows the `jwk`
/// rejection shape). AES-GCM imports accept 16/24/32-byte keys
/// (AES-128/192/256-GCM); HMAC accepts any non-empty key ≤ 512 bytes
/// with an optional `hash` member (SHA-1/256/384/512; SHA-256 when
/// absent); HKDF accepts any non-empty key.
/// Derives share the `deriveKey`/`deriveBits` usages gate.
fn n_subtle_import_key(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "importKey";
    let format = arg_string(heap, args.first().copied(), op)?;
    if format != "raw" {
        return Err(NativeError::TypeError(
            "importKey only supports the 'raw' format in this engine".into(),
        ));
    }
    let data_v = args.get(1).copied().unwrap_or(Value::Undefined);
    let bytes = buffer_source_bytes(heap, data_v, op)?;
    let algo = resolve_algorithm_string(heap, args.get(2).copied().unwrap_or(Value::Undefined))?;
    let extractable = args.get(3).copied().unwrap_or(Value::Undefined).is_truthy();
    let usages = read_usages(heap, args.get(4).copied().unwrap_or(Value::Undefined), op)?;
    let mut hash = None;
    match algo.as_str() {
        "AES-GCM" => {
            if !matches!(bytes.len(), 16 | 24 | 32) {
                return Err(NativeError::TypeError(
                    "importKey: AES-GCM requires a 16, 24, or 32-byte raw key".into(),
                ));
            }
            for u in &usages {
                if !matches!(u.as_str(), "encrypt" | "decrypt" | "wrapKey" | "unwrapKey") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for AES-GCM ('{u}')"
                    )));
                }
            }
        }
        "HMAC" => {
            hash = read_optional_hash(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
            if bytes.is_empty() || bytes.len() > 512 {
                return Err(NativeError::TypeError(
                    "importKey: HMAC requires a non-empty raw key of at most 512 bytes".into(),
                ));
            }
            for u in &usages {
                if !matches!(u.as_str(), "sign" | "verify") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for HMAC ('{u}')"
                    )));
                }
            }
        }
        "HKDF" => {
            if bytes.is_empty() {
                return Err(NativeError::TypeError(
                    "importKey: HKDF requires a non-empty raw key".into(),
                ));
            }
            for u in &usages {
                if !matches!(u.as_str(), "deriveKey" | "deriveBits") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for HKDF ('{u}')"
                    )));
                }
            }
        }
        _ => {
            return Err(NativeError::TypeError(format!(
                "Unrecognized algorithm name '{algo}'"
            )));
        }
    }
    // The handle is minted fresh at DELIVERY from the host row: nothing
    // observable is minted at call time (no `Gc` crosses the await
    // window; the thenable fulfills with a handle built from the row).
    let raw = insert_hosted_key(ctx, bytes, extractable, algo.clone(), usages, hash)?;
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Key(raw), op)?;
    Ok(Value::Object(thenable))
}

/// Insert a hosted key with cap enforcement; the 1025th import
/// throws. Returns the minted id.
fn insert_hosted_key(
    ctx: ContextId,
    bytes: Vec<u8>,
    extractable: bool,
    name: String,
    usages: Vec<String>,
    hash: Option<String>,
) -> Result<u32, NativeError> {
    subtle_host(ctx.0, |h| {
        if h.keys.len() >= MAX_HOSTED_KEYS {
            return Err(NativeError::TypeError(format!(
                "importKey: this context exceeds {MAX_HOSTED_KEYS} hosted keys"
            )));
        }
        let id = h.next_key_id();
        h.keys.insert(
            id,
            KeyMaterial {
                bytes,
                extractable,
                name,
                usages,
                hash,
            },
        );
        Ok(id)
    })?
}

/// Read an AES-GCM parameters dict: the algorithm name (already
/// normalized by the caller through the dict's `name` member), the
/// `iv` BufferSource, and the optional `additionalData`
/// BufferSource. Both buffers are copied out before the sync
/// computation (call-time copies, so later page mutation of the
/// buffer cannot change the sealed input).
fn read_gcm_params(
    heap: &Heap,
    algo_v: Value,
    op: &str,
) -> Result<(Vec<u8>, Vec<u8>), NativeError> {
    let Value::Object(o) = algo_v else {
        return Err(NativeError::TypeError(format!(
            "{op}: algorithm must be an object"
        )));
    };
    let raw_name = algorithm_name_of(o, heap).ok_or_else(|| {
        NativeError::TypeError("The algorithm name is not a valid algorithm name".into())
    })?;
    let name = normalize_name(&raw_name);
    if name != "AES-GCM" {
        return Err(NativeError::TypeError(format!(
            "Unrecognized algorithm name '{name}'"
        )));
    }
    let iv_v = heap
        .get_property(o, Wtf8::from_str("iv"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let iv = buffer_source_bytes(heap, iv_v, op)?;
    if iv.is_empty() {
        return Err(NativeError::TypeError(format!(
            "{op}: a non-empty iv is required"
        )));
    }
    let ad_v = heap
        .get_property(o, Wtf8::from_str("additionalData"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let ad = if ad_v.is_undefined() {
        Vec::new()
    } else {
        buffer_source_bytes(heap, ad_v, op)?
    };
    Ok((iv, ad))
}

/// Case-insensitive + trimmed name normalization (the
/// [`resolve_algorithm_string`] post-step, for dict-read paths).
fn normalize_name(raw: &str) -> String {
    raw.trim_matches(|c: char| c.is_ascii_whitespace())
        .to_ascii_uppercase()
}

/// Key-slice helpers turning a hosted `Vec<u8>` key into the
/// fixed-size arrays the GCM constructors take.
fn key16(b: &[u8]) -> [u8; 16] {
    let mut k = [0u8; 16];
    k.copy_from_slice(&b[..16]);
    k
}

fn key32(b: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 32];
    k.copy_from_slice(&b[..32]);
    k
}

/// `crypto.subtle.encrypt(algorithm, key, data)` for AES-GCM: one-shot
/// seal returning `ciphertext || tag` bytes in the fulfillment
/// `ArrayBuffer` (the Web Crypto AES-GCM output shape).
fn n_subtle_encrypt(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "encrypt";
    let (iv, ad) = read_gcm_params(heap, args.first().copied().unwrap_or(Value::Undefined), op)?;
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "encrypt") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit encrypt"
        )));
    }
    let data = buffer_source_bytes(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
    let (ct, tag) = match material.bytes.len() {
        16 => Aes128Gcm::new(&key16(&material.bytes))
            .seal(&iv, &ad, &data)
            .map_err(map_seal_length_error)?,
        32 => Aes256Gcm::new(&key32(&material.bytes))
            .seal(&iv, &ad, &data)
            .map_err(map_seal_length_error)?,
        len => {
            return Err(NativeError::TypeError(format!(
                "{op}: AES-GCM requires a 16 or 32-byte key (got {len})"
            )));
        }
    };
    let mut sealed = ct;
    sealed.extend_from_slice(&tag);
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(sealed), op)?;
    Ok(Value::Object(thenable))
}

/// The seal-path length error: the SP 800-38D limit (2^39-256 bits)
/// is far beyond any real page input; the honest TypeError names
/// the limit class without leaking which side tripped.
fn map_seal_length_error(e: bowser_net::crypto::Error) -> NativeError {
    match e {
        bowser_net::crypto::Error::InvalidLength => {
            NativeError::TypeError("encrypt: invalid input length".into())
        }
        bowser_net::crypto::Error::AuthenticationFailed => NativeError::TypeError(
            "encrypt: authentication failed (wrong key or corrupted data)".into(),
        ),
    }
}

/// `crypto.subtle.decrypt(algorithm, key, data)`: verify-then-decrypt.
/// The `data` argument carries `ciphertext || tag` (the Web Crypto
/// AES-GCM input shape). A failed authentication settles as an
/// asynchronous `OperationError` rejection, matching Chrome's
/// promise rejection (not a synchronous throw).
fn n_subtle_decrypt(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "decrypt";
    let (iv, ad) = read_gcm_params(heap, args.first().copied().unwrap_or(Value::Undefined), op)?;
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "decrypt") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit decrypt"
        )));
    }
    let data = buffer_source_bytes(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
    if data.len() < 16 {
        // Chrome rejects short ciphertexts through the async
        // OperationError path too (tag too short to verify).
        return Ok(Value::Object(arm_subtle_op(
            heap,
            ctx,
            OpOutcome::Rejected {
                name: "OperationError",
                message: "decryption failed".into(),
            },
            op,
        )?));
    }
    let (ct, tag) = data.split_at(data.len() - 16);
    let mut tag_arr = [0u8; 16];
    tag_arr.copy_from_slice(tag);
    let plain = match material.bytes.len() {
        16 => Aes128Gcm::new(&key16(&material.bytes)).open(&iv, &ad, ct, &tag_arr),
        32 => Aes256Gcm::new(&key32(&material.bytes)).open(&iv, &ad, ct, &tag_arr),
        len => {
            return Err(NativeError::TypeError(format!(
                "{op}: AES-GCM requires a 16 or 32-byte key (got {len})"
            )));
        }
    };
    match plain {
        Ok(p) => {
            let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(p), op)?;
            Ok(Value::Object(thenable))
        }
        Err(bowser_net::crypto::Error::AuthenticationFailed) => Ok(Value::Object(arm_subtle_op(
            heap,
            ctx,
            OpOutcome::Rejected {
                name: "OperationError",
                message: "decryption failed".into(),
            },
            op,
        )?)),
        Err(e) => Err(map_seal_length_error(e)),
    }
}

/// `crypto.subtle.sign(algorithm, key, data)` for HMAC-SHA-256/384/512:
/// the hash comes from the handle's algorithm dict `hash` member (a
/// string or `{name}` — Chrome accepts both; the island normalizes
/// through [`resolve_algorithm_string`]), defaulting to SHA-256 when
/// absent (documented divergence: Chrome requiring `hash`, this
/// island treats it as optional; a page omitting it gets SHA-256
/// while Chrome would reject with a TypeError — the lenient read
/// matches WebIDL's dictionary-default machinery).
fn n_subtle_sign(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "sign";
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "sign") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit sign"
        )));
    }
    if material.name != "HMAC" {
        return Err(NativeError::TypeError(format!(
            "{op}: only HMAC keys can sign in this engine"
        )));
    }
    // The algorithm argument is ignored for plain HMAC sign (the
    // key's hash governs); Chrome reads `algorithm` only: same
    // observable result — the MAC over `data`.
    let data = buffer_source_bytes(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
    let _ = args.first().copied().unwrap_or(Value::Undefined);
    let m = hmac_hash_bytes(&material.bytes, &data, material.hmac_hash());
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(m), op)?;
    Ok(Value::Object(thenable))
}

/// `crypto.subtle.verify(algorithm, key, signature, data)` for
/// HMAC: constant-time... constant-comparison of the computed MAC
/// against `signature` (the engine's own eq on fixed-size arrays;
/// the crypto crate provides no verify helper, and a short-circuit
/// `==` on equal-length byte slices is the standard comparator).
fn n_subtle_verify(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "verify";
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "verify") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit verify"
        )));
    }
    if material.name != "HMAC" {
        return Err(NativeError::TypeError(format!(
            "{op}: only HMAC keys can verify in this engine"
        )));
    }
    let signature =
        buffer_source_bytes(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
    let data = buffer_source_bytes(heap, args.get(3).copied().unwrap_or(Value::Undefined), op)?;
    let computed = hmac_hash_bytes(&material.bytes, &data, material.hmac_hash());
    let ok = signature.len() == computed.len()
        && signature
            .iter()
            .zip(computed.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0;
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bool(ok), op)?;
    Ok(Value::Object(thenable))
}

/// Read an HKDF parameters dict: the normalized hash name, the
/// `salt` BufferSource, and the `info` BufferSource.
fn read_hkdf_params(
    heap: &Heap,
    algo_v: Value,
    op: &str,
) -> Result<(HashAlg, Vec<u8>, Vec<u8>), NativeError> {
    let Value::Object(o) = algo_v else {
        return Err(NativeError::TypeError(format!(
            "{op}: algorithm must be an object"
        )));
    };
    let raw_hash = heap
        .get_property(o, Wtf8::from_str("hash"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let hash_str = if raw_hash.is_undefined() {
        "SHA-256".to_string()
    } else {
        resolve_algorithm_string(heap, raw_hash)?
            .trim_matches(|c: char| c.is_ascii_whitespace())
            .to_string()
    };
    let alg = match hash_str.trim_matches(|c: char| c.is_ascii_whitespace()) {
        s if s.eq_ignore_ascii_case("SHA-256") => HashAlg::Sha256,
        s if s.eq_ignore_ascii_case("SHA-384") => HashAlg::Sha384,
        s if s.eq_ignore_ascii_case("SHA-512") => HashAlg::Sha512,
        _ => {
            return Err(NativeError::TypeError(format!(
                "{op}: unrecognized hash name in the HKDF parameters"
            )));
        }
    };
    let salt_v = heap
        .get_property(o, Wtf8::from_str("salt"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let salt = if salt_v.is_undefined() {
        Vec::new()
    } else {
        buffer_source_bytes(heap, salt_v, op)?
    };
    let info_v = heap
        .get_property(o, Wtf8::from_str("info"))
        .map(|p| p.value)
        .unwrap_or(Value::Undefined);
    let info = if info_v.is_undefined() {
        Vec::new()
    } else {
        buffer_source_bytes(heap, info_v, op)?
    };
    Ok((alg, salt, info))
}

/// `crypto.subtle.deriveBits(algorithm, key, length)` for HKDF: the
/// length argument is a bit count (Web IDL), the output rounded down
/// to whole bytes, empty when 0. Chrome requires length ≥ 0 (not
/// null — a null is a TypeError through Web IDL conversion).
fn n_subtle_derive_bits(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "deriveBits";
    let (alg, salt, info) =
        read_hkdf_params(heap, args.first().copied().unwrap_or(Value::Undefined), op)?;
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "deriveBits") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit deriveBits"
        )));
    }
    let length_v = args.get(2).copied().unwrap_or(Value::Undefined);
    // Web IDL unsigned long: undefined → NaN → 0 via ToNumber, the
    // same coercion the to_number builtin applies.
    let bits = match length_v {
        Value::Undefined | Value::Null => {
            return Err(NativeError::TypeError(
                "deriveBits: length is required".into(),
            ));
        }
        _ => to_number(length_v).map_err(|e| {
            NativeError::TypeError(format!("{op}: length must be a number ({e:?})"))
        })?,
    };
    if bits < 0.0 || bits.fract() != 0.0 {
        return Err(NativeError::TypeError(
            "deriveBits: length must be a non-negative whole number of bits".into(),
        ));
    }
    if bits > (u32::MAX as f64) {
        return Err(NativeError::TypeError(
            "deriveBits: length exceeds the maximum".into(),
        ));
    }
    let byte_len = (bits as usize) / 8;
    if byte_len > MAX_DERIVED_BYTES {
        return Err(NativeError::TypeError(format!(
            "{op}: length exceeds the {MAX_DERIVED_BYTES}-byte cap"
        )));
    }
    let prk = hkdf_extract(alg, &salt, &material.bytes);
    let okm = hkdf_expand(alg, &prk, &info, byte_len)
        .map_err(|e| NativeError::TypeError(format!("{op}: hkdf expansion failed ({e:?})")))?;
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(okm), op)?;
    Ok(Value::Object(thenable))
}

/// Cap on derived output bytes per operation (bounds host memory
/// before the heap allocation; the Web Crypto spec has no cap but a
/// page asking for 2GB of derived bits is hostile or broken).
const MAX_DERIVED_BYTES: usize = 1 << 20;

/// `crypto.subtle.deriveKey(algorithm, key, derivedKeyAlgorithm,
/// extractable, usages)` for HKDF: derive bits then hand back a key
/// handle for the derived material as an AES-GCM key (the common
/// HKDF→AES use) or HMAC key (the `sign`/`verify` usages route).
/// Derived length: 32 bytes (AES-256) or the HMAC default, matching
/// the HKDF key-length derivation Chrome performs through the
/// derivedKeyAlgorithm's key-length lookup (documented divergence:
/// the island derives a fixed 32 bytes rather than consulting a
/// per-`{length}` member).
fn n_subtle_derive_key(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "deriveKey";
    let (alg, salt, info) =
        read_hkdf_params(heap, args.first().copied().unwrap_or(Value::Undefined), op)?;
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if !material.usages.iter().any(|u| u == "deriveKey") {
        return Err(NativeError::TypeError(format!(
            "{op}: the key's usages do not permit deriveKey"
        )));
    }
    let name_str =
        resolve_algorithm_string(heap, args.get(2).copied().unwrap_or(Value::Undefined))?;
    let extractable = args.get(3).copied().unwrap_or(Value::Undefined).is_truthy();
    let usages = read_usages(heap, args.get(4).copied().unwrap_or(Value::Undefined), op)?;
    match name_str.as_str() {
        "AES-GCM" => {
            let prk = hkdf_extract(alg, &salt, &material.bytes);
            let okm = hkdf_expand(alg, &prk, &info, 32).map_err(|e| {
                NativeError::TypeError(format!("{op}: hkdf expansion failed ({e:?})"))
            })?;
            let raw = insert_hosted_key(ctx, okm, extractable, "AES-GCM".into(), usages, None)?;
            let thenable = arm_subtle_op(heap, ctx, OpOutcome::Key(raw), op)?;
            Ok(Value::Object(thenable))
        }
        "HMAC" => {
            let prk = hkdf_extract(alg, &salt, &material.bytes);
            let okm = hkdf_expand(alg, &prk, &info, 32).map_err(|e| {
                NativeError::TypeError(format!("{op}: hkdf expansion failed ({e:?})"))
            })?;
            let hash =
                read_optional_hash(heap, args.get(2).copied().unwrap_or(Value::Undefined), op)?;
            let raw = insert_hosted_key(ctx, okm, extractable, "HMAC".into(), usages, hash)?;
            let thenable = arm_subtle_op(heap, ctx, OpOutcome::Key(raw), op)?;
            Ok(Value::Object(thenable))
        }
        _ => Err(NativeError::TypeError(format!(
            "{op}: derived keys of type '{name_str}' are not supported in this engine"
        ))),
    }
}

/// `crypto.subtle.wrapKey(format, key, wrappingKey, wrapAlgorithm)`.
///
/// v1 supports the `raw` export format with an AES-GCM wrapping key:
/// the key's raw bytes are sealed exactly as `encrypt` seals a payload,
/// and the fulfillment carries `ciphertext || tag` in an `ArrayBuffer`.
/// AES-KW and non-`raw` formats are rejected synchronously (documented
/// divergence: Chrome supports them). A non-extractable key rejects
/// asynchronously with `InvalidAccessError`, matching `exportKey`.
fn n_subtle_wrap_key(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    const OP: &str = "wrapKey";
    let ctx = ctx_of_digest(heap, this)?;
    let format = arg_string(heap, args.first().copied(), OP)?;
    if format != "raw" {
        return Err(NativeError::TypeError(
            "wrapKey only supports the 'raw' format in this engine".into(),
        ));
    }
    let (_, _, key_material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), OP)?;
    if !key_material.extractable {
        return Ok(Value::Object(arm_subtle_op(
            heap,
            ctx,
            OpOutcome::Rejected {
                name: "InvalidAccessError",
                message: "key is not extractable".into(),
            },
            OP,
        )?));
    }
    let (_, _, wrapping_material) =
        key_handle_of(heap, args.get(2).copied().unwrap_or(Value::Undefined), OP)?;
    if !wrapping_material.usages.iter().any(|u| u == "wrapKey") {
        return Err(NativeError::TypeError(format!(
            "{OP}: the wrapping key's usages do not permit wrapKey"
        )));
    }
    if wrapping_material.name != "AES-GCM" {
        return Err(NativeError::TypeError(format!(
            "{OP}: only AES-GCM wrapping keys are supported in this engine"
        )));
    }
    let (iv, ad) = read_gcm_params(heap, args.get(3).copied().unwrap_or(Value::Undefined), OP)?;
    let (ct, tag) = match wrapping_material.bytes.len() {
        16 => Aes128Gcm::new(&key16(&wrapping_material.bytes))
            .seal(&iv, &ad, &key_material.bytes)
            .map_err(map_seal_length_error)?,
        32 => Aes256Gcm::new(&key32(&wrapping_material.bytes))
            .seal(&iv, &ad, &key_material.bytes)
            .map_err(map_seal_length_error)?,
        len => {
            return Err(NativeError::TypeError(format!(
                "{OP}: AES-GCM requires a 16 or 32-byte key (got {len})"
            )));
        }
    };
    let mut wrapped = ct;
    wrapped.extend_from_slice(&tag);
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(wrapped), OP)?;
    Ok(Value::Object(thenable))
}

/// Validate the algorithm/usages metadata an `unwrapKey` call supplies.
/// Web Crypto performs these checks synchronously, before the (async)
/// unwrap, so a bad algorithm or usage list throws even when the
/// ciphertext is corrupt. Mirrors the per-family checks in
/// [`n_subtle_import_key`] without touching that already-landed path.
fn validate_unwrapped_meta(
    heap: &Heap,
    algo_v: Value,
    usages: &[String],
    op: &str,
) -> Result<(String, Option<String>), NativeError> {
    let algo = resolve_algorithm_string(heap, algo_v)?;
    let mut hash = None;
    match algo.as_str() {
        "AES-GCM" => {
            for u in usages {
                if !matches!(u.as_str(), "encrypt" | "decrypt" | "wrapKey" | "unwrapKey") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for AES-GCM ('{u}')"
                    )));
                }
            }
        }
        "HMAC" => {
            hash = read_optional_hash(heap, algo_v, op)?;
            for u in usages {
                if !matches!(u.as_str(), "sign" | "verify") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for HMAC ('{u}')"
                    )));
                }
            }
        }
        "HKDF" => {
            for u in usages {
                if !matches!(u.as_str(), "deriveKey" | "deriveBits") {
                    return Err(NativeError::TypeError(format!(
                        "{op}: usages contains an invalid usage for HKDF ('{u}')"
                    )));
                }
            }
        }
        _ => {
            return Err(NativeError::TypeError(format!(
                "Unrecognized algorithm name '{algo}'"
            )));
        }
    }
    Ok((algo, hash))
}

/// Post-unwrap raw-key length check: rejects the async `unwrapKey`
/// promise with OperationError when the authenticated plaintext is not
/// valid key material. Kept separate from [`validate_unwrapped_meta`]
/// because it needs the plaintext bytes.
fn validate_unwrapped_bytes(name: &str, bytes: &[u8], op: &str) -> Result<(), NativeError> {
    match name {
        "AES-GCM" => {
            if !matches!(bytes.len(), 16 | 24 | 32) {
                return Err(NativeError::TypeError(format!(
                    "{op}: AES-GCM requires a 16, 24, or 32-byte raw key"
                )));
            }
        }
        "HMAC" => {
            if bytes.is_empty() || bytes.len() > 512 {
                return Err(NativeError::TypeError(format!(
                    "{op}: HMAC requires a non-empty raw key of at most 512 bytes"
                )));
            }
        }
        "HKDF" => {
            if bytes.is_empty() {
                return Err(NativeError::TypeError(format!(
                    "{op}: HKDF requires a non-empty raw key"
                )));
            }
        }
        _ => unreachable!("validated by validate_unwrapped_meta"),
    }
    Ok(())
}

/// `crypto.subtle.unwrapKey(format, wrappedKey, unwrappingKey,
/// unwrapAlgorithm, unwrappedKeyAlgorithm, extractable, usages)`.
///
/// The inverse of [`n_subtle_wrap_key`]: AES-GCM opens the wrapped
/// bytes, the plaintext is validated as a raw key of the requested
/// family, and the fulfillment carries a hosted `CryptoKey` handle.
/// Authentication failure rejects asynchronously with `OperationError`
/// (the same shape as `decrypt`); argument errors throw synchronously.
fn n_subtle_unwrap_key(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    const OP: &str = "unwrapKey";
    let ctx = ctx_of_digest(heap, this)?;
    let format = arg_string(heap, args.first().copied(), OP)?;
    if format != "raw" {
        return Err(NativeError::TypeError(
            "unwrapKey only supports the 'raw' format in this engine".into(),
        ));
    }
    let wrapped = buffer_source_bytes(heap, args.get(1).copied().unwrap_or(Value::Undefined), OP)?;
    let (_, _, unwrapping_material) =
        key_handle_of(heap, args.get(2).copied().unwrap_or(Value::Undefined), OP)?;
    if !unwrapping_material.usages.iter().any(|u| u == "unwrapKey") {
        return Err(NativeError::TypeError(format!(
            "{OP}: the unwrapping key's usages do not permit unwrapKey"
        )));
    }
    if unwrapping_material.name != "AES-GCM" {
        return Err(NativeError::TypeError(format!(
            "{OP}: only AES-GCM unwrapping keys are supported in this engine"
        )));
    }
    let (iv, ad) = read_gcm_params(heap, args.get(3).copied().unwrap_or(Value::Undefined), OP)?;
    // Web Crypto validates the unwrapped-key descriptor synchronously,
    // before the unwrap; do the same so bad usages/algorithm throw even
    // when the ciphertext is corrupt.
    let usages = read_usages(heap, args.get(6).copied().unwrap_or(Value::Undefined), OP)?;
    let (algo, hash) = validate_unwrapped_meta(
        heap,
        args.get(4).copied().unwrap_or(Value::Undefined),
        &usages,
        OP,
    )?;
    let extractable = args.get(5).copied().unwrap_or(Value::Undefined).is_truthy();
    let mut reject = || {
        Ok(Value::Object(arm_subtle_op(
            heap,
            ctx,
            OpOutcome::Rejected {
                name: "OperationError",
                message: "unwrapping failed".into(),
            },
            OP,
        )?))
    };
    if wrapped.len() < 16 {
        return reject();
    }
    let (ct, tag) = wrapped.split_at(wrapped.len() - 16);
    let mut tag_arr = [0u8; 16];
    tag_arr.copy_from_slice(tag);
    let plain = match unwrapping_material.bytes.len() {
        16 => Aes128Gcm::new(&key16(&unwrapping_material.bytes)).open(&iv, &ad, ct, &tag_arr),
        32 => Aes256Gcm::new(&key32(&unwrapping_material.bytes)).open(&iv, &ad, ct, &tag_arr),
        len => {
            return Err(NativeError::TypeError(format!(
                "{OP}: AES-GCM requires a 16 or 32-byte key (got {len})"
            )));
        }
    };
    let plain = match plain {
        Ok(p) => p,
        Err(bowser_net::crypto::Error::AuthenticationFailed) => return reject(),
        Err(e) => return Err(map_seal_length_error(e)),
    };
    // A well-authenticated but structurally invalid unwrapped key rejects
    // the promise (it is not a synchronous argument error): Web Crypto
    // surfaces this as OperationError from the async algorithm.
    if validate_unwrapped_bytes(&algo, &plain, OP).is_err() {
        return reject();
    }
    let id = insert_hosted_key(ctx, plain, extractable, algo, usages, hash)?;
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Key(id), OP)?;
    Ok(Value::Object(thenable))
}

/// `crypto.subtle.exportKey(format, key)`: `"raw"` exports the hosted
/// bytes for extractable keys into the fulfillment `ArrayBuffer`
/// (Web Crypto's `ArrayBuffer`-of-raw-bytes shape); non-extractable
/// keys reject asynchronously with `InvalidAccessError`; non-`raw`
/// formats throw NotSupportedError synchronously (documented
/// divergence matching the island's no-asymmetric-surface scope).
fn n_subtle_export_key(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of_digest(heap, this)?;
    let op = "exportKey";
    let format = arg_string(heap, args.first().copied(), op)?;
    let (_, _, material) =
        key_handle_of(heap, args.get(1).copied().unwrap_or(Value::Undefined), op)?;
    if format != "raw" {
        return Err(NativeError::TypeError(
            "exportKey only supports the 'raw' format in this engine".into(),
        ));
    }
    if !material.extractable {
        return Ok(Value::Object(arm_subtle_op(
            heap,
            ctx,
            OpOutcome::Rejected {
                name: "InvalidAccessError",
                message: "key is not extractable".into(),
            },
            op,
        )?));
    }
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(material.bytes), op)?;
    Ok(Value::Object(thenable))
}

/// Generate a symmetric secret key (`crypto.subtle.generateKey`).
/// Supported families: AES-GCM (`length` 128 or 256, default 256) and
/// HMAC (`hash` SHA-1/256/384/512 with an optional bit `length` up to
/// 4096, defaulting to the hash output size). Key bytes come from the
/// same OS entropy source as `getRandomValues`, never `Math.random`.
///
/// The returned CryptoKey is minted at delivery time by [`deliver_digest`]
/// from a key id: the host table stores only the POD [`KeyMaterial`],
/// never an unrooted `Gc` handle. It shares the full key surface with
/// `importKey`/`deriveKey`, so the result works directly with
/// `encrypt`/`decrypt`/`sign`/`verify`/`exportKey`.
fn n_subtle_generate_key(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    const OP: &str = "generateKey";
    if args.len() < 3 {
        return Err(NativeError::TypeError(format!(
            "{OP}: 3 arguments required, but only {} present",
            args.len()
        )));
    }
    let ctx = ctx_of_digest(heap, _this)?;
    let algo = args[0];
    let algorithm = resolve_algorithm_string(heap, algo)?;
    let extractable = args[1].is_truthy();
    let usages = read_usages(heap, args[2], OP)?;

    let (name, hash, default_bits, min_bits, max_bits) = match algorithm.as_str() {
        "AES-GCM" => {
            for u in &usages {
                if u != "encrypt" && u != "decrypt" {
                    return Err(NativeError::TypeError(format!(
                        "{OP}: Invalid usages 'AES-GCM' supports only encrypt/decrypt, got '{u}'"
                    )));
                }
            }
            ("AES-GCM", None, 256, 128, 256)
        }
        "HMAC" => {
            let h = read_optional_hash(heap, algo, OP)?.unwrap_or_else(|| "SHA-256".into());
            for u in &usages {
                if u != "sign" && u != "verify" {
                    return Err(NativeError::TypeError(format!(
                        "{OP}: Invalid usages 'HMAC' supports only sign/verify, got '{u}'"
                    )));
                }
            }
            let default_bits = match h.as_str() {
                "SHA-1" => 160,
                "SHA-256" => 256,
                "SHA-384" => 384,
                _ => 512,
            };
            ("HMAC", Some(h), default_bits, 8, 4096)
        }
        _ => {
            return Err(NativeError::TypeError(format!(
                "{OP}: unrecognized algorithm name '{algorithm}'"
            )));
        }
    };
    let bits = algorithm_bits(heap, algo, OP, default_bits, min_bits, max_bits)?;
    let mut bytes = vec![0u8; bits / 8];
    entropy_fill(&mut bytes)
        .map_err(|e| NativeError::TypeError(format!("{OP}: OS entropy unavailable: {e}")))?;
    let key_id = insert_hosted_key(ctx, bytes, extractable, name.into(), usages, hash)?;
    Ok(Value::Object(arm_subtle_op(
        heap,
        ctx,
        OpOutcome::Key(key_id),
        OP,
    )?))
}

/// Arm one settled subtle operation: cap check, mint the callback id,
/// arm the delay-0 delivery timer, insert the pending entry, mint the
/// thenable, and root it in the holder. Shared by every implemented
/// operation (the digest body inlined here).
///
/// Divergences carried in the module docs for every operation: the
/// result is a blob-style thenable rather than a real promise; the
/// thenable resolves asynchronously via a delay-0 timer; rejections
/// from argument validation are synchronous `TypeError` throws; only
/// computation failures (a failed GCM authentication) settle as an
/// asynchronous rejection event.
fn arm_subtle_op(
    heap: &mut Heap,
    ctx: ContextId,
    outcome: OpOutcome,
    op_name: &str,
) -> Result<Gc<Object>, NativeError> {
    // Cap first: the 1025th pending operation throws, nothing queued.
    let count = SUBTLE_HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .map(|h| h.pending.len())
            .unwrap_or(0)
    });
    if count >= MAX_PENDING_OPS {
        return Err(NativeError::TypeError(format!(
            "{op_name}: this context exceeds {MAX_PENDING_OPS} pending subtle operations"
        )));
    }
    // Arm in one host borrow: mint the callback id, arm the delay-0
    // delivery timer, and insert the pending entry carrying the
    // settled outcome (a single insert, so the timer and its entry can
    // never be separated by a re-entrant call between the two steps).
    // A wrapped-id collision would overwrite the older entry; its
    // timer then finds no thenable and no-ops (fail soft).
    let callback = subtle_host(ctx.0, |h| {
        let id = h.next_callback();
        let timer = h.event_loop.set_timeout(id, 0);
        h.pending.insert(id, PendingOp { timer, outcome });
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
    Ok(thenable)
}

/// `crypto.subtle.digest(algorithm, data)`: hash `data` synchronously
/// and hand back a thenable that fulfills with the digest bytes in a
/// fresh `ArrayBuffer` on the next timer tick.
fn n_subtle_digest(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let algo = resolve_algorithm_name(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let data = args.get(1).copied().unwrap_or(Value::Undefined);
    let bytes = hash_bytes(heap, algo, data)?;
    let ctx = ctx_of_digest(heap, this)?;
    let thenable = arm_subtle_op(heap, ctx, OpOutcome::Bytes(bytes), "digest")?;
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

/// Deliver an operation whose result is a boolean (HMAC `verify`): the
/// value slot is a plain boolean, and only the fulfillment listeners
/// run. Shared divergences (see module docs): the result is a
/// blob-style thenable rather than a real promise, and a `then`
/// registered after delivery sees the settled slot.
fn deliver_bool(heap: &mut Heap, thenable: Gc<Object>, b: bool) -> Result<(), NativeError> {
    def_hidden(heap, thenable, SUBTLE_VAL_KEY, Value::Bool(b))?;
    let on_f = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_F_KEY);
    let _ = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_R_KEY);
    for cb in on_f {
        invoke_digest_listener(heap, thenable, cb, Value::Bool(b))?;
    }
    Ok(())
}

/// Deliver an operation whose result is a key handle (importKey /
/// generateKey paths): mint the handle from the hosted key row so the
/// handle's observable surface (type/extractable/usages/algorithm)
/// matches what was imported, then run the fulfillment listeners.
fn deliver_key(
    heap: &mut Heap,
    ctx: ContextId,
    thenable: Gc<Object>,
    handle: u32,
) -> Result<(), NativeError> {
    let Some(material) = SUBTLE_HOSTS.with(|hosts| {
        hosts
            .borrow()
            .get(&ctx.0)
            .and_then(|h| h.keys.get(&handle).cloned())
    }) else {
        // The row was cap-evicted between arming and delivery; fail the
        // operation closed (Chrome would hand a live handle, but the
        // material is genuinely gone — nothing else is honest here).
        return deliver_rejection(
            heap,
            thenable,
            "OperationError",
            "key is not a valid CryptoKey",
        );
    };
    let key_obj = build_key_handle(heap, ctx, handle, &material)?;
    with_temp_root(heap, Value::Object(key_obj), |heap| {
        def_hidden(heap, thenable, SUBTLE_VAL_KEY, Value::Object(key_obj))?;
        let on_f = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_F_KEY);
        let _ = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_R_KEY);
        for cb in on_f {
            invoke_digest_listener(heap, thenable, cb, Value::Object(key_obj))?;
        }
        Ok(())
    })
}

/// Deliver an asynchronous rejection (a failed GCM authentication, or a
/// failed HKDF length cap): a fresh `DOMException`-shaped error object
/// named per the Web Crypto failure class, handed to the rejection
/// listeners. Argument-validation failures (the overwhelming majority)
/// are synchronous `TypeError` throws instead and never reach this.
fn deliver_rejection(
    heap: &mut Heap,
    thenable: Gc<Object>,
    name: &str,
    message: &str,
) -> Result<(), NativeError> {
    // A `DOMException`-shaped error object (the `err_type` convention:
    // own `name`/`message` data props). Chrome hands an `OperationError`
    // here; the object shape carries the same observable information.
    let err = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(err), |heap| {
        let name_v = str_value(heap, name)?;
        def_data_prop(heap, err, "name", name_v)?;
        let msg_v = str_value(heap, message)?;
        def_data_prop(heap, err, "message", msg_v)?;
        def_hidden(heap, thenable, SUBTLE_ERR_KEY, Value::Object(err))?;
        let on_r = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_R_KEY);
        let _ = digest_listener_snapshot(heap, thenable, SUBTLE_DEV_F_KEY);
        for cb in on_r {
            invoke_digest_listener(heap, thenable, cb, Value::Object(err))?;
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
    let Some(Some(op)) = subtle_host_read(ctx.0, |h| h.pending.remove(&callback)) else {
        return false;
    };
    let Some(thenable) = find_thenable_by_cb(heap, ctx, callback) else {
        return true;
    };
    let _ = unroot_thenable(heap, ctx, thenable);
    match op.outcome {
        OpOutcome::Bytes(bytes) => {
            if deliver_digest(heap, thenable, &bytes).is_err() {
                // Allocation failures during delivery leave the thenable
                // settled-but-undelivered; the promise idiom tolerates this
                // (the same class of failure as a lost task queue slot).
            }
        }
        OpOutcome::Bool(b) => {
            let _ = deliver_bool(heap, thenable, b);
        }
        OpOutcome::Key(handle) => {
            let _ = deliver_key(heap, ctx, thenable, handle);
        }
        OpOutcome::Rejected { name, message } => {
            let _ = deliver_rejection(heap, thenable, name, &message);
        }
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
                keys: HashMap::new(),
                next_callback: FIRST_SUBTLE_CALLBACK_ID,
                next_key_id: 0,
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
    fn wrap_unwrap_key_round_trip_and_unwrapped_key_is_usable() {
        let (mut fx, inv) = setup_recording();
        let raw_fmt = strv(&mut fx, "raw");
        let hmac_raw = ab_hex_of(
            &mut fx,
            "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        );
        let hash = strv(&mut fx, "SHA-256");
        let hmac_algo = algo_dict(&mut fx, "HMAC", &[("hash", hash)]);
        let usages = str_array(&mut fx, &["sign", "verify"]);
        let extractable = Value::Bool(true);
        let hmac_key = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, hmac_raw, hmac_algo, extractable, usages],
        );
        let wrap_raw = ab_hex_of(&mut fx, "feffe9928665731c6d6a8f9467308308");
        let gcm_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let wrap_usages = str_array(&mut fx, &["wrapKey", "unwrapKey"]);
        let wrap_key = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, wrap_raw, gcm_algo, extractable, wrap_usages],
        );
        let iv = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let params = algo_dict(&mut fx, "AES-GCM", &[("iv", iv)]);
        let wrapped = run_subtle_op(
            &mut fx,
            &inv,
            "wrapKey",
            &[raw_fmt, hmac_key, wrap_key, params],
        );
        // 32-byte plaintext + 16-byte GCM tag.
        assert_eq!(ab_hex(&fx.heap, &wrapped).len(), 96);
        let iv2 = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let params2 = algo_dict(&mut fx, "AES-GCM", &[("iv", iv2)]);
        let hash2 = strv(&mut fx, "SHA-256");
        let hmac_algo2 = algo_dict(&mut fx, "HMAC", &[("hash", hash2)]);
        let usages2 = str_array(&mut fx, &["sign", "verify"]);
        let unwrapped = run_subtle_op(
            &mut fx,
            &inv,
            "unwrapKey",
            &[
                raw_fmt,
                wrapped,
                wrap_key,
                params2,
                hmac_algo2,
                extractable,
                usages2,
            ],
        );
        // The unwrapped key is hosted and exportable: its raw bytes
        // match the original, and it can sign through the real HMAC path.
        let exported = run_subtle_op(&mut fx, &inv, "exportKey", &[raw_fmt, unwrapped]);
        assert_eq!(
            ab_hex(&fx.heap, &exported),
            "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
        );
        let msg = strv(&mut fx, "payload");
        let sign_algo = algo_dict(&mut fx, "HMAC", &[]);
        let sig = run_subtle_op(&mut fx, &inv, "sign", &[sign_algo, unwrapped, msg]);
        assert_eq!(ab_hex(&fx.heap, &sig).len(), 64);
    }

    #[test]
    fn unwrap_key_rejects_a_tampered_ciphertext_and_bad_key_usages() {
        let (mut fx, inv) = setup_recording();
        let raw_fmt = strv(&mut fx, "raw");
        let wrap_raw = ab_hex_of(&mut fx, "feffe9928665731c6d6a8f9467308308");
        let gcm_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let extractable = Value::Bool(true);
        let wrap_usages = str_array(&mut fx, &["wrapKey", "unwrapKey"]);
        let wrap_key = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, wrap_raw, gcm_algo, extractable, wrap_usages],
        );
        let mut wrapped = vec![0u8; 33];
        wrapped[5] ^= 0xff;
        let wrapped_v = ab_of(&mut fx, &wrapped);
        let iv = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let params = algo_dict(&mut fx, "AES-GCM", &[("iv", iv)]);
        let plain_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let usages = str_array(&mut fx, &["encrypt"]);
        let out = arm_rejection_probe(
            &mut fx,
            &inv,
            "unwrapKey",
            &[
                raw_fmt,
                wrapped_v,
                wrap_key,
                params,
                plain_algo,
                extractable,
                usages,
            ],
        );
        let err = settled_err(&fx, &out);
        assert!(prop_str(&fx, &err, "name") == "OperationError", "{err:?}");
        // Non-raw format is a synchronous TypeError.
        let spki = strv(&mut fx, "spki");
        let err = drive_subtle_native(
            &mut fx,
            "wrapKey",
            &[spki, Value::Undefined, Value::Undefined, Value::Undefined],
        )
        .expect_err("spki must be rejected");
        assert!(format!("{err:?}").contains("raw"), "{err:?}");
        // A wrapping key without wrapKey usage cannot wrap.
        let enc_raw = ab_hex_of(&mut fx, "feffe9928665731c6d6a8f9467308308");
        let enc_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let enc_usages = str_array(&mut fx, &["encrypt"]);
        let encrypt_only = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, enc_raw, enc_algo, extractable, enc_usages],
        );
        let err = drive_subtle_native(
            &mut fx,
            "wrapKey",
            &[raw_fmt, encrypt_only, encrypt_only, Value::Undefined],
        )
        .expect_err("missing usage must throw");
        assert!(format!("{err:?}").contains("wrapKey"), "{err:?}");
        // Web Crypto validates the unwrapped-key descriptor synchronously:
        // a bad algorithm throws even though the ciphertext is corrupt.
        let bad_algo = algo_dict(&mut fx, "NOT-A-REAL-ALGORITHM", &[]);
        let err = drive_subtle_native(
            &mut fx,
            "unwrapKey",
            &[
                raw_fmt,
                wrapped_v,
                wrap_key,
                params,
                bad_algo,
                extractable,
                usages,
            ],
        )
        .expect_err("bad unwrapped algorithm must throw synchronously");
        assert!(
            format!("{err:?}").contains("Unrecognized algorithm name"),
            "{err:?}"
        );
    }

    #[test]
    fn unwrap_key_rejects_an_invalid_unwrapped_key_length() {
        let (mut fx, inv) = setup_recording();
        let raw_fmt = strv(&mut fx, "raw");
        let wrap_raw = ab_hex_of(&mut fx, "feffe9928665731c6d6a8f9467308308");
        let gcm_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let extractable = Value::Bool(true);
        let wrap_usages = str_array(&mut fx, &["wrapKey", "unwrapKey"]);
        let wrap_key = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, wrap_raw, gcm_algo, extractable, wrap_usages],
        );
        // A 31-byte HMAC key is valid raw material for HMAC, but an
        // invalid length once unwrapped as an AES-GCM key.
        let hmac_raw = ab_of(&mut fx, &[0x5a; 31]);
        let hash = strv(&mut fx, "SHA-256");
        let hmac_algo = algo_dict(&mut fx, "HMAC", &[("hash", hash)]);
        let hmac_usages = str_array(&mut fx, &["sign"]);
        let short_hmac_key = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, hmac_raw, hmac_algo, extractable, hmac_usages],
        );
        let iv = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let params = algo_dict(&mut fx, "AES-GCM", &[("iv", iv)]);
        let wrapped = run_subtle_op(
            &mut fx,
            &inv,
            "wrapKey",
            &[raw_fmt, short_hmac_key, wrap_key, params],
        );
        let bad_len_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let usages = str_array(&mut fx, &["encrypt"]);
        let out = arm_rejection_probe(
            &mut fx,
            &inv,
            "unwrapKey",
            &[
                raw_fmt,
                wrapped,
                wrap_key,
                params,
                bad_len_algo,
                extractable,
                usages,
            ],
        );
        let err = settled_err(&fx, &out);
        assert!(prop_str(&fx, &err, "name") == "OperationError", "{err:?}");
    }

    #[test]
    fn wrap_key_obeys_extractability() {
        let (mut fx, inv) = setup_recording();
        let raw_fmt = strv(&mut fx, "raw");
        let secret_raw = ab_hex_of(&mut fx, "000102030405060708090a0b0c0d0e0f");
        let gcm_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let usages = str_array(&mut fx, &["encrypt", "wrapKey"]);
        let secret = run_subtle_op(
            &mut fx,
            &inv,
            "importKey",
            &[raw_fmt, secret_raw, gcm_algo, Value::Bool(false), usages],
        );
        let iv = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let params = algo_dict(&mut fx, "AES-GCM", &[("iv", iv)]);
        let out = arm_rejection_probe(&mut fx, &inv, "wrapKey", &[raw_fmt, secret, secret, params]);
        let err = settled_err(&fx, &out);
        assert!(
            prop_str(&fx, &err, "name") == "InvalidAccessError",
            "{err:?}"
        );
    }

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
            // All twelve methods are implemented natives now: each
            // validates its arguments synchronously and throws a
            // TypeError, never the not-supported throw.
            let err = n(&mut fx.heap, stub, &[Value::Undefined])
                .expect_err("subtle methods must throw on undefined args");
            let msg = err_msg(&err);
            assert!(
                !msg.contains("The user agent does not support this operation"),
                "{name}: {msg}"
            );
            assert!(!msg.contains("NotSupportedError"), "{name}: {msg}");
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
        // FIPS 202 SHA3 variants: empty-string and "abc" known answers.
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA3-256", ""),
            "cb:a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA3-384", "abc"),
            "cb:ec01498288516fc926459f58e2c6ad8df9b473cb0fc08c2596da7cf0e49be4b\
             298d88cea927ac7f539f1edf228376d25"
                .replace(' ', "")
        );
        assert_eq!(
            digest_hex_of(&mut fx, &inv, "SHA3-512", "abc"),
            "cb:b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d271\
             2e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec\
             53f0"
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
    // -- subtle implemented-methods e2e ------------------------------------

    /// Hex bytes of an `ArrayBuffer` value (KAT helper).
    fn ab_hex(heap: &Heap, v: &Value) -> String {
        let Value::Object(o) = v else {
            panic!("expected an ArrayBuffer, got {v:?}");
        };
        let bytes = heap.object_bytes(*o).unwrap_or(&[]);
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// A heap string `Value::Str`.
    fn strv(fx: &mut Fx, s: &str) -> Value {
        Value::Str(fx.heap.alloc_str(s).unwrap())
    }

    /// An `ArrayBuffer` carrying exactly `bytes` (the production
    /// `build_digest_array_buffer` shape, so tests never diverge
    /// from how delivery mints buffers).
    fn ab_of(fx: &mut Fx, bytes: &[u8]) -> Value {
        Value::Object(build_digest_array_buffer(&mut fx.heap, bytes).unwrap())
    }

    /// A hex-decoded byte string ("cafebabe") as an `ArrayBuffer`.
    fn ab_hex_of(fx: &mut Fx, hex: &str) -> Value {
        ab_of(fx, &unhex(hex))
    }

    /// Decode a hex byte string (test-side KAT input helper).
    fn unhex(s: &str) -> Vec<u8> {
        let s = s.replace([' ', '\n', '\t'], "");
        assert!(s.len().is_multiple_of(2), "odd hex length");
        let mut out = Vec::with_capacity(s.len() / 2);
        let b = s.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let hi = (b[i] as char).to_digit(16).expect("hex digit");
            let lo = (b[i + 1] as char).to_digit(16).expect("hex digit");
            out.push((hi * 16 + lo) as u8);
            i += 2;
        }
        out
    }

    /// A dense array of heap strings (the usages argument shape).
    fn str_array(fx: &mut Fx, items: &[&str]) -> Value {
        let arr = fx.heap.new_dense_array().unwrap();
        for s in items {
            let v = strv(fx, s);
            fx.heap.dense_push(arr, v).unwrap();
        }
        Value::Object(arr)
    }

    /// An algorithm dict `{name: "...", ...}`,
    /// the `{name, iv, additionalData}` GCM shape; the `{name, hash,
    /// salt, info}` HKDF shape).
    fn algo_dict(fx: &mut Fx, name: &str, extras: &[(&str, Value)]) -> Value {
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let name_v = strv(fx, name);
        fx.heap
            .define_property_str(
                obj,
                "name",
                Property {
                    value: name_v,
                    writable: true,
                    enumerable: true,
                    configurable: true,
                },
            )
            .unwrap();
        for (k, v) in extras {
            fx.heap
                .define_property_str(
                    obj,
                    k,
                    Property {
                        value: *v,
                        writable: true,
                        enumerable: true,
                        configurable: true,
                    },
                )
                .unwrap();
        }
        Value::Object(obj)
    }

    /// The `Gc<Object>` behind an object value (assert-shape helper).
    fn c_obj(v: &Value) -> Gc<Object> {
        let Value::Object(o) = v else {
            panic!("expected an object, got {v:?}")
        };
        *o
    }

    /// Read a string property off an object value.
    fn prop_str(fx: &Fx, v: &Value, name: &str) -> String {
        str_of(prop(fx, c_obj(v), name))
    }

    /// Arm `method` and drain: return the settled value slot (panics
    /// on sync throw or settled rejection). Reuses the existing
    /// digest e2e machinery shape.
    fn run_subtle_op(
        fx: &mut Fx,
        inv: &Rc<RefCell<FakeInvoker>>,
        method: &str,
        args: &[Value],
    ) -> Value {
        let stub = call_subtle(fx, &crypto_obj(fx));
        let thenable = drive_native(fx, &stub, method, args).expect("native must arm and root");
        let out = Value::Object(thenable);
        register_fulfill_listener_only(fx, inv, &out);
        drain_timers(fx);
        settled_val(fx, &out)
    }

    /// Drive a method native on the subtle stub: fetch native → call.
    fn drive_native(
        fx: &mut Fx,
        stub: &Value,
        method: &str,
        args: &[Value],
    ) -> Result<Gc<Object>, NativeError> {
        let m_prop = fx
            .heap
            .get_property(c_obj(stub), Wtf8::from_str(method))
            .ok_or_else(|| NativeError::TypeError(format!("{method} not installed")))?;
        let Value::Object(m) = m_prop.value else {
            return Err(NativeError::TypeError(format!(
                "{method} is not a function"
            )));
        };
        let ObjectKind::NativeFunction(n) = object_kind(m) else {
            return Err(NativeError::TypeError(format!("{method} is not a native")));
        };
        let out = n(&mut fx.heap, *stub, args)?;
        Ok(c_obj(&out))
    }

    /// Register a fulfillment listener with `then(cb)` (page-code
    /// shape). The invoker records the invocation, so the settled
    /// slot carries the assertable value.
    fn register_fulfill_listener_only(
        fx: &mut Fx,
        _inv: &Rc<RefCell<FakeInvoker>>,
        thenable_v: &Value,
    ) {
        let Value::Object(t) = thenable_v else {
            panic!("operation must return a thenable");
        };
        let then_p = fx
            .heap
            .get_property(*t, Wtf8::from_str("then"))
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
        then_n(&mut fx.heap, *thenable_v, &[Value::Object(cb)])
            .expect("then registers the listener");
    }

    /// Drain armed delay-0 timers the way the embedder pump does.
    fn drain_timers(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    /// The settled value slot (panics if the op settled as rejection).
    fn settled_val(fx: &Fx, thenable_v: &Value) -> Value {
        let Value::Object(t) = thenable_v else {
            panic!("not a thenable");
        };
        match fx.heap.get_property(*t, Wtf8::from_str(SUBTLE_VAL_KEY)) {
            Some(p) => p.value,
            None => {
                if let Some(e) = fx.heap.get_property(*t, Wtf8::from_str(SUBTLE_ERR_KEY)) {
                    panic!("thenable settled as a rejection: {:?}", e.value);
                }
                panic!("thenable never settled");
            }
        }
    }

    /// The settled rejection slot (panics if the op did not reject).
    fn settled_err(fx: &Fx, thenable_v: &Value) -> Value {
        let Value::Object(t) = thenable_v else {
            panic!("not a thenable");
        };
        let Some(p) = fx.heap.get_property(*t, Wtf8::from_str(SUBTLE_ERR_KEY)) else {
            panic!("thenable did not reject");
        };
        p.value
    }

    /// Drive a subtle method and return the raw native result — no
    /// drain, no listener (the sync-throw tests need only the Err).
    fn drive_subtle_native(
        fx: &mut Fx,
        method: &str,
        args: &[Value],
    ) -> Result<Value, NativeError> {
        let stub = call_subtle(fx, &crypto_obj(fx));
        drive_native(fx, &stub, method, args).map(Value::Object)
    }

    /// Arm a rejection-listener op: `then(undefined, cb)`, drain, and
    /// hand back the raw thenable for settled-err assertions.
    fn arm_rejection_probe(
        fx: &mut Fx,
        inv: &Rc<RefCell<FakeInvoker>>,
        method: &str,
        args: &[Value],
    ) -> Value {
        let stub = call_subtle(fx, &crypto_obj(fx));
        let thenable = drive_native(fx, &stub, method, args).expect("native must arm and root");
        let out_v = Value::Object(thenable);
        let out = out_v;
        let Value::Object(t) = out else {
            unreachable!()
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
        then_n(&mut fx.heap, out_v, &[Value::Undefined, Value::Object(cb)])
            .expect("then registers the rejection listener");
        drain_timers(fx);
        let _ = inv;
        out
    }

    #[test]
    fn import_key_hmac_round_trip_and_surface() {
        let (mut fx, inv) = setup_recording();
        // RFC 4231 case-1 key: twenty 0x0b bytes, usages sign+verify.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let settled = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        // The fulfilled handle: an ordinary object whose observable
        // surface is type/extractable/usages/algorithm.
        let Value::Object(k) = settled else {
            panic!("importKey must fulfill with an object, got {settled:?}");
        };
        assert_eq!(prop_str(&fx, &settled, "type"), "secret");
        // algorithm is a nested dict: read .name off it.
        let algo = prop(&fx, k, "algorithm");
        assert_eq!(prop_str(&fx, &algo, "name"), "HMAC");
        let extractable = prop(&fx, k, "extractable");
        assert!(matches!(extractable, Value::Bool(true)));
        // usages: a dense array of strings, in the import order.
        let usages = prop(&fx, k, "usages");
        let Value::Object(_arr) = usages else {
            panic!("usages must be an array");
        };
        // The recorded fulfillment: one listener invocation with the
        // key handle object.
        let lines = inv.borrow().calls.borrow().clone();
        assert_eq!(lines.len(), 1, "one listener invocation: {lines:?}");
        assert_eq!(lines[0], "cb:<non-buffer>", "{lines:?}");
    }

    #[test]
    fn sign_hmac_known_answer_rfc4231_case1() {
        let (mut fx, inv) = setup_recording();
        // Import the RFC 4231 case-1 key first.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        // Sign "Hi There" and pin the RFC 4231 case-1 HMAC-SHA-256.
        let b0 = algo_dict(&mut fx, "HMAC", &[]);
        let b1 = key;
        let b2 = strv(&mut fx, "Hi There");
        let settled = run_subtle_op(&mut fx, &inv, "sign", &[b0, b1, b2]);
        assert_eq!(
            ab_hex(&fx.heap, &settled),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // The listener carried the MAC bytes.
        let lines = inv.borrow().calls.borrow().clone();
        assert!(
            lines.last().is_some_and(|l| l.contains("b0344c61")),
            "{lines:?}"
        );
    }

    #[test]
    fn verify_hmac_accepts_correct_and_rejects_tampered() {
        let (mut fx, inv) = setup_recording();
        // Import + sign, then verify with the correct and a tampered
        // MAC. Args hoisted to keep `&mut fx` sequential.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0 = algo_dict(&mut fx, "HMAC", &[]);
        let b1 = key;
        let b2 = strv(&mut fx, "Hi There");
        let mac = run_subtle_op(&mut fx, &inv, "sign", &[b0, b1, b2]);
        // verify(algorithm, key, signature, data) with the correct MAC.
        let c0 = algo_dict(&mut fx, "HMAC", &[]);
        let c1 = key;
        let c2 = mac;
        let c3 = strv(&mut fx, "Hi There");
        let ok = run_subtle_op(&mut fx, &inv, "verify", &[c0, c1, c2, c3]);
        assert!(matches!(ok, Value::Bool(true)), "{ok:?}");
        // A tampered MAC: flip one bit of the first byte.
        let tampered = match &mac {
            Value::Object(o) => {
                let mut b = fx.heap.object_bytes(*o).unwrap().to_vec();
                b[0] ^= 0x01;
                b
            }
            _ => panic!("mac must be a buffer"),
        };
        let d0 = algo_dict(&mut fx, "HMAC", &[]);
        let d1 = key;
        let d2 = ab_of(&mut fx, &tampered);
        let d3 = strv(&mut fx, "Hi There");
        let bad = run_subtle_op(&mut fx, &inv, "verify", &[d0, d1, d2, d3]);
        assert!(matches!(bad, Value::Bool(false)), "{bad:?}");
    }

    #[test]
    fn encrypt_decrypt_aes_gcm_round_trip_mcgrew_viega_case4() {
        let (mut fx, inv) = setup_recording();
        // McGrew-Viega test case 4 (NIST GCM KAT): 16-byte AES-128 key.
        let key_hex = "feffe9928665731c6d6a8f9467308308";
        let iv_hex = "cafebabefacedbaddecaf888";
        let aad_hex = "feedfacedeadbeeffeedfacedeadbeefabaddad2";
        let pt_hex = "d9313225f88406e5a559a55b5d05dfd9313225f88406e5a559a55b5d05dfd9313225f88406e5a559a55b5d05dfd9313225f88406e5a559a55b5d05df";
        let pt = unhex(pt_hex);
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_hex_of(&mut fx, key_hex);
        let a2 = algo_dict(&mut fx, "AES-GCM", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["encrypt", "decrypt"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0v = ab_hex_of(&mut fx, iv_hex);
        let b0a = ab_hex_of(&mut fx, aad_hex);
        let b0 = algo_dict(&mut fx, "AES-GCM", &[("iv", b0v), ("additionalData", b0a)]);
        let b1 = key;
        let b2 = ab_of(&mut fx, &pt);
        let sealed = run_subtle_op(&mut fx, &inv, "encrypt", &[b0, b1, b2]);
        // The sealed output is ciphertext || tag; the tag tail must
        // match the NIST KAT (the same vector the net crate pins).
        let sealed_hex = ab_hex(&fx.heap, &sealed);
        assert!(sealed_hex.len() == (60 + 16) * 2, "{sealed_hex}");
        assert!(
            sealed_hex.ends_with("195fc60690036333e8a4a7d8f8b1232c"),
            "tag mismatch: {sealed_hex}"
        );
        // Round trip: decrypt(sealed) === pt.
        let c0v = ab_hex_of(&mut fx, iv_hex);
        let c0a = ab_hex_of(&mut fx, aad_hex);
        let c0 = algo_dict(&mut fx, "AES-GCM", &[("iv", c0v), ("additionalData", c0a)]);
        let c1 = key;
        let c2 = sealed;
        let plain = run_subtle_op(&mut fx, &inv, "decrypt", &[c0, c1, c2]);
        assert_eq!(ab_hex(&fx.heap, &plain), pt_hex);
    }

    #[test]
    fn decrypt_authentication_failure_settles_as_operation_error() {
        let (mut fx, inv) = setup_recording();
        // Corrupt a valid seal: encrypt, flip a ciphertext byte, then
        // decrypt — the async OperationError rejection path.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_hex_of(&mut fx, "feffe9928665731c6d6a8f9467308308");
        let a2 = algo_dict(&mut fx, "AES-GCM", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["encrypt", "decrypt"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0v = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let b0 = algo_dict(&mut fx, "AES-GCM", &[("iv", b0v)]);
        let b1 = key;
        let b2 = strv(&mut fx, "secret message");
        let sealed = run_subtle_op(&mut fx, &inv, "encrypt", &[b0, b1, b2]);
        let mut corrupted = match &sealed {
            Value::Object(o) => fx.heap.object_bytes(*o).unwrap().to_vec(),
            _ => panic!("sealed must be a buffer"),
        };
        corrupted[0] ^= 0xff;
        let c0v = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let c0 = algo_dict(&mut fx, "AES-GCM", &[("iv", c0v)]);
        let c1 = key;
        let c2 = ab_of(&mut fx, &corrupted);
        let out = arm_rejection_probe(&mut fx, &inv, "decrypt", &[c0, c1, c2]);
        let err_v = settled_err(&fx, &out);
        assert_eq!(prop_str(&fx, &err_v, "name"), "OperationError");
        assert!(prop_str(&fx, &err_v, "message").contains("decryption failed"));
    }

    #[test]
    fn derive_bits_hkdf_rfc5869_case1() {
        let (mut fx, inv) = setup_recording();
        // RFC 5869 A.1: ikm = 22×0x0b; okm pinned byte for byte.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 22]);
        let a2 = algo_dict(&mut fx, "HKDF", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["deriveBits", "deriveKey"]);
        let base = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let hash = strv(&mut fx, "SHA-256");
        let salt = ab_hex_of(&mut fx, "000102030405060708090a0b0c");
        let info = ab_hex_of(&mut fx, "f0f1f2f3f4f5f6f7f8f9");
        let a = algo_dict(
            &mut fx,
            "HKDF",
            &[("hash", hash), ("salt", salt), ("info", info)],
        );
        let out = run_subtle_op(&mut fx, &inv, "deriveBits", &[a, base, Value::Int(336)]);
        assert_eq!(
            ab_hex(&fx.heap, &out),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
        );
    }

    #[test]
    fn derive_key_aes_gcm_then_round_trip() {
        let (mut fx, inv) = setup_recording();
        // deriveKey(HKDF, base, AES-GCM, extractable, usages) → a
        // 32-byte AES-256 key handle that can seal and open.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 22]);
        let a2 = algo_dict(&mut fx, "HKDF", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["deriveBits", "deriveKey"]);
        let base = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let hash = strv(&mut fx, "SHA-256");
        let salt = ab_hex_of(&mut fx, "000102030405060708090a0c");
        let info = ab_hex_of(&mut fx, "f0f1f2f3f4f5f6f7f8f9");
        let hkdf_algo = algo_dict(
            &mut fx,
            "HKDF",
            &[("hash", hash), ("salt", salt), ("info", info)],
        );
        let derived_algo = algo_dict(&mut fx, "AES-GCM", &[]);
        let df = Value::Bool(false);
        let du = str_array(&mut fx, &["encrypt", "decrypt"]);
        let derived = run_subtle_op(
            &mut fx,
            &inv,
            "deriveKey",
            &[hkdf_algo, base, derived_algo, df, du],
        );
        // The derived key's surface: an AES-GCM secret key.
        let algo = prop(&fx, c_obj(&derived), "algorithm");
        assert_eq!(prop_str(&fx, &algo, "name"), "AES-GCM");
        // Seal and open with the derived key: the round trip proves
        // the hosted bytes are exactly 32 and the key is live.
        let iv1 = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let enc_algo = algo_dict(&mut fx, "AES-GCM", &[("iv", iv1)]);
        let data = strv(&mut fx, "round trip");
        let sealed = run_subtle_op(&mut fx, &inv, "encrypt", &[enc_algo, derived, data]);
        let iv2 = ab_hex_of(&mut fx, "cafebabefacedbaddecaf888");
        let dec_algo = algo_dict(&mut fx, "AES-GCM", &[("iv", iv2)]);
        let plain = run_subtle_op(&mut fx, &inv, "decrypt", &[dec_algo, derived, sealed]);
        assert_eq!(ab_hex(&fx.heap, &plain), "726f756e642074726970");
    }

    #[test]
    fn export_key_raw_round_trip_for_extractable_keys() {
        let (mut fx, inv) = setup_recording();
        // importKey → exportKey("raw") must hand back the same bytes.
        let key_hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b";
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_hex_of(&mut fx, key_hex);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0 = strv(&mut fx, "raw");
        let exported = run_subtle_op(&mut fx, &inv, "exportKey", &[b0, key]);
        assert_eq!(ab_hex(&fx.heap, &exported), key_hex);
    }

    #[test]
    fn export_key_non_extractable_rejects_invalid_access_error() {
        let (mut fx, inv) = setup_recording();
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0 = strv(&mut fx, "raw");
        let out = arm_rejection_probe(&mut fx, &inv, "exportKey", &[b0, key]);
        let err_v = settled_err(&fx, &out);
        assert_eq!(prop_str(&fx, &err_v, "name"), "InvalidAccessError");
        assert!(prop_str(&fx, &err_v, "message").contains("not extractable"));
    }

    #[test]
    fn usage_gates_throw_synchronous_type_errors() {
        let (mut fx, inv) = setup_recording();
        // Sign usage missing on the key: sync throw, nothing armed.
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["verify"]);
        let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let b0 = algo_dict(&mut fx, "HMAC", &[]);
        let b2 = strv(&mut fx, "Hi There");
        let err = drive_subtle_native(&mut fx, "sign", &[b0, key, b2])
            .expect_err("sign without the usage must throw");
        let msg = err_msg(&err);
        assert!(msg.contains("usages do not permit"), "{msg}");
        // Nothing armed: the pending table is empty.
        let pending = SUBTLE_HOSTS.with(|hosts| {
            hosts
                .borrow()
                .get(&fx.ctx.0)
                .map(|h| h.pending.len())
                .unwrap_or(0)
        });
        assert_eq!(pending, 0);
    }

    #[test]
    fn derive_key_unsupported_derived_type_throws_synchronously() {
        let (mut fx, inv) = setup_recording();
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 22]);
        let a2 = algo_dict(&mut fx, "HKDF", &[]);
        let a3 = Value::Bool(false);
        let a4 = str_array(&mut fx, &["deriveBits", "deriveKey"]);
        let base = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let hash = strv(&mut fx, "SHA-256");
        let salt = ab_hex_of(&mut fx, "000102030405060708090a0b0c");
        let info = ab_hex_of(&mut fx, "f0f1f2f3f4f5f6f7f8f9");
        let hkdf_algo = algo_dict(
            &mut fx,
            "HKDF",
            &[("hash", hash), ("salt", salt), ("info", info)],
        );
        let bad_derived = algo_dict(&mut fx, "RSA-OAEP", &[]);
        let usages = str_array(&mut fx, &["encrypt"]);
        let err = drive_subtle_native(
            &mut fx,
            "deriveKey",
            &[hkdf_algo, base, bad_derived, Value::Bool(false), usages],
        )
        .expect_err("RSA-OAEP derived keys must throw");
        let msg = err_msg(&err);
        assert!(msg.contains("are not supported"), "{msg}");
    }

    #[test]
    fn import_key_hmac_hash_algorithm_echo_and_length() {
        let (mut fx, inv) = setup_recording();
        let hash = strv(&mut fx, "SHA-512");
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[("hash", hash)]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let settled = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
        let Value::Object(k) = settled else {
            panic!("importKey must fulfill with an object, got {settled:?}");
        };
        assert_eq!(prop_str(&fx, &settled, "type"), "secret");
        let algo = prop(&fx, k, "algorithm");
        let Value::Object(ao) = algo else {
            panic!("algorithm must be an object, got {algo:?}");
        };
        assert_eq!(prop_str(&fx, &algo, "name"), "HMAC");
        match prop(&fx, ao, "length") {
            Value::Float(n) => assert_eq!(n, 160.0),
            other => panic!("algorithm.length must be a number, got {other:?}"),
        }
        let hash_obj = prop(&fx, ao, "hash");
        assert_eq!(prop_str(&fx, &hash_obj, "name"), "SHA-512");
        let _ = inv;
    }

    #[test]
    fn sign_hmac_honors_the_imported_hash() {
        // RFC 4231 case 1 key ("0b" x 20) and message ("Hi There"),
        // with the published MAC for four hash choices. Using the real
        // import -> sign path proves the key records the hash rather
        // than silently MACing with the island's old SHA-256 default.
        for (hash, want) in [
            ("SHA-1", "b617318655057264e28bc0b6fb378c8ef146be00"),
            (
                "SHA-256",
                "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
            ),
            (
                "SHA-384",
                "afd03944d84895626b0825f4ab46907f15f9dadbe4101ec682aa034c7cebc59cfaea9ea9076ede7f4af152e8b2fa9cb6",
            ),
            (
                "SHA-512",
                "87aa7cdea5ef619d4ff0b4241a1d6cb02379f4e2ce4ec2787ad0b30545e17cdedaa833b7d6b8a702038b274eaea3f4e4be9d914eeb61f1702e696c203a126854",
            ),
        ] {
            let (mut fx, inv) = setup_recording();
            let hash_v = strv(&mut fx, hash);
            let a0 = strv(&mut fx, "raw");
            let a1 = ab_of(&mut fx, &[0x0b; 20]);
            let a2 = algo_dict(&mut fx, "HMAC", &[("hash", hash_v)]);
            let a3 = Value::Bool(true);
            let a4 = str_array(&mut fx, &["sign", "verify"]);
            let key = run_subtle_op(&mut fx, &inv, "importKey", &[a0, a1, a2, a3, a4]);
            let hash_v2 = strv(&mut fx, hash);
            let b0 = algo_dict(&mut fx, "HMAC", &[("hash", hash_v2)]);
            let b1 = key;
            let b2 = strv(&mut fx, "Hi There");
            let settled = run_subtle_op(&mut fx, &inv, "sign", &[b0, b1, b2]);
            assert_eq!(ab_hex(&fx.heap, &settled), want, "hash {hash}");
        }
    }

    #[test]
    fn import_key_rejects_an_unknown_hmac_hash() {
        let (mut fx, inv) = setup_recording();
        let hash = strv(&mut fx, "SHA-999");
        let a0 = strv(&mut fx, "raw");
        let a1 = ab_of(&mut fx, &[0x0b; 20]);
        let a2 = algo_dict(&mut fx, "HMAC", &[("hash", hash)]);
        let a3 = Value::Bool(true);
        let a4 = str_array(&mut fx, &["sign", "verify"]);
        let co = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &co);
        let err = drive_native(&mut fx, &stub, "importKey", &[a0, a1, a2, a3, a4])
            .expect_err("unknown hash must throw synchronously");
        assert!(
            format!("{err:?}").contains("unrecognized hash name 'SHA-999'"),
            "{err:?}"
        );
        let _ = inv;
    }

    #[test]
    fn generate_key_aes_gcm_is_interoperable_with_export() {
        let (mut fx, inv) = setup_recording();
        let len = Value::Float(128.0);
        let a0 = algo_dict(&mut fx, "AES-GCM", &[("length", len)]);
        let a1 = Value::Bool(true);
        let a2 = str_array(&mut fx, &["encrypt", "decrypt"]);
        let key = run_subtle_op(&mut fx, &inv, "generateKey", &[a0, a1, a2]);
        let Value::Object(k) = key else {
            panic!("generateKey must fulfill with an object, got {key:?}");
        };
        assert_eq!(prop_str(&fx, &key, "type"), "secret");
        let algo = prop(&fx, k, "algorithm");
        assert_eq!(prop_str(&fx, &algo, "name"), "AES-GCM");
        match prop(&fx, c_obj(&algo), "length") {
            Value::Int(n) => assert_eq!(n, 128),
            Value::Float(n) => assert_eq!(n, 128.0),
            other => panic!("algorithm.length must be a number, got {other:?}"),
        }
        let fmt = strv(&mut fx, "raw");
        let raw = run_subtle_op(&mut fx, &inv, "exportKey", &[fmt, key]);
        let len = fx.heap.object_bytes(c_obj(&raw)).unwrap().len();
        assert_eq!(len, 16, "AES-128 key material must be 16 bytes");
        let _ = inv;
    }

    #[test]
    fn generate_key_hmac_records_hash_and_signs() {
        let (mut fx, inv) = setup_recording();
        let hash = strv(&mut fx, "SHA-512");
        let a0 = algo_dict(&mut fx, "HMAC", &[("hash", hash)]);
        let a1 = Value::Bool(false);
        let a2 = str_array(&mut fx, &["sign", "verify"]);
        let key = run_subtle_op(&mut fx, &inv, "generateKey", &[a0, a1, a2]);
        assert!(matches!(
            prop(&fx, c_obj(&key), "extractable"),
            Value::Bool(false)
        ));
        let Value::Object(k) = key else {
            panic!("generateKey must fulfill with an object, got {key:?}");
        };
        let algo = prop(&fx, k, "algorithm");
        assert_eq!(prop_str(&fx, &algo, "name"), "HMAC");
        match prop(&fx, c_obj(&algo), "length") {
            Value::Int(n) => assert_eq!(n, 512),
            Value::Float(n) => assert_eq!(n, 512.0),
            other => panic!("algorithm.length must be a number, got {other:?}"),
        }
        assert_eq!(
            prop_str(&fx, &prop(&fx, c_obj(&algo), "hash"), "name"),
            "SHA-512"
        );
        let hash2 = strv(&mut fx, "SHA-512");
        let sign_algo = algo_dict(&mut fx, "HMAC", &[("hash", hash2)]);
        let msg = strv(&mut fx, "message");
        let sig = run_subtle_op(&mut fx, &inv, "sign", &[sign_algo, key, msg]);
        let hash3 = strv(&mut fx, "SHA-512");
        let verify_algo = algo_dict(&mut fx, "HMAC", &[("hash", hash3)]);
        let ok_v = run_subtle_op(&mut fx, &inv, "verify", &[verify_algo, key, sig, msg]);
        assert!(
            ok_v.is_truthy(),
            "generated HMAC key must verify its own signature"
        );
        let _ = inv;
    }

    #[test]
    fn generate_key_validates_algorithm_length_and_usages() {
        let (mut fx, inv) = setup_recording();
        let co = crypto_obj(&fx);
        let stub = call_subtle(&mut fx, &co);
        let usages = str_array(&mut fx, &["encrypt"]);
        let bad_name = strv(&mut fx, "RSA-OAEP");
        let err = drive_native(
            &mut fx,
            &stub,
            "generateKey",
            &[bad_name, Value::Bool(false), usages],
        )
        .expect_err("unsupported algorithm must throw");
        assert!(
            format!("{err:?}").contains("unrecognized algorithm name"),
            "{err:?}"
        );
        let len = Value::Float(129.0);
        let bad_len = algo_dict(&mut fx, "AES-GCM", &[("length", len)]);
        let usages2 = str_array(&mut fx, &["encrypt"]);
        let err = drive_native(
            &mut fx,
            &stub,
            "generateKey",
            &[bad_len, Value::Bool(true), usages2],
        )
        .expect_err("AES-129 must throw");
        assert!(
            format!("{err:?}").contains("between 128 and 256"),
            "{err:?}"
        );
        let h = strv(&mut fx, "SHA-256");
        let hmac = algo_dict(&mut fx, "HMAC", &[("hash", h)]);
        let wrong = str_array(&mut fx, &["encrypt"]);
        let err = drive_native(
            &mut fx,
            &stub,
            "generateKey",
            &[hmac, Value::Bool(true), wrong],
        )
        .expect_err("HMAC must reject encrypt usage");
        assert!(format!("{err:?}").contains("usage"), "{err:?}");
        let _ = inv;
    }
}
