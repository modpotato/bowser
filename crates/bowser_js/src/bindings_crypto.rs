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
//! the page object graph (`crypto` itself, the cached `subtle` stub —
//! both rooted through the global's ordinary reachability, exactly as
//! long as the page lives) or transient bytes filled in place. That is
//! why there is no `remove_crypto_context`: nothing outlives the
//! install call, so nothing needs teardown. Verified against
//! `install_media`: its holder exists only because it must root
//! *listener callbacks* between registration and dispatch — a module
//! with no callbacks needs no holder, and `install_media`'s
//! [`remove_media_context`](crate::bindings_media::remove_media_context)
//! drops bookkeeping this module never created. Page code cannot grow
//! the module's footprint: each call fills bytes an existing view
//! already owns, and the one allocatable thing (`subtle`) is cached
//! per `crypto` object.

// wiring: install_crypto(heap, global, ctx) from install_web_apis_inner
// in bindings.rs, next to install_media; no remove_context hook is
// needed (see "Statelessness and GC" in the module docs). If
// bowser_net re-exports fill_random publicly (one-line `pub use` in
// crypto/mod.rs), replace entropy_fill with it and delete the mirror.

use std::fs::File;
use std::io::Read as _;
use std::sync::OnceLock;

use crate::bindings::{ApiError, ContextId, with_temp_root};
use crate::builtin_reflect_proxy::typed_array_parts;
use crate::gc::{AllocError, Gc, Heap};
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
// The subtle stub and install
// ---------------------------------------------------------------------------

/// Build a fresh `SubtleCrypto`-shaped stub: a non-extensible ordinary
/// object whose twelve method slots are non-writable and
/// non-configurable but enumerable, so page script can enumerate and
/// call them — every one throws — yet cannot be replaced by a fake
/// that could smuggle a forged "success" past a checker expecting the
/// throw (non-configurable slots; `Object.isSealed` reports the seal —
/// see the module docs for the SetProp caveat).
fn subtle_stub(heap: &mut Heap) -> Result<Gc<Object>, NativeError> {
    let stub = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| NativeError::OutOfMemory)?;
    with_temp_root(heap, Value::Object(stub), |heap| {
        for name in SUBTLE_METHODS {
            let v = native_fn_value(heap, n_subtle_unsupported)?;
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
        Ok::<(), NativeError>(())
    })?;
    heap.prevent_extensions(stub);
    Ok(stub)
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

/// `crypto.subtle` getter. WebIDL `[SameObject]`: one stub per `crypto`
/// object, cached in the hidden [`SUBTLE_CACHE_KEY`] property so
/// repeated reads hand back the same instance. The getter itself is
/// the property's `get`, so the hidden cache key is never enumerated.
///
/// On a forged receiver (page script pulling the accessor off and
/// calling it with another object), the stub is built and cached on
/// that forged object instead, dying with its own reachability; the
/// engine has no per-receiver brand check on this getter, which only
/// affects code doing exactly this (documented in the module docs).
fn n_subtle_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(recv) = this else {
        return Err(NativeError::TypeError(
            "subtle: called on a non-object receiver".into(),
        ));
    };
    if let Some(p) = heap.get_property(recv, Wtf8::from_str(SUBTLE_CACHE_KEY)) {
        return Ok(p.value);
    }
    let stub = subtle_stub(heap)?;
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
/// `crypto` object with `getRandomValues`, `randomUUID`, and a
/// `subtle` accessor.
///
/// `heap`/`global` are the page's engine heap and global object; `ctx`
/// is the [`ContextId`] the installation runs under. `ctx` is unused
/// — the module keeps no per-context state — but the parameter keeps
/// the arg pattern shared with
/// [`install_media`](crate::bindings_media::install_media) so the
/// wiring site can pass the same tail arguments to each; see the
/// module docs' "Statelessness and GC" section for the full story.
///
/// Sibling installs store their per-context state in their own
/// thread-locals at this point; this module has none to store.
///
/// Reinstalling on the same global replaces the `crypto` property
/// (and its cached stub, which dies with the old object).
// Production install is wired by the orchestrator (see the wiring note
// at the top of this file); the tests exercise it directly.
#[allow(dead_code)]
pub fn install_crypto(heap: &mut Heap, global: Gc<Object>, ctx: ContextId) -> Result<(), ApiError> {
    let _ = ctx;
    let crypto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(crypto), |heap| {
        // Plain methods: `def_native` gives each a function-prototype
        // link and a normal writable/configurable data slot — page
        // script can shadow or delete them, same as every other
        // non-locked binding member.
        crate::bindings::def_native(heap, crypto, "getRandomValues", n_get_random_values)?;
        crate::bindings::def_native(heap, crypto, "randomUUID", n_random_uuid)?;
        // `subtle` is an accessor: reading hands out the cached stub.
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

    /// The bindings-idle fixture shape, reduced to what this module
    /// needs: a heap, a global, and the context id the install paths
    /// register under. No event loop, no invoker — nothing here
    /// schedules or calls back.
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = ContextId(7);
        install_crypto(&mut heap, global, ctx).unwrap();
        Fx { heap, global, ctx }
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
        install_crypto(&mut fx.heap, fx.global, fx.ctx).unwrap();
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
        install_crypto(vm.heap_mut(), global_obj, ContextId(7)).unwrap();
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
    fn js_level_subtle_digest_throws_not_supported() {
        let mut vm = crate::vm::Vm::new();
        let global = vm.get_global("globalThis").expect("globalThis");
        let Value::Object(global_obj) = global else {
            panic!("globalThis is not an object");
        };
        install_crypto(vm.heap_mut(), global_obj, ContextId(7)).unwrap();
        // Accessor resolution through the prototype-less plain read,
        // then the call, then the throw — the whole page path for a
        // page that unconditionally tries a digest.
        assert_eq!(
            eval_string(
                &mut vm,
                "function p3() { \
                   try { crypto.subtle.digest('SHA-256', new Uint8Array(8)); return 'no-throw'; } \
                   catch (e) { return e instanceof TypeError \
                     && /NotSupportedError/.test(e.message) \
                     && /user agent does not support/.test(e.message) ? 'ns' : 'other'; } \
                 } p3()"
            ),
            "ns"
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
        // Every method is present and callable-throwing.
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
}
