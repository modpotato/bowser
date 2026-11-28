//! Standalone `DataView` binding island: `new DataView(buffer, byteOffset?,
//! byteLength?)`, the three metadata getters, and the eight `get*` / eight
//! `set*` element accessors with spec byte order and bounds checks.
//!
//! # IMPORTANT: the VM already has a DataView
//!
//! Before wiring this module, read `crate::builtin_reflect_proxy`'s DataView
//! section: `Vm::new` installs a complete `DataView` (constructor, getters,
//! all 16 accessors, length-tracking, detach handling) on every global. This
//! island exists for realms built directly on a bare [`Heap`] where the
//! builtin install has not run, and for hosts that want a separately
//! installable copy of the surface. [`install_dataview`] therefore refuses to
//! clobber an existing own `DataView` on the global: when the builtin is
//! present it is a no-op, so wiring it into an ordinary page VM cannot
//! regress the canonical implementation.
//!
//! Both implementations share the engine's unforgeable
//! [`ObjectKind::DataView`] tag: a view minted here is recognized by
//! `ArrayBuffer.isView`, `Object.prototype.toString`, and `structuredClone`.
//! Method natives accept both this module's views and builtin-made ones.
//!
//! # Storage and GC
//!
//! The island is **stateless**: byte storage lives on the backing
//! `ArrayBuffer` object (`Heap::object_bytes`) and the view metadata lives in
//! the `ObjectKind::DataView` tag, both owned and traced by the collector.
//! There is no Rust-side host table, no hidden holder on the global, no timer
//! ids, and nothing for [`remove_dataview_context`] to drop: it exists only
//! so the orchestrator's `remove_context` call site has a symmetric hook.
//!
//! # WebIDL and divergences
//!
//! * `byteOffset`/`byteLength` use full `ToIndex` (objects run `valueOf`),
//!   `RangeError` outside `[0, 2^53-1]`, and the spec's range check order.
//! * Little-endian is selected by a truthy `littleEndian` argument; the
//!   default (absent/`undefined`) is big-endian, per spec.
//! * Out-of-bounds element access throws `RangeError`; detached buffers and
//!   out-of-bounds views throw `TypeError`, matching the engine builtin.
//! * Integer conversions use ECMAScript `ToInt32`; `Uint32` reads return a
//!   `Number` in `[0, 2^32)` (never a negative `Int`), like browsers.
//! * This v1 does not implement length-tracking views over resizable buffers
//!   (`maxByteLength`): an omitted length snapshots the buffer's current
//!   length. The builtin does; on a page VM the builtin wins (see above).
//! * Setting `NaN` to a float stores the canonical `f32`/`f64` NaN bit
//!   pattern. IEEE -0 and subnormals are preserved by the bit conversions.
//!
// WIRING: the orchestrator adds ONLY these lines (this file is unwired):
//   lib.rs: `mod bindings_dataview;` (alphabetical after bindings_canvas).
//   bindings.rs `install_web_apis_inner`:
//     crate::bindings_dataview::install_dataview(heap, global, ContextId(id))?;
//   bindings.rs `remove_context`:
//     crate::bindings_dataview::remove_dataview_context(id);
// With the VM's builtin install present, `install_dataview` is a no-op: the
// existing `DataView` global (the canonical one) is never replaced. On a
// bare-Heap realm it installs the ctor/prototype described above.
//!

// This is an unwired island: the exported install/remove hooks are called
// by the orchestrator after wiring, so dead_code is expected until then.
#![allow(dead_code)]

use crate::bindings::{ApiError, ContextId, with_temp_root};
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::js_num;
use crate::builtin_string_number::new_native_function;
use crate::gc::{AllocError, Gc, Heap, object_kind};
use crate::value::{AccessorProp, NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Hidden property on the page global caching this module's installed
/// `%DataView.prototype%`. The JS graph roots it (global → slot → proto), so
/// no Rust-side `Gc` handle dangles. Used as the fallback prototype for
/// instances minted by direct native calls (no `new.target`), which is how
/// the in-file tests drive the ctor.
const PROTO_KEY: &str = "\u{0}bowser:dataview-proto";

/// Hidden context stamp on the global / constructor: this island never
/// consults it (it is stateless), but installing twice for the same context
/// is idempotent by the existing-global check in [`install_dataview`].
const INSTALLED_KEY: &str = "\u{0}bowser:dataview-installed";

/// `DataView` owns no per-context state: see module docs. Both hooks are
/// no-ops, kept for the symmetric install/remove contract other islands use.
#[allow(dead_code)]
pub fn remove_dataview_context(_ctx: ContextId) {}

/// Read argument `i`, or `undefined` when the caller passed fewer.
fn arg(args: &[Value], i: usize) -> Value {
    args.get(i).copied().unwrap_or(Value::Undefined)
}
use crate::builtin_object_array::{PrimitiveHint, to_primitive_with_hint};

/// ECMAScript `ToNumber` with object coercion (mirrors the engine builtin's
/// private `to_number_full`: `@@toPrimitive`/`valueOf` hooks run first).
fn to_number_full(heap: &mut Heap, v: Value) -> Result<f64, NativeError> {
    match v {
        Value::Object(o) => {
            let prim = to_primitive_with_hint(heap, o, PrimitiveHint::Number)?;
            to_number(prim)
        }
        other => to_number(other),
    }
}

/// ECMAScript `ToIntegerOrInfinity` over [`to_number_full`].
fn to_integer_or_infinity(heap: &mut Heap, v: Value) -> Result<f64, NativeError> {
    let n = to_number_full(heap, v)?;
    Ok(if n.is_nan() { 0.0 } else { n.trunc() })
}

/// WebIDL `ToIndex`: integer in `[0, 2^53 - 1]`, `RangeError` otherwise.
/// Objects run their numeric conversion hooks (pinned by a test).
fn to_index(heap: &mut Heap, v: Value) -> Result<u64, NativeError> {
    const MAX: f64 = 9007199254740991.0;
    let n = to_integer_or_infinity(heap, v)?;
    if !(0.0..=MAX).contains(&n) {
        return Err(NativeError::RangeError("index out of range".into()));
    }
    Ok(n as u64)
}

/// ECMAScript `ToInt32`, mirroring `builtin_reflect_proxy::to_int32` (private
/// there). Non-finite and zero map to `+0`.
fn to_int32(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let m = n.trunc() % 4294967296.0;
    let m = if m < 0.0 { m + 4294967296.0 } else { m };
    if m >= 2147483648.0 {
        (m - 4294967296.0) as i32
    } else {
        m as i32
    }
}

/// The eight element flavors in `DataView.prototype` order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl Kind {
    fn size(self) -> u64 {
        match self {
            Kind::Int8 | Kind::Uint8 => 1,
            Kind::Int16 | Kind::Uint16 => 2,
            Kind::Int32 | Kind::Uint32 | Kind::Float32 => 4,
            Kind::Float64 => 8,
        }
    }
}

/// Eight `(name, kind)` pairs; the native table is derived from this so the
/// getter/setter implementations cannot drift apart by name.
const METHODS: [(&str, Kind); 8] = [
    ("Int8", Kind::Int8),
    ("Uint8", Kind::Uint8),
    ("Int16", Kind::Int16),
    ("Uint16", Kind::Uint16),
    ("Int32", Kind::Int32),
    ("Uint32", Kind::Uint32),
    ("Float32", Kind::Float32),
    ("Float64", Kind::Float64),
];

/// Decompose any DataView (island-made or builtin-made) from its unforgeable
/// `ObjectKind` tag — one tag read, no property lookups (the tag lives in the
/// object header, so `heap` is not needed).
fn parts(_heap: &Heap, view: Gc<Object>) -> Option<(Gc<Object>, u64, u64)> {
    match object_kind(view) {
        ObjectKind::DataView {
            buffer,
            byte_offset,
            byte_len,
        } => Some((buffer, u64::from(byte_offset), u64::from(byte_len))),
        _ => None,
    }
}

/// Live-span check: detached buffer or an out-of-bounds view is `TypeError`
/// (the engine builtin's `dataview_resolve` semantics).
fn resolve(heap: &Heap, buf: Gc<Object>, offset: u64, len: u64) -> Result<u64, NativeError> {
    let bytes = heap.object_bytes(buf).ok_or_else(|| {
        NativeError::TypeError("DataView operation on detached ArrayBuffer".into())
    })?;
    let buf_len = bytes.len() as u64;
    if offset > buf_len || offset.saturating_add(len) > buf_len {
        return Err(NativeError::TypeError(
            "DataView is out of bounds of its ArrayBuffer".into(),
        ));
    }
    Ok(len)
}

/// Brand + bounds for element access. `le_arg` is 1 for getters, 2 for setters.
fn dv_args(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    kind: Kind,
    le_arg: usize,
) -> Result<(Gc<Object>, u64, bool), NativeError> {
    let view = match this {
        Value::Object(o) if parts(heap, o).is_some() => o,
        _ => {
            return Err(NativeError::TypeError(
                "DataView method called on incompatible receiver".into(),
            ));
        }
    };
    let (buf, offset, len) = parts(heap, view).expect("brand checked above");
    // Spec `GetViewValue`/`SetViewValue` order: convert the index first (so
    // its `valueOf` hook runs before the detached-buffer check), then the
    // buffer's live state, then the element bounds.
    let index = to_index(heap, arg(args, 0))?;
    let len = resolve(heap, buf, offset, len)?;
    let size = kind.size();
    let end = index
        .checked_add(size)
        .ok_or_else(|| NativeError::RangeError("DataView: offset out of bounds".into()))?;
    if end > len {
        return Err(NativeError::RangeError(
            "DataView: offset out of bounds".into(),
        ));
    }
    let le = arg(args, le_arg).is_truthy();
    let addr = offset
        .checked_add(index)
        .ok_or_else(|| NativeError::RangeError("DataView: offset out of bounds".into()))?;
    Ok((buf, addr, le))
}

/// Reassemble `size` bytes at `addr` in the requested byte order.
fn read_bytes(heap: &Heap, buf: Gc<Object>, addr: u64, size: u64, le: bool) -> u64 {
    let bytes = heap
        .object_bytes(buf)
        .expect("resolve checked the buffer is live");
    let start = addr as usize;
    let mut raw = 0u64;
    for i in 0..size as usize {
        let b = u64::from(bytes[start + i]);
        if le {
            raw |= b << (8 * i);
        } else {
            raw = (raw << 8) | b;
        }
    }
    raw
}

/// Emit `size` bytes at `addr` in the requested byte order.
fn write_bytes(heap: &mut Heap, buf: Gc<Object>, addr: u64, size: u64, le: bool, raw: u64) {
    for i in 0..size {
        let shift = if le { 8 * i } else { 8 * (size - 1 - i) };
        let byte = ((raw >> shift) & 0xFF) as u8;
        let at = (addr + i) as usize;
        heap.object_bytes_mut(buf)
            .expect("resolve checked the buffer is live")[at] = byte;
    }
}

/// Decode a raw bit pattern to the JS value for `kind`.
fn decode(kind: Kind, raw: u64) -> Value {
    match kind {
        Kind::Int8 => Value::Int(raw as u8 as i8 as i32),
        Kind::Uint8 => Value::Int(raw as u8 as i32),
        Kind::Int16 => Value::Int(raw as u16 as i16 as i32),
        Kind::Uint16 => js_num(raw as u16 as f64),
        Kind::Int32 => Value::Int(raw as u32 as i32),
        Kind::Uint32 => js_num(raw as u32 as f64),
        Kind::Float32 => Value::Float(f64::from(f32::from_bits(raw as u32))),
        Kind::Float64 => Value::Float(f64::from_bits(raw)),
    }
}

/// Convert the value argument to the element's raw bit pattern.
fn encode(kind: Kind, n: f64) -> u64 {
    match kind {
        Kind::Int8 => u64::from(to_int32(n) as i8 as u8),
        Kind::Uint8 => u64::from(to_int32(n) as u8),
        Kind::Int16 => u64::from(to_int32(n) as i16 as u16),
        Kind::Uint16 => u64::from(to_int32(n) as u16),
        Kind::Int32 => u64::from(to_int32(n) as u32),
        Kind::Uint32 => u64::from(to_int32(n) as u32),
        Kind::Float32 => u64::from((n as f32).to_bits()),
        Kind::Float64 => n.to_bits(),
    }
}
// ---------------------------------------------------------------------------
// Natives
// ---------------------------------------------------------------------------

/// Resolve the instance prototype from `new.target` (the VM stashes it in a
/// thread-local for native constructors). Direct native calls in tests set
/// it explicitly with `crate::vm::set_new_target`; without one the prototype
/// is `Null` (the builtin's own `proto_from_new_target` behaves identically).
fn ctor_proto(heap: &Heap) -> Value {
    match crate::vm::active_new_target() {
        Some(Value::Object(nt)) => match heap.get_property(nt, Wtf8::from_str("prototype")) {
            Some(p) => match p.value {
                Value::Object(proto) => Value::Object(proto),
                _ => Value::Null,
            },
            None => Value::Null,
        },
        _ => Value::Null,
    }
}

/// `new DataView(buffer, byteOffset?, byteLength?)` / plain-call equivalent.
/// Range errors are `RangeError`, a non-ArrayBuffer argument is `TypeError`.
fn n_dataview_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let buf_val = arg(args, 0);
    let buf = match buf_val {
        Value::Object(o) if object_kind(o) == ObjectKind::ArrayBuffer => o,
        _ => {
            return Err(NativeError::TypeError(
                "DataView: argument must be an ArrayBuffer".into(),
            ));
        }
    };
    // Spec order: ToIndex(byteOffset) before the detached check.
    let offset = if arg(args, 1).is_undefined() {
        0
    } else {
        to_index(heap, arg(args, 1))?
    };
    let buf_len = heap
        .object_bytes(buf)
        .ok_or_else(|| NativeError::TypeError("DataView: ArrayBuffer is detached".into()))?
        .len() as u64;
    if offset > buf_len {
        return Err(NativeError::RangeError(
            "DataView: byte offset out of range".into(),
        ));
    }
    let len_arg = arg(args, 2);
    let len = if len_arg.is_undefined() {
        buf_len - offset
    } else {
        to_index(heap, len_arg)?
    };
    if offset.saturating_add(len) > buf_len {
        return Err(NativeError::RangeError(
            "DataView: view out of buffer range".into(),
        ));
    }
    if heap.object_bytes(buf).is_none() {
        return Err(NativeError::TypeError(
            "DataView: ArrayBuffer is detached".into(),
        ));
    }
    let mut obj = Object::new(ObjectKind::DataView {
        buffer: buf,
        byte_offset: u32::try_from(offset)
            .map_err(|_| NativeError::RangeError("DataView: byte offset out of range".into()))?,
        byte_len: u32::try_from(len)
            .map_err(|_| NativeError::RangeError("DataView: length out of range".into()))?,
    });
    obj.prototype = ctor_proto(heap);
    let view = with_temp_root(heap, buf_val, |heap| heap.alloc_object(obj))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(view))
}

/// `get DataView.prototype.buffer`: the viewed buffer, even when detached.
fn n_buffer_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let view = match this {
        Value::Object(o) if parts(heap, o).is_some() => o,
        _ => {
            return Err(NativeError::TypeError(
                "get buffer called on incompatible receiver".into(),
            ));
        }
    };
    let (buf, _, _) = parts(heap, view).expect("brand checked above");
    Ok(Value::Object(buf))
}

/// `get DataView.prototype.byteLength`: live span; `TypeError` when detached.
fn n_byte_length_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let view = match this {
        Value::Object(o) if parts(heap, o).is_some() => o,
        _ => {
            return Err(NativeError::TypeError(
                "get byteLength called on incompatible receiver".into(),
            ));
        }
    };
    let (buf, offset, len) = parts(heap, view).expect("brand checked above");
    Ok(js_num(resolve(heap, buf, offset, len)? as f64))
}

/// `get DataView.prototype.byteOffset`: fixed offset; `TypeError` when
/// detached or out of bounds.
fn n_byte_offset_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let view = match this {
        Value::Object(o) if parts(heap, o).is_some() => o,
        _ => {
            return Err(NativeError::TypeError(
                "get byteOffset called on incompatible receiver".into(),
            ));
        }
    };
    let (buf, offset, len) = parts(heap, view).expect("brand checked above");
    resolve(heap, buf, offset, len)?;
    Ok(js_num(offset as f64))
}

macro_rules! getter {
    ($name:ident, $kind:expr) => {
        fn $name(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let (buf, addr, le) = dv_args(heap, this, args, $kind, 1)?;
            Ok(decode($kind, read_bytes(heap, buf, addr, $kind.size(), le)))
        }
    };
}
getter!(n_get_int8, Kind::Int8);
getter!(n_get_uint8, Kind::Uint8);
getter!(n_get_int16, Kind::Int16);
getter!(n_get_uint16, Kind::Uint16);
getter!(n_get_int32, Kind::Int32);
getter!(n_get_uint32, Kind::Uint32);
getter!(n_get_float32, Kind::Float32);
getter!(n_get_float64, Kind::Float64);

macro_rules! setter {
    ($name:ident, $kind:expr) => {
        fn $name(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
            let (buf, addr, le) = dv_args(heap, this, args, $kind, 2)?;
            let n = to_number_full(heap, arg(args, 1))?;
            write_bytes(heap, buf, addr, $kind.size(), le, encode($kind, n));
            Ok(Value::Undefined)
        }
    };
}
setter!(n_set_int8, Kind::Int8);
setter!(n_set_uint8, Kind::Uint8);
setter!(n_set_int16, Kind::Int16);
setter!(n_set_uint16, Kind::Uint16);
setter!(n_set_int32, Kind::Int32);
setter!(n_set_uint32, Kind::Uint32);
setter!(n_set_float32, Kind::Float32);
setter!(n_set_float64, Kind::Float64);

/// The 16 method natives in the same order as [`METHODS`].
const GETTERS: [NativeFn; 8] = [
    n_get_int8,
    n_get_uint8,
    n_get_int16,
    n_get_uint16,
    n_get_int32,
    n_get_uint32,
    n_get_float32,
    n_get_float64,
];
const SETTERS: [NativeFn; 8] = [
    n_set_int8,
    n_set_uint8,
    n_set_int16,
    n_set_uint16,
    n_set_int32,
    n_set_uint32,
    n_set_float32,
    n_set_float64,
];
// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// Install a standalone `DataView` constructor on `global`.
///
/// On any realm whose VM bootstrap already installed `DataView` (every
/// [`crate::vm::Vm`]) this is a strict no-op: the canonical builtin is not
/// replaced. On a bare `Heap` realm it installs the constructor, a prototype
/// with the three metadata accessors and all 16 element methods, and links
/// `DataView.prototype.[[Prototype]]` to `Object.prototype` when available.
///
/// Errors are `ApiError::OutOfMemory` on allocation failure; no other
/// failure mode exists. Installing twice is harmless (the second call sees
/// the own `DataView` property and returns).
pub fn install_dataview(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    // Never clobber the engine's builtin (or a host-installed constructor).
    if heap
        .get_property(global, Wtf8::from_str("DataView"))
        .is_some()
    {
        return Ok(());
    }

    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    if let Some(op) = heap.object_prototype {
        heap.set_prototype(proto, Value::Object(op));
    }
    with_temp_root(heap, Value::Object(proto), |heap| {
        // Three metadata getters (no setters): brand-checked natives that
        // read the view's unforgeable tag.
        let mut mk = |name: &str, f: NativeFn| -> Result<(), AllocError> {
            let getter =
                new_native_function(heap, &format!("get {name}"), f, 0).map_err(|_| AllocError)?;
            heap.define_accessor(
                proto,
                Wtf8::from_str(name),
                AccessorProp {
                    get: Value::Object(getter),
                    set: Value::Undefined,
                    enumerable: false,
                    configurable: true,
                },
            )
        };
        mk("buffer", n_buffer_get)?;
        mk("byteLength", n_byte_length_get)?;
        mk("byteOffset", n_byte_offset_get)?;

        // Eight getter + eight setter methods, writable/non-enumerable/
        // configurable (the standard builtin method property attributes).
        for (i, (name, _)) in METHODS.iter().enumerate() {
            let g = new_native_function(
                heap,
                &format!("get{name}"),
                GETTERS[i],
                if name.ends_with("8") { 1 } else { 2 },
            )
            .map_err(|_| AllocError)?;
            heap.define_property_str(
                proto,
                &format!("get{name}"),
                Property::data(Value::Object(g)),
            )?;
            let s = new_native_function(
                heap,
                &format!("set{name}"),
                SETTERS[i],
                if name.ends_with("8") { 2 } else { 3 },
            )
            .map_err(|_| AllocError)?;
            heap.define_property_str(
                proto,
                &format!("set{name}"),
                Property::data(Value::Object(s)),
            )?;
        }
        Ok::<(), AllocError>(())
    })?;

    let ctor = new_native_function(heap, "DataView", n_dataview_ctor, 1).map_err(|_| AllocError)?;
    with_temp_root(heap, Value::Object(ctor), |heap| {
        heap.mark_native_constructor(n_dataview_ctor);
        heap.define_property_str(
            ctor,
            "prototype",
            Property {
                value: Value::Object(proto),
                writable: false,
                enumerable: false,
                configurable: false,
            },
        )?;
        heap.define_property_str(
            proto,
            "constructor",
            Property {
                value: Value::Object(ctor),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )?;
        heap.define_property_str(global, "DataView", Property::data(Value::Object(ctor)))?;
        // Root the prototype from the global for direct-native-call tests.
        heap.define_property_str(global, PROTO_KEY, Property::data(Value::Object(proto)))?;
        heap.define_property_str(
            global,
            INSTALLED_KEY,
            Property::data(Value::Int(_ctx.0 as i32)),
        )?;
        Ok::<(), AllocError>(())
    })?;
    Ok(())
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A bare-Heap fixture: install this module on a fresh global with no VM
    /// builtins, so the constructor and methods under test are the island's
    /// own natives (a `Vm` would already carry the canonical builtin and
    /// `install_dataview` would be a no-op by design).
    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctor: Gc<Object>,
        proto: Gc<Object>,
    }

    impl Fx {
        fn new() -> Self {
            let mut heap = Heap::new();
            let global = heap
                .alloc_object(Object::new(ObjectKind::Ordinary))
                .expect("alloc global");
            install_dataview(&mut heap, global, ContextId(1)).expect("install");
            let ctor = match heap
                .get_property(global, Wtf8::from_str("DataView"))
                .expect("DataView installed")
                .value
            {
                Value::Object(o) => o,
                _ => panic!("DataView is not an object"),
            };
            let proto = match heap
                .get_property(ctor, Wtf8::from_str("prototype"))
                .expect("prototype")
                .value
            {
                Value::Object(o) => o,
                _ => panic!("prototype is not an object"),
            };
            Fx {
                heap,
                global,
                ctor,
                proto,
            }
        }

        /// Allocate a zeroed `ArrayBuffer` of `n` bytes directly (the
        /// builtin ArrayBuffer ctor is absent on this bare heap).
        fn buffer(&mut self, n: usize) -> Gc<Object> {
            let mut obj = Object {
                kind: ObjectKind::ArrayBuffer,
                ..Default::default()
            };
            obj.set_bytes(Some(vec![0u8; n].into_boxed_slice()));
            self.heap.alloc_object(obj).expect("alloc buffer")
        }

        /// Call the installed DataView constructor as `new DataView(...)`.
        fn make(&mut self, buf: Gc<Object>, offset: Option<i32>, len: Option<i32>) -> Gc<Object> {
            let mut args = vec![Value::Object(buf)];
            if let Some(o) = offset {
                args.push(Value::Int(o));
            }
            if let Some(l) = len {
                args.push(Value::Int(l));
            }
            let prev = crate::vm::set_new_target(Some(Value::Object(self.ctor)));
            let result = n_dataview_ctor(&mut self.heap, Value::Undefined, &args);
            crate::vm::set_new_target(prev);
            match result.expect("construct") {
                Value::Object(o) => o,
                _ => panic!("ctor did not return an object"),
            }
        }

        /// Invoke a method off the prototype with `view` as receiver.
        fn call(&mut self, view: Gc<Object>, name: &str, args: &[Value]) -> Value {
            let f = self
                .heap
                .get_property(self.proto, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no method {name}"))
                .value;
            let Value::Object(f) = f else {
                panic!("not an object")
            };
            let ObjectKind::NativeFunction(nf) = self.heap.get(f).kind else {
                panic!("not a native")
            };
            nf(&mut self.heap, Value::Object(view), args).expect(name)
        }

        /// Invoke a metadata getter off the prototype.
        fn get(&mut self, view: Gc<Object>, name: &str) -> Value {
            let acc = self
                .heap
                .get_accessor(self.proto, Wtf8::from_str(name))
                .unwrap_or_else(|| panic!("no accessor {name}"));
            let Value::Object(f) = acc.get else {
                panic!("no getter")
            };
            let ObjectKind::NativeFunction(nf) = self.heap.get(f).kind else {
                panic!("not native")
            };
            nf(&mut self.heap, Value::Object(view), &[]).expect(name)
        }

        fn num(v: Value) -> f64 {
            match v {
                Value::Int(i) => f64::from(i),
                Value::Float(f) => f,
                _ => panic!("not a number: {v:?}"),
            }
        }
    }

    #[test]
    fn install_is_idempotent_and_never_clobbers_builtin() {
        let mut fx = Fx::new();
        assert!(
            fx.heap
                .get_property(fx.global, Wtf8::from_str("DataView"))
                .is_some()
        );
        // A second install is a no-op (the own property is already there).
        install_dataview(&mut fx.heap, fx.global, ContextId(2)).unwrap();
        // Replacing the global property with a sentinel simulates the VM
        // builtin; install must not overwrite it.
        let sentinel = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        fx.heap
            .define_property_str(
                fx.global,
                "DataView",
                Property::data(Value::Object(sentinel)),
            )
            .unwrap();
        install_dataview(&mut fx.heap, fx.global, ContextId(3)).unwrap();
        let after = fx
            .heap
            .get_property(fx.global, Wtf8::from_str("DataView"))
            .unwrap()
            .value;
        assert_eq!(after, Value::Object(sentinel));
    }
    #[test]
    fn view_metadata_from_tag() {
        let mut fx = Fx::new();
        let buf = fx.buffer(16);
        let view = fx.make(buf, Some(4), Some(8));
        assert_eq!(Fx::num(fx.get(view, "byteOffset")), 4.0);
        assert_eq!(Fx::num(fx.get(view, "byteLength")), 8.0);
        assert_eq!(fx.get(view, "buffer"), Value::Object(buf));
    }

    #[test]
    fn defaults_cover_whole_buffer() {
        let mut fx = Fx::new();
        let buf = fx.buffer(6);
        let view = fx.make(buf, None, None);
        assert_eq!(Fx::num(fx.get(view, "byteOffset")), 0.0);
        assert_eq!(Fx::num(fx.get(view, "byteLength")), 6.0);
    }

    #[test]
    fn constructor_range_errors() {
        let mut fx = Fx::new();
        let buf = fx.buffer(4);
        let err = n_dataview_ctor(
            &mut fx.heap,
            Value::Undefined,
            &[Value::Object(buf), Value::Int(5)],
        )
        .unwrap_err();
        assert!(matches!(err, NativeError::RangeError(_)), "{err:?}");
        let err = n_dataview_ctor(
            &mut fx.heap,
            Value::Undefined,
            &[Value::Object(buf), Value::Int(2), Value::Int(3)],
        )
        .unwrap_err();
        assert!(matches!(err, NativeError::RangeError(_)), "{err:?}");
        let err = n_dataview_ctor(&mut fx.heap, Value::Undefined, &[Value::Int(3)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn constructor_runs_valueof_hook() {
        let mut fx = Fx::new();
        let buf = fx.buffer(8);
        // A tiny object with a `valueOf` native returning 2.
        let obj = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let value_of = fx
            .heap
            .alloc_object(Object::new(ObjectKind::NativeFunction(
                |_heap, _this, _args| Ok(Value::Int(2)),
            )))
            .unwrap();
        fx.heap
            .define_property_str(obj, "valueOf", Property::data(Value::Object(value_of)))
            .unwrap();
        let buf_val = Value::Object(buf);
        let base = fx.heap.protect(buf_val);
        let args = [buf_val, Value::Object(obj)];
        let result = n_dataview_ctor(&mut fx.heap, Value::Undefined, &args);
        fx.heap.release_temp(base);
        let view = match result.unwrap() {
            Value::Object(o) => o,
            _ => panic!("not an object"),
        };
        assert_eq!(Fx::num(fx.get(view, "byteOffset")), 2.0);
    }

    #[test]
    fn int8_round_trip_and_sign() {
        let mut fx = Fx::new();
        let buf = fx.buffer(4);
        let view = fx.make(buf, None, None);
        fx.call(
            view,
            "setInt8",
            &[Value::Int(0), Value::Int(-1), Value::Bool(false)],
        );
        assert_eq!(Fx::num(fx.call(view, "getInt8", &[Value::Int(0)])), -1.0);
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(0)])), 255.0);
        fx.call(view, "setInt8", &[Value::Int(1), Value::Int(200)]);
        assert_eq!(Fx::num(fx.call(view, "getInt8", &[Value::Int(1)])), -56.0);
    }

    #[test]
    fn little_and_big_endian_u16() {
        let mut fx = Fx::new();
        let buf = fx.buffer(4);
        let view = fx.make(buf, None, None);
        fx.call(
            view,
            "setUint16",
            &[Value::Int(0), Value::Int(0x1234), Value::Bool(false)],
        );
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(0)])), 18.0);
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(1)])), 52.0);
        assert_eq!(
            Fx::num(fx.call(view, "getUint16", &[Value::Int(0)])),
            4660.0
        );
        fx.call(
            view,
            "setUint16",
            &[Value::Int(2), Value::Int(0x1234), Value::Bool(true)],
        );
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(2)])), 52.0);
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(3)])), 18.0);
        assert_eq!(
            Fx::num(fx.call(view, "getUint16", &[Value::Int(2), Value::Bool(true)])),
            4660.0
        );
    }

    #[test]
    fn default_endianness_is_big() {
        let mut fx = Fx::new();
        let buf = fx.buffer(2);
        let view = fx.make(buf, None, None);
        fx.call(view, "setUint16", &[Value::Int(0), Value::Int(0x0102)]);
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(0)])), 1.0);
        assert_eq!(Fx::num(fx.call(view, "getUint8", &[Value::Int(1)])), 2.0);
    }

    #[test]
    fn signed_and_unsigned_32_bit() {
        let mut fx = Fx::new();
        let buf = fx.buffer(8);
        let view = fx.make(buf, None, None);
        fx.call(
            view,
            "setInt32",
            &[Value::Int(0), Value::Int(-1), Value::Bool(true)],
        );
        assert_eq!(
            Fx::num(fx.call(view, "getInt32", &[Value::Int(0), Value::Bool(true)])),
            -1.0
        );
        assert_eq!(
            Fx::num(fx.call(view, "getUint32", &[Value::Int(0), Value::Bool(true)])),
            4294967295.0
        );
    }

    #[test]
    fn float32_and_float64_round_trip() {
        let mut fx = Fx::new();
        let buf = fx.buffer(12);
        let view = fx.make(buf, None, None);
        fx.call(
            view,
            "setFloat32",
            &[Value::Int(0), Value::Float(1.5), Value::Bool(true)],
        );
        assert_eq!(
            Fx::num(fx.call(view, "getFloat32", &[Value::Int(0), Value::Bool(true)])),
            1.5
        );
        fx.call(
            view,
            "setFloat64",
            &[Value::Int(4), Value::Float(-2.25), Value::Bool(false)],
        );
        assert_eq!(
            Fx::num(fx.call(view, "getFloat64", &[Value::Int(4), Value::Bool(false)])),
            -2.25
        );
    }

    #[test]
    fn byte_offset_is_added_to_element_address() {
        let mut fx = Fx::new();
        let buf = fx.buffer(8);
        let view = fx.make(buf, Some(4), None);
        fx.call(
            view,
            "setUint8",
            &[Value::Int(0), Value::Int(99), Value::Bool(false)],
        );
        // The write lands at absolute byte 4 in the shared buffer.
        let whole = fx.make(buf, None, None);
        assert_eq!(Fx::num(fx.call(whole, "getUint8", &[Value::Int(3)])), 0.0);
        assert_eq!(Fx::num(fx.call(whole, "getUint8", &[Value::Int(4)])), 99.0);
    }

    #[test]
    fn out_of_bounds_element_access_throws_range_error() {
        let mut fx = Fx::new();
        let buf = fx.buffer(4);
        let view = fx.make(buf, None, None);
        let f = fx
            .heap
            .get_property(fx.proto, Wtf8::from_str("getUint32"))
            .unwrap()
            .value;
        let Value::Object(f) = f else {
            panic!("native")
        };
        let ObjectKind::NativeFunction(nf) = fx.heap.get(f).kind else {
            panic!("native")
        };
        let err = nf(&mut fx.heap, Value::Object(view), &[Value::Int(1)]).unwrap_err();
        assert!(matches!(err, NativeError::RangeError(_)), "{err:?}");
    }

    #[test]
    fn methods_reject_foreign_receivers() {
        let mut fx = Fx::new();
        let foreign = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let f = fx
            .heap
            .get_property(fx.proto, Wtf8::from_str("getUint8"))
            .unwrap()
            .value;
        let Value::Object(f) = f else {
            panic!("native")
        };
        let ObjectKind::NativeFunction(nf) = fx.heap.get(f).kind else {
            panic!("native")
        };
        let err = nf(&mut fx.heap, Value::Object(foreign), &[Value::Int(0)]).unwrap_err();
        assert!(matches!(err, NativeError::TypeError(_)), "{err:?}");
    }

    #[test]
    fn view_interoperates_with_builtin_kind_checks() {
        let mut fx = Fx::new();
        let buf = fx.buffer(1);
        let view = fx.make(buf, None, None);
        assert!(crate::builtin_reflect_proxy::is_data_view_obj(
            &fx.heap, view
        ));
    }
}
