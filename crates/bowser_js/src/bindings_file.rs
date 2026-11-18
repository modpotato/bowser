//! `File` and `FileReader`: the File API's constructor and async read
//! surface, built over [`bindings_blob`]'s byte store.
//!
//! Bowser has no native filesystem in page realms: a `File` is a named
//! `Blob` with a timestamp. Reads run on a zero-delay timer and settle
//! through the page event loop; callbacks are invoked through the
//! installed [`JsInvoker`].
//!
//! Wired in `bindings.rs`: `remove_file_context` in `remove_context`,
//! `install_file` in `install_web_apis_inner`, and `try_run_file_task` in
//! `BindingRunner::try_run_task` before the generic timer handler.
//!
//! Divergences: `FileReader.abort()` completes synchronously with an
//! `AbortError`; there are no `progress` events and no
//! `addEventListener` on readers (use the `on*` attributes). Encoding
//! labels resolve through [`bowser_encoding`] with a UTF-8 fallback.
//! A read begun while another is LOADING throws `InvalidStateError` and
//! `abort()` on an EMPTY/DONE reader is silent, matching the spec.
//! Tables are bounded by [`MAX_FILES_PER_CONTEXT`],
//! [`MAX_READERS_PER_CONTEXT`] and [`MAX_PENDING_READS`]. Only array-like
//! `parts` are enumerated (arbitrary iterables are a v1 gap), and a throwing
//! `on*` handler is reported to the host console rather than the page's
//! `task_errors` queue.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::bindings::ApiError;
use crate::bindings::{CTX_KEY, ContextId, JsInvoker, arg_to_string, err_type, with_temp_root};
use crate::builtin_object_array::to_number;
use crate::builtin_reflect_proxy::{js_num, typed_array_parts};
use crate::builtin_string_number::new_native_function;
use crate::event_loop::{ConsoleLevel, EventLoop, Task};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown, object_kind};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

const FILE_HOLDER_KEY: &str = "\u{0}bowser:file-holder";
const HOLDER_CTX_KEY: &str = "\u{0}bowser:file-holder-ctx";
const FILES_KEY: &str = "\u{0}bowser:file-files";
const READERS_KEY: &str = "\u{0}bowser:file-readers";
const FILE_CTX_KEY: &str = "\u{0}bowser:file-ctx";
const FILE_ID_KEY: &str = "\u{0}bowser:file-id";
const READER_CTX_KEY: &str = "\u{0}bowser:file-reader-ctx";
const READER_ID_KEY: &str = "\u{0}bowser:file-reader-id";
const READER_STATE_KEY: &str = "\u{0}bowser:file-reader-state";
const READER_RESULT_KEY: &str = "\u{0}bowser:file-reader-result";

const READER_EVENTS: [&str; 5] = ["loadstart", "load", "error", "abort", "loadend"];

/// Callback ids are disjoint from every other island's timer-id space.
pub const FIRST_FILE_CALLBACK_ID: u32 = 0xE100_0000;
const MAX_FILES_PER_CONTEXT: usize = 4096;
const MAX_READERS_PER_CONTEXT: usize = 4096;
const MAX_PENDING_READS: usize = 1024;
const MAX_PARTS: usize = 4096;
const MAX_BYTES_PER_FILE: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
struct FileData {
    bytes: Vec<u8>,
    name: String,
    ty: String,
    last_modified: f64,
}

#[derive(Debug, Clone)]
enum ReadKind {
    ArrayBuffer,
    BinaryString,
    DataUrl,
    Text { encoding: String },
}

#[derive(Debug, Clone)]
enum ReadOutcome {
    Text(String),
    Bytes(Vec<u8>),
    /// Chrome keeps error detail in a DOMException Bowser does not model;
    /// only the `error`/`loadend` events are observable here.
    Failed,
}

struct PendingRead {
    reader_id: u32,
    kind: ReadKind,
    /// Event-loop timer armed for this read; cancelled on teardown so a
    /// recycled context cannot receive a stale delivery.
    timer: crate::event_loop::TimerId,
}

struct FileHost {
    global: Option<Gc<Object>>,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
    next_file: u32,
    next_reader: u32,
    next_callback: u32,
    files: HashMap<u32, FileData>,
    readers: HashMap<u32, (u32, ReadOutcome)>,
    pending: HashMap<u32, PendingRead>,
    pending_sources: HashMap<u32, Vec<u8>>,
    pending_types: HashMap<u32, String>,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, FileHost>> = RefCell::new(HashMap::new());
}

fn with_host<T>(ctx: u32, f: impl FnOnce(&mut FileHost) -> T) -> Result<T, NativeError> {
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        hosts
            .get_mut(&ctx)
            .map(f)
            .ok_or_else(|| err_type("File bindings are not installed in this context"))
    })
}
// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn hidden(value: Value) -> Property {
    Property {
        value,
        writable: true,
        enumerable: false,
        configurable: false,
    }
}

fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, value: Value) -> Result<(), AllocError> {
    heap.define_property_str(obj, name, hidden(value))
}

fn def_native_fn(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    func: crate::value::NativeFn,
) -> Result<(), AllocError> {
    let f = new_native_function(heap, name, func, 0).map_err(|_| AllocError)?;
    def(heap, obj, name, Value::Object(f))
}

fn define_tag(heap: &mut Heap, proto: Gc<Object>, tag: &str) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let s = heap.alloc_str(tag)?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(s),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

fn read_only_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn this_object(this: Value, what: &str) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type(format!("{what}: incompatible receiver"))),
    }
}

fn raw_int_slot(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u32> {
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(Property {
            value: Value::Int(v),
            ..
        }) => Some(v as u32),
        _ => None,
    }
}

fn int_slot(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<u32> {
    raw_int_slot(heap, obj, key).filter(|v| *v <= i32::MAX as u32)
}

fn file_ctx_of(heap: &Heap, obj: Gc<Object>) -> Result<u32, NativeError> {
    int_slot(heap, obj, FILE_CTX_KEY)
        .or_else(|| int_slot(heap, obj, CTX_KEY))
        .ok_or_else(|| err_type("File: foreign receiver"))
}

fn reader_ctx_of(heap: &Heap, obj: Gc<Object>) -> Result<u32, NativeError> {
    int_slot(heap, obj, READER_CTX_KEY)
        .or_else(|| int_slot(heap, obj, CTX_KEY))
        .ok_or_else(|| err_type("FileReader: foreign receiver"))
}

fn holder_of(heap: &Heap, ctx: ContextId) -> Result<Gc<Object>, NativeError> {
    let global = with_host(ctx.0, |h| {
        h.global.ok_or_else(|| err_type("File: context is gone"))
    })??;
    match heap.get_property(global, Wtf8::from_str(FILE_HOLDER_KEY)) {
        Some(Property {
            value: Value::Object(h),
            ..
        }) => Ok(h),
        _ => Err(err_type("File API is not installed")),
    }
}

fn str_val(heap: &mut Heap, s: &str) -> Result<Value, NativeError> {
    Ok(Value::Str(
        heap.alloc_str(s).map_err(|_| NativeError::OutOfMemory)?,
    ))
}

/// Resolve the realm from `new.target`, falling back to the receiver's
/// hidden engine key. Plain calls fail closed like the other islands.
fn ctor_context(heap: &Heap, what: &str) -> Result<ContextId, NativeError> {
    let target = crate::vm::active_new_target()
        .ok_or_else(|| err_type(format!("Failed to construct '{what}': use 'new'")))?;
    let Value::Object(o) = target else {
        return Err(err_type(format!("Failed to construct '{what}'")));
    };
    match heap.get_property(o, Wtf8::from_str(CTX_KEY)) {
        Some(Property {
            value: Value::Int(c),
            ..
        }) if c >= 0 => Ok(ContextId(c as u32)),
        _ => Err(err_type(format!(
            "Failed to construct '{what}': foreign realm"
        ))),
    }
}

fn ctor_proto(heap: &Heap, proto: Gc<Object>) -> Value {
    match crate::vm::active_new_target() {
        Some(Value::Object(t)) => heap
            .get_property(t, Wtf8::from_str("prototype"))
            .map(|p| p.value)
            .unwrap_or(Value::Object(proto)),
        _ => Value::Object(proto),
    }
}

fn find_in_holder(heap: &Heap, ctx: u32, key: &str, id_key: &str, id: u32) -> Option<Gc<Object>> {
    let holder = holder_of(heap, ContextId(ctx)).ok()?;
    let arr = match heap.get_property(holder, Wtf8::from_str(key)) {
        Some(Property {
            value: Value::Object(a),
            ..
        }) => a,
        _ => return None,
    };
    let len = heap.dense_len(arr);
    for i in 0..len {
        let v = heap
            .get_property(arr, Wtf8::from_str(&i.to_string()))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined);
        if let Value::Object(o) = v
            && int_slot(heap, o, HOLDER_CTX_KEY) == Some(ctx)
            && int_slot(heap, o, id_key) == Some(id)
        {
            return Some(o);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn install_class(
    heap: &mut Heap,
    global: Gc<Object>,
    name: &str,
    length: u32,
    ctor_fn: crate::value::NativeFn,
    methods: &[(&str, crate::value::NativeFn)],
    accessors: &[(&str, crate::value::NativeFn)],
    ctx: ContextId,
) -> Result<(Gc<Object>, Gc<Object>), ApiError> {
    let ctor = crate::builtin_reflect_proxy::new_native_constructor(heap, name, ctor_fn, length)
        .map_err(|_| ApiError::OutOfMemory)?;
    crate::builtin_string_number::with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        crate::builtin_string_number::with_temp_root(heap, Value::Object(proto), |heap| {
            if let Some(op) = heap.object_prototype {
                heap.set_prototype(proto, Value::Object(op));
            }
            def(heap, proto, "constructor", Value::Object(ctor))?;
            for (n, f) in methods {
                def_native_fn(heap, proto, n, *f)?;
            }
            for (n, g) in accessors {
                crate::bindings::def_accessor(heap, proto, n, *g, read_only_set)?;
            }
            define_tag(heap, proto, name)?;
            def(heap, ctor, "prototype", Value::Object(proto))?;
            def(heap, ctor, CTX_KEY, Value::Int(ctx.0 as i32))?;
            def(heap, global, name, Value::Object(ctor))?;
            Ok::<(), NativeError>(())
        })?;
        Ok(ctor)
    })
    .map_err(|_| ApiError::OutOfMemory)?;
    let proto = match heap.get_property(ctor, Wtf8::from_str("prototype")) {
        Some(Property {
            value: Value::Object(p),
            ..
        }) => p,
        _ => return Err(ApiError::OutOfMemory),
    };
    Ok((ctor, proto))
}
// ---------------------------------------------------------------------------
// File constructor and accessors
// ---------------------------------------------------------------------------

fn sequence_values(heap: &Heap, arr: Gc<Object>) -> Vec<Value> {
    // Array literals created by the VM materialize their elements in the
    // property store; `dense_len` is 0 for them (the same trap the Blob
    // island documents in `bindings_blob::element`). Read `length` through
    // the property store and clamp it before walking the indices.
    let len = heap
        .get_property(arr, Wtf8::from_str("length"))
        .and_then(|p| to_number(p.value).ok())
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map(|n| (n as u64).min(MAX_PARTS as u64) as u32)
        .unwrap_or(0);
    (0..len)
        .map(|i| {
            heap.get_property(arr, Wtf8::from_str(&i.to_string()))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined)
        })
        .collect()
}

fn part_bytes(heap: &mut Heap, v: Value) -> Result<Vec<u8>, NativeError> {
    match v {
        Value::Str(s) => Ok(s.as_wtf8().to_string().into_bytes()),
        Value::Object(o) => {
            if let Some(body) = crate::bindings_blob::fetch_body_bytes_of(heap, Value::Object(o)) {
                return body.map(|(bytes, _)| bytes);
            }
            match object_kind(o) {
                ObjectKind::ArrayBuffer => Ok(heap.object_bytes(o).unwrap_or(&[]).to_vec()),
                ObjectKind::TypedArrayView { .. } => {
                    let (buf, off, len, etype) = typed_array_parts(heap, o)
                        .ok_or_else(|| err_type("part is not a typed array"))?;
                    let bytes = heap.object_bytes(buf).unwrap_or(&[]);
                    let start = off as usize;
                    let n = (len as usize).saturating_mul(etype.size());
                    if start > bytes.len() {
                        return Ok(Vec::new());
                    }
                    Ok(bytes[start..bytes.len().min(start.saturating_add(n))].to_vec())
                }
                _ => Err(err_type("File parts must be strings, Blobs, or buffers")),
            }
        }
        _ => Err(err_type("File parts must be strings, Blobs, or buffers")),
    }
}

fn file_type_option(heap: &Heap, options: Option<Gc<Object>>) -> String {
    let Some(o) = options else {
        return String::new();
    };
    let Some(p) = heap.get_property(o, Wtf8::from_str("type")) else {
        return String::new();
    };
    let s = match p.value {
        Value::Str(s) => s.as_wtf8().to_string(),
        _ => return String::new(),
    };
    if s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"-!#$%&'*+.^_`|~/".contains(&b))
    {
        s.to_ascii_lowercase()
    } else {
        String::new()
    }
}

fn file_last_modified(heap: &Heap, ctx: ContextId, options: Option<Gc<Object>>) -> f64 {
    let now = crate::bindings::web_apis_now_ms(ctx.0).unwrap_or(0.0);
    let Some(p) = options.and_then(|o| heap.get_property(o, Wtf8::from_str("lastModified"))) else {
        return now;
    };
    match to_number(p.value) {
        Ok(n) if n.is_finite() => n,
        _ => now,
    }
}

fn file_data_of(heap: &Heap, this: Value) -> Result<(u32, u32, FileData), NativeError> {
    let o = this_object(this, "File")?;
    let ctx = file_ctx_of(heap, o)?;
    let id = int_slot(heap, o, FILE_ID_KEY).ok_or_else(|| err_type("File: foreign receiver"))?;
    let data = with_host(ctx, |h| h.files.get(&id).cloned())?
        .ok_or_else(|| err_type("File is no longer reachable"))?;
    Ok((ctx, id, data))
}

fn n_file_name_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, _, data) = file_data_of(heap, this)?;
    str_val(heap, &data.name)
}

fn n_file_last_modified_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let (_, _, data) = file_data_of(heap, this)?;
    Ok(js_num(data.last_modified))
}

fn mint_file(heap: &mut Heap, ctx: ContextId, id: u32) -> Result<Value, NativeError> {
    let holder = holder_of(heap, ctx)?;
    let proto = match heap.get_property(holder, Wtf8::from_str("__file_proto")) {
        Some(Property {
            value: Value::Object(p),
            ..
        }) => p,
        _ => return Err(err_type("File API is not installed")),
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.set_prototype(obj, ctor_proto(heap, proto));
        def(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, FILE_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, HOLDER_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, FILE_ID_KEY, Value::Int(id as i32))?;
        Ok::<(), NativeError>(())
    })?;
    let files = match heap.get_property(holder, Wtf8::from_str(FILES_KEY)) {
        Some(Property {
            value: Value::Object(a),
            ..
        }) => a,
        _ => return Err(err_type("File API is not installed")),
    };
    heap.dense_push(files, Value::Object(obj))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(obj))
}

fn n_file_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_context(heap, "File")?;
    if args.is_empty() {
        return Err(err_type("Failed to construct 'File': 1 argument required"));
    }
    let mut bytes = Vec::new();
    if let Value::Object(parts) = args[0]
        && matches!(object_kind(parts), ObjectKind::Array)
    {
        for part in sequence_values(heap, parts) {
            bytes.extend_from_slice(&part_bytes(heap, part)?);
        }
    } else {
        bytes.extend_from_slice(&part_bytes(heap, args[0])?);
    }
    if bytes.len() > MAX_BYTES_PER_FILE {
        return Err(NativeError::RangeError("File is too large".into()));
    }
    let name = match args.get(1) {
        Some(v) => arg_to_string(heap, *v)?,
        None => String::new(),
    };
    let options = match args.get(2) {
        Some(Value::Object(o)) => Some(*o),
        _ => None,
    };
    let ty = file_type_option(heap, options);
    let last_modified = file_last_modified(heap, ctx, options);
    let id = with_host(ctx.0, |h| {
        if h.files.len() >= MAX_FILES_PER_CONTEXT {
            return Err(err_type("File: context file table is full"));
        }
        let id = h.next_file;
        h.next_file = h.next_file.wrapping_add(1);
        Ok(id)
    })??;
    let value = mint_file(heap, ctx, id)?;
    // A File inherits Blob.prototype (see install_file). The inherited
    // size/type/slice/read methods resolve the hidden Blob identity slots,
    // so stamp them on this instance with a clone of the same payload.
    if let Value::Object(o) = value {
        crate::bindings_blob::attach_blob_payload(heap, ctx, o, &bytes, &ty)?;
    }
    with_host(ctx.0, |h| {
        h.files.insert(
            id,
            FileData {
                bytes,
                name,
                ty,
                last_modified,
            },
        );
    })?;
    Ok(value)
}
// ---------------------------------------------------------------------------
// FileReader constructor and read requests
// ---------------------------------------------------------------------------

fn mint_reader(heap: &mut Heap, ctx: ContextId, id: u32) -> Result<Value, NativeError> {
    let holder = holder_of(heap, ctx)?;
    let proto = match heap.get_property(holder, Wtf8::from_str("__reader_proto")) {
        Some(Property {
            value: Value::Object(p),
            ..
        }) => p,
        _ => return Err(err_type("File API is not installed")),
    };
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        heap.set_prototype(obj, ctor_proto(heap, proto));
        def(heap, obj, CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, READER_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, HOLDER_CTX_KEY, Value::Int(ctx.0 as i32))?;
        def(heap, obj, READER_ID_KEY, Value::Int(id as i32))?;
        def(heap, obj, READER_STATE_KEY, Value::Int(0))?;
        def(heap, obj, READER_RESULT_KEY, Value::Null)?;
        for e in READER_EVENTS {
            // Page-visible on* attributes are ordinary writable properties.
            // Keeping them directly on the instance means a plain assignment
            // in JS is enough to arm the handler.
            heap.define_property_str(
                obj,
                &format!("on{e}"),
                Property {
                    value: Value::Null,
                    writable: true,
                    enumerable: true,
                    configurable: true,
                },
            )
            .map_err(|_| NativeError::OutOfMemory)?;
        }
        Ok::<(), NativeError>(())
    })?;
    let readers = match heap.get_property(holder, Wtf8::from_str(READERS_KEY)) {
        Some(Property {
            value: Value::Object(a),
            ..
        }) => a,
        _ => return Err(err_type("File API is not installed")),
    };
    heap.dense_push(readers, Value::Object(obj))
        .map_err(|_| NativeError::OutOfMemory)?;
    Ok(Value::Object(obj))
}

fn n_reader_ctor(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctor_context(heap, "FileReader")?;
    let id = with_host(ctx.0, |h| {
        if h.readers.len() >= MAX_READERS_PER_CONTEXT {
            return Err(err_type("FileReader: context reader table is full"));
        }
        let id = h.next_reader;
        h.next_reader = h.next_reader.wrapping_add(1);
        h.readers.insert(id, (0, ReadOutcome::Text(String::new())));
        Ok(id)
    })??;
    mint_reader(heap, ctx, id)
}

fn reader_parts(heap: &Heap, this: Value) -> Result<(u32, u32), NativeError> {
    let o = this_object(this, "FileReader")?;
    let ctx = reader_ctx_of(heap, o)?;
    let id = int_slot(heap, o, READER_ID_KEY)
        .ok_or_else(|| err_type("FileReader: incompatible receiver"))?;
    Ok((ctx, id))
}

fn file_bytes_of(heap: &Heap, v: Value) -> Result<(u32, FileData), NativeError> {
    let o = this_object(v, "FileReader")?;
    let ctx = file_ctx_of(heap, o)?;
    let id = int_slot(heap, o, FILE_ID_KEY)
        .ok_or_else(|| err_type("FileReader: source is not a File"))?;
    let data = with_host(ctx, |h| h.files.get(&id).cloned())?
        .ok_or_else(|| err_type("FileReader: source is no longer reachable"))?;
    Ok((ctx, data))
}

/// The name of a real `File` instance, for sibling modules that need to
/// name a part after it (`FormData`'s multipart serializer, whose spec
/// default filename is the `File`'s `name`). `None` for anything that is
/// not a `File` — a plain `Blob` has no name, and the caller decides the
/// fallback (`"blob"`).
///
/// The name is read from this module's host table, never off the
/// instance: `File.prototype.name` is an inherited getter, so a page can
/// shadow it with a data property and the wire would carry the lie.
pub(crate) fn file_name_of(heap: &Heap, v: Value) -> Option<String> {
    let Value::Object(o) = v else {
        return None;
    };
    let ctx = int_slot(heap, o, FILE_CTX_KEY).or_else(|| int_slot(heap, o, CTX_KEY))?;
    let id = int_slot(heap, o, FILE_ID_KEY)?;
    with_host(ctx, |h| h.files.get(&id).map(|d| d.name.clone()))
        .ok()
        .flatten()
}

/// schedule a read: reserve the pending slot, arm a zero-delay timer,
/// then fire `loadstart` synchronously on the reader.
fn begin_read(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
    kind: ReadKind,
) -> Result<Value, NativeError> {
    let (ctx, reader_id) = reader_parts(heap, this)?;
    let state = with_host(ctx, |h| h.readers.get(&reader_id).map(|s| s.0))?.unwrap_or(0);
    if state == 1 {
        return Err(err_type(
            "FileReader: InvalidStateError: a read is already in progress",
        ));
    }
    let source = args.first().copied().unwrap_or(Value::Undefined);
    let (file_ctx, file_data) = file_bytes_of(heap, source)?;
    if file_ctx != ctx {
        return Err(err_type("FileReader: source belongs to another realm"));
    }
    let (callback, loop_handle) = with_host(ctx, |h| {
        if h.pending.len() >= MAX_PENDING_READS {
            return Err(err_type("FileReader: too many pending reads"));
        }
        let callback = h.next_callback;
        h.next_callback = h.next_callback.wrapping_add(1);
        h.pending.insert(
            callback,
            PendingRead {
                reader_id,
                kind: kind.clone(),
                timer: 0,
            },
        );
        h.pending_sources.insert(callback, file_data.bytes.clone());
        h.pending_types.insert(callback, file_data.ty.clone());
        Ok((callback, h.event_loop.clone()))
    })??;
    let timer = loop_handle.set_timeout(callback, 0);
    with_host(ctx, |h| {
        if let Some(pending) = h.pending.get_mut(&callback) {
            pending.timer = timer;
        }
    })?;
    with_host(ctx, |h| {
        if let Some(slot) = h.readers.get_mut(&reader_id) {
            slot.0 = 1;
        }
    })?;
    set_reader_state(heap, this, 1)?;
    emit_event(heap, ctx, reader_id, "loadstart")?;
    Ok(Value::Undefined)
}

fn set_reader_state(heap: &mut Heap, reader: Value, state: i32) -> Result<(), NativeError> {
    let o = this_object(reader, "FileReader")?;
    def(heap, o, READER_STATE_KEY, Value::Int(state)).map_err(|_| NativeError::OutOfMemory)
}

fn n_reader_read_as_array_buffer(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    begin_read(heap, this, args, ReadKind::ArrayBuffer)
}

fn n_reader_read_as_binary_string(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    begin_read(heap, this, args, ReadKind::BinaryString)
}

fn n_reader_read_as_data_url(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    begin_read(heap, this, args, ReadKind::DataUrl)
}

fn n_reader_read_as_text(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let encoding = match args.get(1) {
        Some(Value::Str(s)) => s.as_wtf8().to_string(),
        _ => String::from("UTF-8"),
    };
    begin_read(
        heap,
        this,
        args,
        ReadKind::Text {
            encoding: encoding.to_ascii_lowercase(),
        },
    )
}

fn n_reader_abort(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (ctx, reader_id) = reader_parts(heap, this)?;
    let state = with_host(ctx, |h| h.readers.get(&reader_id).map(|s| s.0))?.unwrap_or(0);
    if state != 1 {
        // EMPTY/DONE: the spec returns before touching `result`, so a
        // completed read stays readable after a stray abort().
        return Ok(Value::Undefined);
    }
    let timers: Vec<crate::event_loop::TimerId> = with_host(ctx, |h| {
        let matched: Vec<(u32, crate::event_loop::TimerId)> = h
            .pending
            .iter()
            .filter(|(_, p)| p.reader_id == reader_id)
            .map(|(cb, p)| (*cb, p.timer))
            .collect();
        for (cb, _) in &matched {
            h.pending.remove(cb);
            h.pending_sources.remove(cb);
            h.pending_types.remove(cb);
        }
        matched.into_iter().map(|(_, timer)| timer).collect()
    })?;
    let loop_handle = with_host(ctx, |h| h.event_loop.clone())?;
    for timer in timers {
        loop_handle.clear_timeout(timer);
    }
    with_host(ctx, |h| {
        h.readers.insert(reader_id, (2, ReadOutcome::Failed));
    })?;
    set_reader_state(heap, this, 2)?;
    let reader = this_object(this, "FileReader")?;
    def(heap, reader, READER_RESULT_KEY, Value::Null)?;
    emit_event(heap, ctx, reader_id, "abort")?;
    emit_event(heap, ctx, reader_id, "loadend")?;
    Ok(Value::Undefined)
}
// ---------------------------------------------------------------------------
// Event delivery and completion
// ---------------------------------------------------------------------------

/// Mirror of `bindings_blob::build_array_buffer_value` (that helper is
/// private): one fallible allocation, one copy, canonical prototype.
fn build_array_buffer_value(heap: &mut Heap, bytes: &[u8]) -> Result<Value, Value> {
    let mut build = || -> Result<Value, NativeError> {
        if bytes.len() > u32::MAX as usize {
            return Err(NativeError::RangeError("ArrayBuffer too large".into()));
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

fn emit_event(
    heap: &mut Heap,
    ctx: u32,
    reader_id: u32,
    event_type: &str,
) -> Result<(), NativeError> {
    let Some(reader) = find_in_holder(heap, ctx, READERS_KEY, READER_ID_KEY, reader_id) else {
        return Ok(());
    };
    let event = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(event), |heap| {
        let et = str_val(heap, event_type)?;
        def(heap, event, "type", et)?;
        def(heap, event, "target", Value::Object(reader))?;
        def(heap, event, "currentTarget", Value::Object(reader))?;
        def(heap, event, "bubbles", Value::Bool(false))?;
        def(heap, event, "cancelable", Value::Bool(false))?;
        Ok::<(), NativeError>(())
    })?;
    let cb = heap
        .get_property(reader, Wtf8::from_str(&format!("on{event_type}")))
        .map(|p| p.value)
        .unwrap_or(Value::Null);
    if cb.is_null() || cb.is_undefined() {
        return Ok(());
    }
    let (invoker, loop_handle) = with_host(ctx, |h| (h.invoker.clone(), h.event_loop.clone()))?;
    if let Err(e) = invoker
        .borrow()
        .call(heap, cb, Value::Object(reader), &[Value::Object(event)])
    {
        let msg = format!("{event_type} listener: {e:?}");
        loop_handle.console_log(ConsoleLevel::Error, &[&msg]);
    }
    Ok(())
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 63) as usize] as char);
        out.push(TABLE[((triple >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn deliver(heap: &mut Heap, ctx: u32, callback: u32) -> bool {
    // Take the whole pending slot in one host borrow: no snapshot is left to
    // leak if the reader has since vanished or the target table is full.
    let (pending, source_bytes, source_type) = with_host(ctx, |h| {
        (
            h.pending.remove(&callback),
            h.pending_sources.remove(&callback),
            h.pending_types.remove(&callback),
        )
    })
    .unwrap_or((None, None, None));
    let Some(pending) = pending else {
        return false;
    };
    let Some(source_bytes) = source_bytes else {
        return true;
    };
    let Some(reader) = find_in_holder(heap, ctx, READERS_KEY, READER_ID_KEY, pending.reader_id)
    else {
        return true;
    };
    let (outcome, event_type) = match pending.kind {
        ReadKind::ArrayBuffer => (ReadOutcome::Bytes(source_bytes), "load"),
        ReadKind::BinaryString => (
            ReadOutcome::Text(
                source_bytes
                    .iter()
                    .map(|b| char::from(*b))
                    .collect::<String>(),
            ),
            "load",
        ),
        ReadKind::DataUrl => {
            let mime = source_type
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| "application/octet-stream".to_string());
            (
                ReadOutcome::Text(format!("data:{mime};base64,{}", base64(&source_bytes))),
                "load",
            )
        }
        ReadKind::Text { encoding } => {
            let enc = bowser_encoding::encoding_from_label(&encoding)
                .unwrap_or(bowser_encoding::Encoding::Utf8);
            match bowser_encoding::decode(&source_bytes, enc) {
                Ok(decoded) => (ReadOutcome::Text(decoded.text), "load"),
                Err(_) => (ReadOutcome::Failed, "error"),
            }
        }
    };
    let value = match &outcome {
        ReadOutcome::Bytes(bytes) => build_array_buffer_value(heap, bytes).unwrap_or(Value::Null),
        ReadOutcome::Text(s) => str_val(heap, s).unwrap_or(Value::Null),
        ReadOutcome::Failed => Value::Null,
    };
    with_host(ctx, |h| {
        h.readers.insert(pending.reader_id, (2, outcome));
    })
    .ok();
    set_reader_state(heap, Value::Object(reader), 2).ok();
    def(heap, reader, READER_RESULT_KEY, value).ok();
    emit_event(heap, ctx, pending.reader_id, event_type).ok();
    emit_event(heap, ctx, pending.reader_id, "loadend").ok();
    true
}

/// Hand a timer task to this island. Foreign callback ids are declined.
pub fn try_run_file_task(heap: &mut Heap, ctx: ContextId, task: &Task) -> bool {
    match *task {
        Task::FireTimer { callback, .. } if (0xE100_0000..0xE200_0000).contains(&callback) => {
            deliver(heap, ctx.0, callback)
        }
        _ => false,
    }
}
// ---------------------------------------------------------------------------
// Installation and teardown
// ---------------------------------------------------------------------------

/// Install `File` and `FileReader` into `global` for `ctx`.
///
/// Call from `install_web_apis_inner`; pass the page event loop and the
/// realm invoker, which deliver reader completions as zero-delay timers.
pub fn install_file(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
    event_loop: Rc<EventLoop>,
    invoker: Rc<RefCell<dyn JsInvoker>>,
) -> Result<(), ApiError> {
    let holder = heap.new_dense_array()?;
    let files = heap.new_dense_array()?;
    let readers = heap.new_dense_array()?;
    heap.define_property_str(
        holder,
        HOLDER_CTX_KEY,
        Property::data(Value::Int(ctx.0 as i32)),
    )?;
    heap.define_property_str(holder, FILES_KEY, Property::data(Value::Object(files)))?;
    heap.define_property_str(holder, READERS_KEY, Property::data(Value::Object(readers)))?;
    heap.define_property_str(
        global,
        FILE_HOLDER_KEY,
        Property::data(Value::Object(holder)),
    )?;

    let (_, file_proto) = install_class(
        heap,
        global,
        "File",
        2,
        n_file_ctor,
        &[],
        &[
            ("name", n_file_name_get as crate::value::NativeFn),
            (
                "lastModified",
                n_file_last_modified_get as crate::value::NativeFn,
            ),
        ],
        ctx,
    )?;
    // A File is a Blob: chain File.prototype to Blob.prototype so the
    // inherited slice()/arrayBuffer()/text()/stream() are reachable. The
    // payload lives in bindings_blob's table (stamped by n_file_ctor).
    let blob_proto = heap
        .get_property(global, Wtf8::from_str("Blob"))
        .and_then(|p| match p.value {
            Value::Object(ctor) => heap.get_property(ctor, Wtf8::from_str("prototype")),
            _ => None,
        })
        .and_then(|p| match p.value {
            Value::Object(proto) => Some(proto),
            _ => None,
        });
    if let Some(proto) = blob_proto {
        heap.set_prototype(file_proto, Value::Object(proto));
    }
    heap.define_property_str(
        holder,
        "__file_proto",
        Property::data(Value::Object(file_proto)),
    )?;

    let (_, reader_proto) = install_class(
        heap,
        global,
        "FileReader",
        0,
        n_reader_ctor,
        &[
            (
                "readAsArrayBuffer",
                n_reader_read_as_array_buffer as crate::value::NativeFn,
            ),
            (
                "readAsBinaryString",
                n_reader_read_as_binary_string as crate::value::NativeFn,
            ),
            (
                "readAsDataURL",
                n_reader_read_as_data_url as crate::value::NativeFn,
            ),
            (
                "readAsText",
                n_reader_read_as_text as crate::value::NativeFn,
            ),
            ("abort", n_reader_abort as crate::value::NativeFn),
        ],
        &[
            ("readyState", n_reader_state_get as crate::value::NativeFn),
            ("result", n_reader_result_get as crate::value::NativeFn),
        ],
        ctx,
    )?;
    heap.define_property_str(
        holder,
        "__reader_proto",
        Property::data(Value::Object(reader_proto)),
    )?;

    // `with_host` deliberately fails closed when no entry exists, so the
    // host must be seeded here before any native can resolve its realm.
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        hosts.entry(ctx.0).or_insert_with(|| FileHost {
            global: None,
            event_loop: event_loop.clone(),
            invoker: invoker.clone(),
            next_file: 0,
            next_reader: 0,
            next_callback: FIRST_FILE_CALLBACK_ID,
            files: HashMap::new(),
            readers: HashMap::new(),
            pending: HashMap::new(),
            pending_sources: HashMap::new(),
            pending_types: HashMap::new(),
        });
    });
    with_host(ctx.0, |h| h.global = Some(global)).map_err(|_| ApiError::OutOfMemory)?;
    Ok(())
}

fn n_reader_state_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "FileReader")?;
    Ok(heap
        .get_property(o, Wtf8::from_str(READER_STATE_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Int(0)))
}

fn n_reader_result_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let o = this_object(this, "FileReader")?;
    Ok(heap
        .get_property(o, Wtf8::from_str(READER_RESULT_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

/// Discard per-context bookkeeping. Readers and files minted in this realm
/// stop resolving after teardown (their hidden `ctx` slot remains, but the
/// host table is gone).
pub fn remove_file_context(ctx: ContextId) {
    let removed = HOSTS.with(|hosts| hosts.borrow_mut().remove(&ctx.0));
    if let Some(host) = removed {
        for read in host.pending.values() {
            host.event_loop.clear_timeout(read.timer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::InvokeError;
    use crate::bindings::JsInvoker;
    use crate::bindings_blob::{install_blob, remove_blob_context};
    use crate::builtin_string_number::new_native_function;
    use crate::event_loop::TaskRunner;
    use crate::vm::Vm;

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

    struct Runner<'a> {
        heap: &'a mut Heap,
        ctx: u32,
    }

    impl TaskRunner for Runner<'_> {
        fn run_task(&mut self, task: Task) {
            let _ = try_run_file_task(self.heap, ContextId(self.ctx), &task);
        }
    }

    struct Fx {
        heap: Heap,
        global: Gc<Object>,
        ctx: u32,
        invoker: Rc<RefCell<FakeInvoker>>,
        event_loop: Rc<EventLoop>,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            remove_file_context(ContextId(self.ctx));
            remove_blob_context(ContextId(self.ctx));
        }
    }

    fn setup() -> Fx {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ctx = 1955u32;
        heap.define_property_str(global, CTX_KEY, Property::data(Value::Int(ctx as i32)))
            .unwrap();
        let invoker = Rc::new(RefCell::new(FakeInvoker::default()));
        let event_loop = Rc::new(EventLoop::new());
        install_blob(
            &mut heap,
            global,
            ContextId(ctx),
            event_loop.clone(),
            invoker.clone(),
        )
        .unwrap();
        install_file(
            &mut heap,
            global,
            ContextId(ctx),
            event_loop.clone(),
            invoker.clone(),
        )
        .unwrap();
        Fx {
            heap,
            global,
            ctx,
            invoker,
            event_loop,
        }
    }

    fn global_prop(fx: &mut Fx, name: &str) -> Value {
        fx.heap
            .get_property(fx.global, Wtf8::from_str(name))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined)
    }

    fn ctor_proto(fx: &mut Fx, name: &str) -> Gc<Object> {
        let Value::Object(ctor) = global_prop(fx, name) else {
            panic!("{name} is not installed");
        };
        match fx.heap.get_property(ctor, Wtf8::from_str("prototype")) {
            Some(Property {
                value: Value::Object(p),
                ..
            }) => p,
            other => panic!("{name}.prototype missing: {other:?}"),
        }
    }

    fn construct(fx: &mut Fx, name: &str, args: &[Value]) -> Result<Value, NativeError> {
        let ctor = global_prop(fx, name);
        let prev = crate::vm::set_new_target(Some(ctor));
        let result =
            crate::builtin_object_array::call_function(&mut fx.heap, ctor, Value::Undefined, args);
        crate::vm::set_new_target(prev);
        result
    }

    fn call(fx: &mut Fx, obj: Value, proto: Gc<Object>, name: &str, args: &[Value]) -> Value {
        let Some(Property { value, .. }) = fx.heap.get_property(proto, Wtf8::from_str(name)) else {
            panic!("{name} not installed");
        };
        crate::builtin_object_array::call_function(&mut fx.heap, value, obj, args).unwrap()
    }

    fn str_of(v: Value) -> String {
        let Value::Str(s) = v else {
            panic!("expected string, got {v:?}");
        };
        s.as_wtf8().to_string()
    }

    fn handler(fx: &mut Fx, name: &'static str) -> Value {
        let f = new_native_function(&mut fx.heap, name, |_, _, _| Ok(Value::Undefined), 0).unwrap();
        Value::Object(f)
    }

    fn arm(fx: &mut Fx, reader: Value, event: &str, cb: Value) {
        let Value::Object(o) = reader else {
            panic!("reader must be an object");
        };
        fx.heap
            .define_property_str(o, &format!("on{event}"), Property::data(cb))
            .unwrap();
    }

    fn run(fx: &mut Fx) {
        let mut runner = Runner {
            heap: &mut fx.heap,
            ctx: fx.ctx,
        };
        fx.event_loop.run_until_idle(&mut runner);
    }

    fn event_types(fx: &Fx) -> Vec<String> {
        let fake = fx.invoker.borrow();
        let calls = fake.calls.borrow();
        calls
            .iter()
            .filter_map(|(_, _, args)| args.first())
            .filter_map(|v| match v {
                Value::Object(o) => fx.heap.get_property(*o, Wtf8::from_str("type")),
                _ => None,
            })
            .filter_map(|p| match p.value {
                Value::Str(s) => Some(s.as_wtf8().to_string()),
                _ => None,
            })
            .collect()
    }
    fn blob_proto(fx: &mut Fx) -> Gc<Object> {
        ctor_proto(fx, "Blob")
    }

    fn getter_value(fx: &mut Fx, proto: Gc<Object>, obj: Value, name: &str) -> Value {
        let acc = fx
            .heap
            .get_accessor(proto, Wtf8::from_str(name))
            .unwrap_or_else(|| panic!("{name} accessor missing"));
        let Value::Object(get) = acc.get else {
            panic!("{name} getter missing");
        };
        match object_kind(get) {
            ObjectKind::NativeFunction(n) => n(&mut fx.heap, obj, &[]).unwrap(),
            k => panic!("{name} getter is not native: {k:?}"),
        }
    }

    fn js_str(fx: &mut Fx, s: &str) -> Value {
        Value::Str(fx.heap.alloc_str(s).unwrap())
    }

    fn parts(fx: &mut Fx, s: &str) -> Value {
        let arr = fx.heap.new_dense_array().unwrap();
        let text = js_str(fx, s);
        fx.heap.dense_push(arr, text).unwrap();
        Value::Object(arr)
    }

    fn typed_array(fx: &mut Fx, bytes: &[u8]) -> Value {
        let mut obj = Object::new(ObjectKind::ArrayBuffer);
        obj.set_bytes(Some(bytes.to_vec().into_boxed_slice()));
        let buf = fx.heap.alloc_object(obj).unwrap();
        fx.heap
            .define_property_str(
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
        let view = fx
            .heap
            .alloc_object(Object::new(ObjectKind::TypedArrayView {
                buffer: buf,
                byte_offset: 0,
                len_elems: bytes.len() as u32,
                etype: crate::value::TypedArrayKind::Uint8,
            }))
            .unwrap();
        Value::Object(view)
    }

    fn own(fx: &Fx, obj: Value, key: &str) -> Value {
        let Value::Object(o) = obj else {
            panic!("expected object");
        };
        fx.heap
            .get_property(o, Wtf8::from_str(key))
            .map(|p| p.value)
            .unwrap_or(Value::Null)
    }

    fn make_file(fx: &mut Fx, contents: &str, name: &str, ty: &str) -> Value {
        let options = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let ty_val = js_str(fx, ty);
        fx.heap
            .define_property_str(options, "type", Property::data(ty_val))
            .unwrap();
        let p = parts(fx, contents);
        let n = js_str(fx, name);
        construct(fx, "File", &[p, n, Value::Object(options)]).unwrap()
    }

    fn make_reader(fx: &mut Fx) -> Value {
        construct(fx, "FileReader", &[]).unwrap()
    }

    #[test]
    fn globals_and_prototypes_are_installed() {
        let mut fx = setup();
        for name in ["File", "FileReader"] {
            let v = global_prop(&mut fx, name);
            assert!(matches!(v, Value::Object(_)), "{name} missing");
            let _ = ctor_proto(&mut fx, name);
        }
    }

    #[test]
    fn file_metadata_defaults_and_options() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "report.txt", "text/plain");
        let proto = ctor_proto(&mut fx, "File");
        let bproto = blob_proto(&mut fx);
        assert_eq!(
            str_of(getter_value(&mut fx, proto, file, "name")),
            "report.txt"
        );
        assert_eq!(
            str_of(getter_value(&mut fx, bproto, file, "type")),
            "text/plain"
        );
        assert_eq!(getter_value(&mut fx, bproto, file, "size"), js_num(3.0));
        let p = parts(&mut fx, "abc");
        let n = js_str(&mut fx, "x");
        let plain = construct(&mut fx, "File", &[p, n]).unwrap();
        assert_eq!(str_of(getter_value(&mut fx, bproto, plain, "type")), "");
    }

    #[test]
    fn file_accepts_blob_parts_but_rejects_foreign_parts() {
        let mut fx = setup();
        let p = parts(&mut fx, "abc");
        let blob = construct(&mut fx, "Blob", &[p]).unwrap();
        let blob_parts = fx.heap.new_dense_array().unwrap();
        fx.heap.dense_push(blob_parts, blob).unwrap();
        let n = js_str(&mut fx, "x");
        let file = construct(&mut fx, "File", &[Value::Object(blob_parts), n]).unwrap();
        let reader = make_reader(&mut fx);
        let rproto = ctor_proto(&mut fx, "FileReader");
        call(
            &mut fx,
            reader,
            rproto,
            "readAsText",
            &[file, Value::Undefined],
        );
        run(&mut fx);
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "abc");
        let fproto = ctor_proto(&mut fx, "File");
        assert_eq!(str_of(getter_value(&mut fx, fproto, file, "name")), "x");
        let n = js_str(&mut fx, "x");
        let err = construct(&mut fx, "File", &[Value::Int(7), n]).unwrap_err();
        assert!(format!("{err:?}").contains("File"), "{err:?}");
        let p = parts(&mut fx, "a");
        let file = construct(&mut fx, "File", &[p, Value::Int(3)]).unwrap();
        let fproto = ctor_proto(&mut fx, "File");
        assert_eq!(str_of(getter_value(&mut fx, fproto, file, "name")), "3");
    }

    #[test]
    fn reader_starts_empty() {
        let mut fx = setup();
        let reader = make_reader(&mut fx);
        assert_eq!(own(&fx, reader, READER_STATE_KEY), Value::Int(0));
        assert_eq!(own(&fx, reader, READER_RESULT_KEY), Value::Null);
    }

    #[test]
    fn read_as_text_decodes_and_fires_events() {
        let mut fx = setup();
        let file = make_file(&mut fx, "héllo", "u.txt", "text/plain");
        let reader = make_reader(&mut fx);
        let load = handler(&mut fx, "onload");
        let end = handler(&mut fx, "onloadend");
        arm(&mut fx, reader, "load", load);
        arm(&mut fx, reader, "loadend", end);
        let proto = ctor_proto(&mut fx, "FileReader");
        call(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        assert_eq!(own(&fx, reader, READER_STATE_KEY), Value::Int(1));
        run(&mut fx);
        assert_eq!(own(&fx, reader, READER_STATE_KEY), Value::Int(2));
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "héllo");
        assert_eq!(event_types(&fx), ["load", "loadend"]);
    }

    #[test]
    fn read_as_array_buffer_exposes_bytes() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.bin", "");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        call(&mut fx, reader, proto, "readAsArrayBuffer", &[file]);
        run(&mut fx);
        let result = own(&fx, reader, READER_RESULT_KEY);
        let Value::Object(o) = result else {
            panic!("result is not an ArrayBuffer: {result:?}");
        };
        assert_eq!(
            fx.heap.object_bytes(o).map(<[u8]>::to_vec),
            Some(b"abc".to_vec())
        );
    }
    fn call_err(
        fx: &mut Fx,
        obj: Value,
        proto: Gc<Object>,
        name: &str,
        args: &[Value],
    ) -> NativeError {
        let Some(Property { value, .. }) = fx.heap.get_property(proto, Wtf8::from_str(name)) else {
            panic!("{name} not installed");
        };
        crate::builtin_object_array::call_function(&mut fx.heap, value, obj, args).unwrap_err()
    }

    #[test]
    fn read_as_data_url_and_binary_string() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.txt", "text/plain");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        call(
            &mut fx,
            reader,
            proto,
            "readAsDataURL",
            &[file, Value::Undefined],
        );
        run(&mut fx);
        assert_eq!(
            str_of(own(&fx, reader, READER_RESULT_KEY)),
            "data:text/plain;base64,YWJj"
        );

        let reader2 = make_reader(&mut fx);
        let file2 = make_file(&mut fx, "héllo", "u.txt", "");
        call(
            &mut fx,
            reader2,
            proto,
            "readAsBinaryString",
            &[file2, Value::Undefined],
        );
        run(&mut fx);
        assert_eq!(str_of(own(&fx, reader2, READER_RESULT_KEY)), "hÃ©llo");
    }

    #[test]
    fn typed_array_parts_and_explicit_encoding() {
        let mut fx = setup();
        let bytes = typed_array(&mut fx, &[0x41, 0x00, 0x42, 0x00]);
        let options = fx
            .heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let name = js_str(&mut fx, "u.txt");
        let file = construct(&mut fx, "File", &[bytes, name, Value::Object(options)]).unwrap();
        let _file_proto = ctor_proto(&mut fx, "File");
        let bproto = blob_proto(&mut fx);
        assert_eq!(getter_value(&mut fx, bproto, file, "size"), js_num(4.0));
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        let label = js_str(&mut fx, "utf-16le");
        call(&mut fx, reader, proto, "readAsText", &[file, label]);
        run(&mut fx);
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "AB");
    }

    #[test]
    fn abort_clears_result_and_fires_abort_events() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.txt", "");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        let onabort = handler(&mut fx, "onabort");
        arm(&mut fx, reader, "abort", onabort);
        let onend = handler(&mut fx, "onloadend");
        arm(&mut fx, reader, "loadend", onend);
        call(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        call(&mut fx, reader, proto, "abort", &[]);
        assert_eq!(own(&fx, reader, READER_STATE_KEY), Value::Int(2));
        assert_eq!(own(&fx, reader, READER_RESULT_KEY), Value::Null);
        assert_eq!(event_types(&fx), ["abort", "loadend"]);
        run(&mut fx);
        assert_eq!(event_types(&fx), ["abort", "loadend"]);
    }

    #[test]
    fn overlapping_read_throws_and_abort_after_done_is_silent() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.txt", "");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        let onabort = handler(&mut fx, "onabort");
        arm(&mut fx, reader, "abort", onabort);
        call(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        let err = call_err(&mut fx, reader, proto, "readAsArrayBuffer", &[file]);
        assert!(format!("{err:?}").contains("InvalidStateError"), "{err:?}");
        call(&mut fx, reader, proto, "abort", &[]);
        assert_eq!(event_types(&fx), ["abort"]);
        run(&mut fx);
        assert_eq!(event_types(&fx), ["abort"]);
        assert_eq!(own(&fx, reader, READER_RESULT_KEY), Value::Null);
        call(&mut fx, reader, proto, "abort", &[]);
        assert_eq!(event_types(&fx), ["abort"]);
        // DONE does not block a subsequent read.
        call(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        run(&mut fx);
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "abc");
        // A second abort on a DONE reader is a no-op: it must preserve the
        // successful read's result (the spec returns before touching it).
        call(&mut fx, reader, proto, "abort", &[]);
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "abc");
        assert_eq!(event_types(&fx), ["abort"]);
    }

    #[test]
    fn foreign_receiver_and_bad_arguments_throw() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.txt", "");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        let global = Value::Object(fx.global);
        let err = call_err(
            &mut fx,
            global,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        assert!(format!("{err:?}").contains("FileReader"), "{err:?}");
        let err = call_err(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[Value::Int(4), Value::Undefined],
        );
        assert!(format!("{err:?}").contains("File"), "{err:?}");
    }

    #[test]
    fn vm_constructs_file_from_js_array_parts() {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install page APIs"),
        );
        let result = vm
            .eval(
                "(function(){ var f = new File(['abc','de'], 'x.txt', {type:'text/plain'}); \
                 return [f.size, f.name, f.type, f instanceof Blob, f instanceof File,                  f.slice(1,3).size, typeof f.arrayBuffer].join(','); })()",
            )
            .expect("eval");
        let Value::Str(s) = result else {
            panic!("expected string, got {result:?}");
        };
        // A File carries the Blob identity slots, so inherited Blob methods
        // (`slice`, `arrayBuffer`) operate on the File's own payload.
        assert_eq!(
            s.as_wtf8().to_string(),
            "5,x.txt,text/plain,true,true,2,function"
        );
        remove_file_context(ctx);
    }

    #[test]
    fn read_without_handlers_still_completes() {
        let mut fx = setup();
        let file = make_file(&mut fx, "abc", "a.txt", "");
        let reader = make_reader(&mut fx);
        let proto = ctor_proto(&mut fx, "FileReader");
        call(
            &mut fx,
            reader,
            proto,
            "readAsText",
            &[file, Value::Undefined],
        );
        run(&mut fx);
        assert_eq!(own(&fx, reader, READER_STATE_KEY), Value::Int(2));
        assert_eq!(str_of(own(&fx, reader, READER_RESULT_KEY)), "abc");
        assert!(fx.invoker.borrow().calls.borrow().is_empty());
    }
}
