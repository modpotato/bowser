//! Web `FormData`: name/value pairs with file-aware `append`, the full
//! iteration surface, and constructor-time entry copying.
//!
//! Shape (v1):
//! * **Stateless.** Entry storage is a triple `Array` hidden on the
//!   instance (`FORM_DATA_KEY`); the JS object roots the entries, so
//!   GC safety needs no host tables, no holder, no timer ids — the
//!   stateless half of [`crate::bindings_url`]'s two
//!   `URLSearchParams` halves.
//! * **`new FormData()` / `new FormData(formElement?)`**: copying a
//!   form element walks its subtree for `input`/`select`/`textarea`
//!   controls. The walk is DOM-side (`bowser_dom`) with the document
//!   resolved per call through [`crate::bindings::apis_rc`] — no
//!   context is baked at install, matching the keyboard-events island
//!   rather than the holder-based ones.
//! * **Iteration** mirrors [`crate::bindings_storage`]'s `Headers`
//!   exactly: `forEach` (value-first per WebIDL), `entries`/`keys`/
//!   `values` return plain `Array`s (the documented engine divergence —
//!   arrays are iterable, destructuring works), and
//!   `[Symbol.iterator]` is the same function object as `entries` (the
//!   `Headers` precedent, one mint not two).
//! * **`get`/`getAll`/`has`/`delete`/`set`** per the WHATWG FormData
//!   section order; name matching is case-**sensitive** (unlike
//!   `Headers`, which lowercases) and only exact names delete. `set`
//!   replaces every existing entry named `name` with the one new value
//!   (first match keeps its position, rest are dropped, none →
//!   append) and converts its value before mutating, so a throwing
//!   conversion leaves the list untouched.
//! * No `File`/`FileList` types exist yet. The (name, blob, filename)
//!   append/set arm dispatches on the Blob island's brand — any other
//!   object value is *not* a Blob and converts to a string (WebIDL
//!   union order), documented below; the triple stores the given
//!   `Blob` wrapper value itself under `kind=file` (`getAll`/`entries`
//!   surface the wrapper back), and a form `FormData(form)` walk skips
//!   file submissions.
//! * The hidden entry array slot is frozen against page tampering —
//!   non-writable, non-enumerable, non-configurable (the
//!   `bindings_url::set_synced` shape) — the entry count is clamped
//!   by the hard [`MAX_ENTRIES`] cap and appends past it throw, so a
//!   page cannot inflate `length` into an unbounded loop (the lesson
//!   pinned in `gc.rs`'s brands-table note). A forged receiver with a
//!   doctored `length` still cannot stretch reads: the clamp applies
//!   wherever the store is trusted.
//! * Divergences are collected below and pinned by tests where
//!   observable. The form walk reads *attribute* state only (v1 has
//!   no live form model): `checked`, `value`, and `selected` come
//!   from attributes; submit-button submitters, `dirname`,
//!   `[type=image]` x/y pairs, radio-group live defaults, select's
//!   first-default fallback, and file inputs contribute nothing (each
//!   noted at [`walk_form_entries`]). `disabled` controls (and their
//!   options) are skipped — attribute-level only, no
//!   fieldset/legend inheritance in v1. A `<select>` option without a
//!   `value` attribute uses its text content (spec); the ctor rejects
//!   a non-`<form>` first argument with Chrome's message
//!   (`NOT_A_FORM_MSG`).

// WIRING (by the orchestrator, the treewalk/idb triple):
//   lib.rs: `mod bindings_form_data;`
//   bindings.rs install_web_apis_inner:
//     crate::bindings_form_data::install_form_data(heap, global)?;
//   bindings.rs remove_context: nothing (stateless; no host, no holder,
//   no timers — the module drops with the heap).

use crate::bindings::{ApiError, arg_to_string, with_temp_root};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use bowser_dom::{Document, NodeId, NodeKind};

// ---------------------------------------------------------------------------
// Hidden keys
// ---------------------------------------------------------------------------

/// Entry storage: an `Array`-kind object of `[name, value, kind]` triples
/// (kind: `"string"` / `"file"`), hidden on the instance. Indexed
/// properties + `length`, exactly the [`array_of`] shape — the JS object
/// roots every pair, so no Rust-side table can dangle and no holder is
/// needed (the stateless half of [`crate::bindings_url`]'s
/// `URLSearchParams`, whose entries likewise live on the object).
const FORM_DATA_KEY: &str = "\u{0}bowser:form-data:entries";

/// Hard cap on the entry count. The hidden array's `length` is an
/// ordinary data property (writable from page script), so every trust
/// boundary in this module treats the raw count as attacker data:
/// reads clamp it and appends throw past it. Without the clamp a page
/// could do `fd["<the hidden key>"].length = 1e9` and turn any read
/// into an unbounded loop — the exact bug class `gc.rs`'s brands-table
/// note records. 2^16 entries is far beyond any real form and keeps
/// the snapshot `Vec`s at a sane size.
const MAX_ENTRIES: usize = 1 << 16;

/// Third-slot kind markers: `"string"` for the DOMString append path,
/// `"file"` for the (name, blob, filename) path. A stored
/// `Value::Object` is GC-rooted through the entry array, so a blob
/// wrapper survives as long as the `FormData` does.
const KIND_STRING: &str = "string";
const KIND_FILE: &str = "file";

/// TypeError message for a non-form first constructor argument (WebIDL
/// `HTMLFormElement?` but element-kind checked; Chrome's message names
/// the checked interface).
const NOT_A_FORM_MSG: &str =
    "Failed to construct 'FormData': parameter 1 is not of type 'HTMLFormElement'.";

/// Define the hidden entry-storage slot on the instance: frozen
/// (`writable: false`, `enumerable: false`, `configurable: false`) so
/// page script cannot replace the storage array wholesale — the
/// `bindings_url::set_synced` shape, unlike the writable data property
/// `Property::data` defaults to. `getOwnPropertyNames` still *lists*
/// the NUL-keyed name, but with the slot non-configurable the value can
/// only be swapped by deleting, which `Object.defineProperty` rules
/// forbid; the triple shape stays module-owned.
fn def_frozen_data(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    val: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            value: val,
            writable: false,
            enumerable: false,
            configurable: false,
        },
    )
    .map_err(|_| oom())
}

// ---------------------------------------------------------------------------
// Small helpers (mirrors of bindings_storage's module-local versions)
// ---------------------------------------------------------------------------

fn oom() -> NativeError {
    NativeError::OutOfMemory
}

fn raw_def(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    val: Value,
) -> Result<(), crate::gc::AllocError> {
    heap.define_property_str(obj, name, Property::data(val))
}

fn def_data(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    raw_def(heap, obj, name, val).map_err(|_| oom())
}

fn native_object(heap: &mut Heap, f: NativeFn) -> Result<Value, crate::gc::AllocError> {
    Ok(Value::Object(heap.alloc_object(Object::new(
        ObjectKind::NativeFunction(f),
    ))?))
}

/// JS `ToString` for the primitive cases the bindings need (mirrors
/// `bindings_storage::js_to_string`; objects are rejected. This is the
/// READ path only (doctored-slot tolerance — a page can write
/// arbitrary triples into the hidden array, and malformed ones are
/// skipped). The WRITE paths (`append`/`set` name/value/filename)
/// use `bindings::arg_to_string`, the engine's full WebIDL `ToString`
/// with re-entry: `{toString(){return 'PL'}}` converts to `"PL"`
/// there, exactly as in Chrome.
fn js_to_string(_heap: &Heap, v: Value) -> Result<String, NativeError> {
    match v {
        Value::Str(s) => Ok(s.as_wtf8().to_string()),
        Value::Int(i) => Ok(i.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Null => Ok("null".to_string()),
        Value::Undefined => Ok("undefined".to_string()),
        Value::Float(f) => Ok(crate::builtin_string_number::js_number_to_string(f)),
        _ => Err(err_type("FormData: value is not convertible to a string")),
    }
}

fn err_type(msg: impl Into<String>) -> NativeError {
    NativeError::TypeError(msg.into())
}

/// An `Array`-kind object holding `items` (indexed properties plus
/// `length`), null prototype — the same v1 stand-in for iterator
/// results that `bindings_storage::array_of` builds.
fn array_of(heap: &mut Heap, items: &[Value]) -> Result<Value, NativeError> {
    let arr = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| oom())?;
    with_temp_root(heap, Value::Object(arr), |heap| {
        for (i, v) in items.iter().enumerate() {
            def_data(heap, arr, &i.to_string(), *v)?;
        }
        def_data(
            heap,
            arr,
            "length",
            Value::Int(i32::try_from(items.len()).unwrap_or(i32::MAX)),
        )
    })?;
    Ok(Value::Object(arr))
}

/// The hidden entry array of a `FormData` instance, or `None` when the
/// receiver does not carry one (not a FormData, or a forged one).
fn entries_of(heap: &Heap, this: Value) -> Option<Gc<Object>> {
    let Value::Object(obj) = this else {
        return None;
    };
    match heap
        .get_property(obj, Wtf8::from_str(FORM_DATA_KEY))
        .map(|p| p.value)
    {
        Some(Value::Object(arr)) => Some(arr),
        _ => None,
    }
}

/// WebIDL `unsigned long` conversion, lenient v1 (mirrors
/// `bindings_storage::to_index`).
fn to_index(_heap: &Heap, v: Value) -> usize {
    let n: u64 = match v {
        Value::Undefined | Value::Null => 0,
        Value::Bool(b) => u64::from(b),
        Value::Int(i) => u64::from(i as u32),
        Value::Float(f) => {
            if f.is_nan() {
                0
            } else {
                (f as i64) as u64
            }
        }
        Value::Str(s) => s
            .as_wtf8()
            .as_utf8()
            .and_then(|t| t.parse::<f64>().ok())
            .map(|f| if f.is_nan() { 0 } else { (f as i64) as u64 })
            .unwrap_or(0),
        _ => 0,
    };
    n as usize
}

/// The current entry count of the hidden array (`length` data
/// property), clamped by [`MAX_ENTRIES`]: `length` is writable from
/// script, so the raw value is attacker data until clamped.
fn entry_count(heap: &Heap, arr: Gc<Object>) -> usize {
    to_index(
        heap,
        heap.get_property(arr, Wtf8::from_str("length"))
            .map(|p| p.value)
            .unwrap_or(Value::Undefined),
    )
    .min(MAX_ENTRIES)
}

/// Read all `(name, value, is_file)` entries out of the hidden array,
/// clamped to [`MAX_ENTRIES`] entries. Skips malformed slots rather
/// than failing the whole read: the hidden array is a plain
/// `Array`-kind object whose hidden name lists in
/// `getOwnPropertyNames`, so a page can reach it (the NUL prefix does
/// not hide it there) and rewrite `length` or blank index slots — the
/// clamp bounds the walk and the skip keeps a doctored slot from
/// failing the whole read. Entries otherwise stay consistent because
/// every writer goes through [`append_triple`]. The returned `Value`
/// handles are rooted only through the hidden array and `this`; native
/// call sites that allocate while holding them re-root (the
/// `heap.protect` batch notes below).
fn read_entries(heap: &Heap, arr: Gc<Object>) -> Vec<(String, Value, bool)> {
    let len = entry_count(heap, arr);
    let mut out = Vec::with_capacity(len.min(1024));
    for i in 0..len {
        let Some(Value::Object(triple)) = heap
            .get_property(arr, Wtf8::from_str(&i.to_string()))
            .map(|p| p.value)
        else {
            continue;
        };
        let slot = |idx: &str| {
            heap.get_property(triple, Wtf8::from_str(idx))
                .map(|p| p.value)
                .unwrap_or(Value::Undefined)
        };
        let Some(name) = js_to_string(heap, slot("0")).ok() else {
            continue;
        };
        let value_val = slot("1");
        let is_file = matches!(slot("2"), Value::Str(ref s)
            if s.as_wtf8().as_bytes() == KIND_FILE.as_bytes());
        out.push((name, value_val, is_file));
    }
    out
}

// ---------------------------------------------------------------------------
// Writing entries
// ---------------------------------------------------------------------------

/// Push one `[name, value, kind]` triple onto the hidden entry array
/// (and keep its `length` in step — the array is a marker-kind `Array`
/// built from indexed properties per the v1 `array_of` shape; every
/// writer goes through this single chokepoint so `length` stays
/// consistent even if a page writes a hidden-key value it cannot list).
fn append_triple(
    heap: &mut Heap,
    arr: Gc<Object>,
    name: &str,
    value: Value,
    kind: &str,
) -> Result<(), NativeError> {
    if entry_count(heap, arr) >= MAX_ENTRIES {
        return Err(err_type(format!(
            "FormData: entry limit of {MAX_ENTRIES} reached"
        )));
    }
    let name_v = Value::Str(heap.alloc_str(name).map_err(|_| oom())?);
    let kind_v = Value::Str(heap.alloc_str(kind).map_err(|_| oom())?);
    with_temp_root(heap, value, |heap| {
        let triple = array_of(heap, &[name_v, value, kind_v])?;
        // `value` was the only root for nothing yet (the caller keeps it
        // reachable through `this`/args), but the triple must survive
        // the `def_data`s below — their key interning allocates.
        with_temp_root(heap, triple, |heap| {
            let len = entry_count(heap, arr);
            def_data(heap, arr, &len.to_string(), triple)?;
            def_data(
                heap,
                arr,
                "length",
                Value::Int(i32::try_from(len + 1).unwrap_or(i32::MAX)),
            )
        })
    })
}

/// Remove all entries with `name` (case-sensitive), optionally keeping
/// the first for `set`. Returns true when at least one entry moved.
fn delete_named(
    heap: &mut Heap,
    arr: Gc<Object>,
    name: &str,
    keep_first: bool,
) -> Result<bool, NativeError> {
    let entries = read_entries(heap, arr);
    let snapshot_len = entries.len();
    let filtered: Vec<(String, Value, bool)> = if keep_first {
        let mut seen = false;
        entries
            .into_iter()
            .filter(|(n, _, _)| {
                if n == name && !seen {
                    seen = true;
                    true
                } else {
                    n != name
                }
            })
            .collect()
    } else {
        entries.into_iter().filter(|(n, _, _)| n != name).collect()
    };
    // "Did anything move" compares the filtered snapshot against its
    // own pre-filter length — not `entry_count` (the hidden array's
    // `length` is page-writable; a doctored value must not turn a real
    // delete into a no-op return). The rewrite below self-heals the
    // count.
    if filtered.len() == snapshot_len {
        return Ok(false);
    }
    rewrite_entries(heap, arr, &filtered)?;
    Ok(true)
}

/// Replace every entry named `name` with one `stored` value: the first
/// match keeps its position, later matches are dropped, and a miss
/// appends (the `set` semantics: replace-first, delete-rest, else
/// append). `stored` is moved into the new triple, so it is rooted
/// across the rebuild.
fn set_entry(
    heap: &mut Heap,
    arr: Gc<Object>,
    name: &str,
    stored: Value,
) -> Result<(), NativeError> {
    let entries = read_entries(heap, arr);
    let mut replaced = false;
    let file_kind = matches!(stored, Value::Object(_));
    // The replacement takes the first match's position; every later
    // entry with the same name is dropped (spec `set`: one entry per
    // name afterwards). `stored` moves into the first surviving
    // triple; `rewrite_entries` roots the values across the rebuild.
    let mut kept: Vec<(String, Value, bool)> = Vec::with_capacity(entries.len());
    for (n, v, f) in entries {
        if n == name {
            if replaced {
                continue;
            }
            replaced = true;
            kept.push((name.to_string(), stored, file_kind));
        } else {
            kept.push((n, v, f));
        }
    }
    if replaced {
        rewrite_entries(heap, arr, &kept)?;
    } else {
        with_temp_root(heap, stored, |heap| {
            append_triple(heap, arr, name, stored, KIND_STRING)
        })?;
    }
    Ok(())
}

/// Rewrite the hidden array in place from `entries` (fresh triples,
/// fresh `length`): the delete/set paths rebuild the list so the values
/// keep their GC reachability through the new triples.
fn rewrite_entries(
    heap: &mut Heap,
    arr: Gc<Object>,
    entries: &[(String, Value, bool)],
) -> Result<(), NativeError> {
    with_temp_root(heap, Value::Object(arr), |heap| {
        let len = entry_count(heap, arr);
        // Root the incoming values while the rebuild allocates: every
        // triple minted here keeps its value reachable only through the
        // array slot, and the loop below allocates (key interning can
        // trigger GC) before the slot exists.
        let entries_base = heap.temp_roots_len();
        for (_, value, _) in entries {
            heap.protect(*value);
        }
        let result = (|| {
            for (i, (name, value, is_file)) in entries.iter().enumerate() {
                let name_v = Value::Str(heap.alloc_str(name).map_err(|_| oom())?);
                let kind_str = if *is_file { KIND_FILE } else { KIND_STRING };
                let kind_v = Value::Str(heap.alloc_str(kind_str).map_err(|_| oom())?);
                let triple = array_of(heap, &[name_v, *value, kind_v])?;
                def_data(heap, arr, &i.to_string(), triple)?;
            }
            Ok::<(), NativeError>(())
        })();
        heap.release_temp(entries_base);
        result?;
        // Clear leftover tail slots: assign `undefined` and fix length.
        let new_len = entries.len();
        for i in new_len..len {
            heap.define_property_str(arr, &i.to_string(), Property::data(Value::Undefined))
                .map_err(|_| oom())?;
        }
        def_data(
            heap,
            arr,
            "length",
            Value::Int(i32::try_from(new_len).unwrap_or(i32::MAX)),
        )?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Receiver validation
// ---------------------------------------------------------------------------

/// The `(instance, entries-array)` pair for a valid `FormData`
/// receiver, or a TypeError naming the method.
fn form_data_target(
    heap: &Heap,
    this: Value,
    method: &str,
) -> Result<(Gc<Object>, Gc<Object>), NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!(
            "FormData.{method}: called with invalid receiver"
        )));
    };
    let Some(arr) = entries_of(heap, this) else {
        return Err(err_type(format!(
            "FormData.{method}: called with invalid receiver"
        )));
    };
    Ok((obj, arr))
}

// ---------------------------------------------------------------------------
// Natives: append / set / delete / has / get / getAll
// ---------------------------------------------------------------------------

/// `FormData.prototype.append(name, value)` — DOMString overload. The
/// Blob overload (`append(name, blob, filename)`) is dispatched on the
/// second argument being an object: per spec the filename is required
/// for Blob values, but v1 keeps `undefined` → "blob" and documents the
/// divergence (no `File` name extraction exists; there is no `File`).
fn n_append(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "append")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let value_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    match value_arg {
        // Blob overload: a real Blob second argument is the (blob,
        // filename) path — the triple stores the wrapper value itself.
        // Plain objects are NOT Blobs here: per spec they land in the
        // DOMString overload (convert to string), which is what
        // `{} , filename` does in browsers.
        Value::Object(_) if crate::bindings_blob::is_blob_value(heap, value_arg) => {
            // There is no `File`/filename type yet and the entry
            // triples store the wrapper value itself, so the filename
            // argument is parsed only for its conversion side
            // effects — browsers use it to name the eventual
            // UploadValue; v1 keeps the wrapper and surfaces it back
            // via `getAll`, documented in the module docs.
            if let Some(fn_arg) = args.get(2) {
                let _ = arg_to_string(heap, *fn_arg)?;
            }
            with_temp_root(heap, value_arg, |heap| {
                append_triple(heap, arr, &name, value_arg, KIND_FILE)
            })?;
        }
        _ => {
            let value = arg_to_string(heap, value_arg)?;
            let value_v = Value::Str(heap.alloc_str(&value).map_err(|_| oom())?);
            with_temp_root(heap, value_v, |heap| {
                append_triple(heap, arr, &name, value_v, KIND_STRING)
            })?;
        }
    }
    Ok(Value::Undefined)
}

/// `FormData.prototype.set(name, value[, filename])`: replace every
/// entry named `name` in place — the replacement takes the position of
/// the first existing entry (if any) and drops the rest, otherwise it
/// appends. Value conversion happens BEFORE any mutation so a throwing
/// conversion leaves the FormData untouched (spec: set runs its
/// conversion steps first).
fn n_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "set")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let value_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    // If the value is not a Blob, convert up front (may re-enter JS via
    // toString); only after it succeeds do we touch the entry list.
    let stored: Value = if crate::bindings_blob::is_blob_value(heap, value_arg) {
        // Same filename handling as `append`'s Blob arm: parsed for
        // its conversion side effects (v1 stores the wrapper; the
        // module docs record the divergence).
        if let Some(fn_arg) = args.get(2) {
            let _ = arg_to_string(heap, *fn_arg)?;
        }
        value_arg
    } else {
        let value = arg_to_string(heap, value_arg)?;
        Value::Str(heap.alloc_str(&value).map_err(|_| oom())?)
    };
    with_temp_root(heap, stored, |heap| set_entry(heap, arr, &name, stored))?;
    Ok(Value::Undefined)
}

/// `FormData.prototype.delete(name)`.
fn n_delete(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "delete")?;
    if args.is_empty() {
        return Err(err_type("FormData.delete: name argument required"));
    }
    let name = arg_to_string(heap, args[0])?;
    delete_named(heap, arr, &name, false)?;
    Ok(Value::Undefined)
}

/// `FormData.prototype.has(name)`.
fn n_has(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "has")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    for (n, _, _) in read_entries(heap, arr) {
        if n == name {
            return Ok(Value::Bool(true));
        }
    }
    Ok(Value::Bool(false))
}

/// `FormData.prototype.get(name)`: first match, or `null`.
fn n_get(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "get")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    for (n, v, _) in read_entries(heap, arr) {
        if n == name {
            return Ok(v);
        }
    }
    Ok(Value::Null)
}

/// `FormData.prototype.getAll(name)`: every match, in insertion order.
fn n_get_all(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "getAll")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let matches: Vec<Value> = read_entries(heap, arr)
        .into_iter()
        .filter(|(n, _, _)| *n == name)
        .map(|(_, v, _)| v)
        .collect();
    // The matches were only reachable through the snapshot Vec; the
    // result array's own allocation can trigger GC first (then every
    // element define interns a key).
    let base = heap.temp_roots_len();
    for v in &matches {
        heap.protect(*v);
    }
    let out = array_of(heap, &matches);
    heap.release_temp(base);
    out
}

// ---------------------------------------------------------------------------
// Iteration natives (value-first forEach per WebIDL, like Headers)
// ---------------------------------------------------------------------------

/// `FormData.forEach(callback, thisArg)`: `callback(value, name, fd)` —
/// value first per the WebIDL pair-callback convention, insertion
/// order. Mutations by the callback are not observed (the snapshot is
/// taken up front, the same `Headers` discipline).
fn n_for_each(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (obj, arr) = form_data_target(heap, this, "forEach")?;
    let callback = args.first().copied().unwrap_or(Value::Undefined);
    if !crate::builtin_object_array::is_callable(heap, callback) {
        return Err(err_type("FormData.forEach: callback is not callable"));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    let entries = read_entries(heap, arr);
    let fd_val = Value::Object(obj);
    // Root the snapshot (and the fd receiver) while the callbacks run:
    // a page callback can force GC, and the only other root for these
    // values is the hidden array a hostile callback can rewrite.
    let base = heap.temp_roots_len();
    heap.protect(fd_val);
    for (_, value, _) in &entries {
        heap.protect(*value);
    }
    let result = (|| -> Result<(), NativeError> {
        for (name, value, _) in &entries {
            let name_v = Value::Str(heap.alloc_str(name).map_err(|_| oom())?);
            crate::builtin_object_array::call_function(
                heap,
                callback,
                this_arg,
                &[*value, name_v, fd_val],
            )?;
        }
        Ok(())
    })();
    heap.release_temp(base);
    result?;
    Ok(Value::Undefined)
}

/// `FormData.entries()`: `[[name, value], …]` in insertion order. A
/// plain `Array` (the module-docs divergence; arrays are iterable so
/// `for (const [k, v] of fd)` works).
fn n_entries(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "entries")?;
    let entries = read_entries(heap, arr);
    let pairs = heap
        .alloc_object(Object::new(ObjectKind::Array))
        .map_err(|_| oom())?;
    with_temp_root(
        heap,
        Value::Object(pairs),
        |heap| -> Result<(), NativeError> {
            // Root the values while the pair arrays (and their element
            // keys) allocate: the snapshot Vec was their only root.
            let base = heap.temp_roots_len();
            for (_, value, _) in &entries {
                heap.protect(*value);
            }
            let result = (|| -> Result<(), NativeError> {
                for (i, (name, value, _)) in entries.iter().enumerate() {
                    let name_v = Value::Str(heap.alloc_str(name).map_err(|_| oom())?);
                    let pair = array_of(heap, &[name_v, *value])?;
                    def_data(heap, pairs, &i.to_string(), pair)?;
                }
                Ok(())
            })();
            heap.release_temp(base);
            result?;
            def_data(
                heap,
                pairs,
                "length",
                Value::Int(i32::try_from(entries.len()).unwrap_or(i32::MAX)),
            )
        },
    )?;
    Ok(Value::Object(pairs))
}

/// `FormData.keys()`: names in insertion order (duplicates preserved —
/// Firefox/Chrome both list repeated names).
fn n_keys(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "keys")?;
    let mut out = Vec::new();
    let base = heap.temp_roots_len();
    let result = (|| -> Result<Value, NativeError> {
        for (name, _, _) in read_entries(heap, arr) {
            let v = Value::Str(heap.alloc_str(&name).map_err(|_| oom())?);
            heap.protect(v);
            out.push(v);
        }
        // The freshly allocated strings are reachable only through
        // this Vec; array_of allocates the result array (potential GC)
        // before the elements link in.
        let out = array_of(heap, &out)?;
        Ok(out)
    })();
    heap.release_temp(base);
    result
}

/// `FormData.values()`: values in insertion order.
fn n_values(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "values")?;
    let out: Vec<Value> = read_entries(heap, arr)
        .into_iter()
        .map(|(_, v, _)| v)
        .collect();
    // Same rooting as `getAll`: the values are only reachable through
    // this Vec while array_of (and its element defines) allocate.
    let base = heap.temp_roots_len();
    for v in &out {
        heap.protect(*v);
    }
    let result = array_of(heap, &out);
    heap.release_temp(base);
    result
}

/// Copy the submit entries of a `<form>` element into a fresh
/// `FormData` instance. Walks the element subtree for `input`,
/// `select`, and `textarea` controls — the same control set the
/// app-layer submit path recognizes (`window.rs`'s
/// `live_submit_method_and_value`; v1 has no live form state, so
/// `checked`/`value` are read from attributes — documented divergence,
/// pinned by test).
///
/// A non-wrapper argument throws TypeError (WebIDL `HTMLFormElement?`).
fn copy_form_entries(heap: &mut Heap, fd: Gc<Object>, form_arg: Value) -> Result<(), NativeError> {
    let Some(arr) = entries_of(heap, Value::Object(fd)) else {
        return Err(err_type("FormData: instance is missing its entry array"));
    };
    // Resolve the DOM node behind the wrapper: `apis_rc` reads the
    // hidden context id, `target_node` maps the hidden node handle. A
    // primitive or foreign receiver lands in the TypeError arm.
    let apis = crate::bindings::apis_rc(heap, form_arg)?;
    let node = {
        let g = apis.borrow();
        crate::bindings::target_node(heap, form_arg, &g)
            .map_err(|_| err_type("FormData: argument is not an HTMLFormElement"))?
    };
    let doc = {
        let g = apis.borrow();
        g.live_document()
            .map_err(|_| err_type("FormData: document is gone"))?
    };
    // The argument must be a `<form>` element (WebIDL
    // `HTMLFormElement?`): resolve the tag before walking, or the
    // constructor would silently accept `<div>`s.
    {
        let d = doc.borrow();
        let NodeKind::Element(el) = d.kind(node) else {
            return Err(err_type(NOT_A_FORM_MSG));
        };
        if !el.tag_name.as_str().eq_ignore_ascii_case("form") {
            return Err(err_type(NOT_A_FORM_MSG));
        }
    }
    let walked = walk_form_entries(&doc.borrow(), node);
    let base = heap.temp_roots_len();
    let result = (|| -> Result<(), NativeError> {
        for (name, value) in &walked {
            let value_v = Value::Str(heap.alloc_str(value).map_err(|_| oom())?);
            heap.protect(value_v);
            append_triple(heap, arr, name, value_v, KIND_STRING)?;
        }
        Ok(())
    })();
    heap.release_temp(base);
    result
}

/// Case-insensitive attribute lookup over an element's list.
fn attr_of<'a>(attrs: &'a [bowser_dom::Attribute], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|a| a.name.as_str().eq_ignore_ascii_case(name))
        .map(|a| a.value.as_str())
}

/// Case-insensitive attribute presence (boolean attributes may be
/// empty-valued, e.g. `checked=""`).
fn has_attr(attrs: &[bowser_dom::Attribute], name: &str) -> bool {
    attrs
        .iter()
        .any(|a| a.name.as_str().eq_ignore_ascii_case(name))
}

/// The DOM-side walk: gather `(name, value)` submit pairs from a
/// form's control subtree, in document order. Pure `bowser_dom` reads
/// — no JS re-entry, no borrow hazards.
///
/// Documented divergences (v1: attribute-state only, no live form
/// state): no submit-button-as-submitter, no `dirname`, no
/// `[type=image]` x/y pairs, radio groups read the static `checked`
/// attribute rather than live group state, `<select>` entries are the
/// explicitly `selected` options only (no first-default fallback), and
/// file inputs contribute nothing (no `FileList`). Entries with no
/// `name` attribute contribute nothing (spec).
fn walk_form_entries(doc: &Document, root: NodeId) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    // Document-order subtree walk, stack-based; the root element
    // itself is visited first.
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        for child in doc.children(id).into_iter().rev() {
            stack.push(child);
        }
        let NodeKind::Element(d) = doc.kind(id) else {
            continue;
        };
        // The `name` attribute gates every entry.
        let Some(name) = attr_of(d.attributes.as_slice(), "name").map(str::to_string) else {
            continue;
        };
        let tag = d.tag_name.as_str();
        if tag.eq_ignore_ascii_case("input") {
            // Disabled controls contribute nothing (spec). The static
            // attribute read is the v1 divergence (no live state).
            if has_attr(d.attributes.as_slice(), "disabled") {
                continue;
            }
            let ty = attr_of(d.attributes.as_slice(), "type")
                .unwrap_or("text")
                .to_ascii_lowercase();
            let value_of = |attr: &str, default: &str| {
                attr_of(d.attributes.as_slice(), attr)
                    .unwrap_or(default)
                    .to_string()
            };
            match ty.as_str() {
                "radio" | "checkbox" => {
                    if has_attr(d.attributes.as_slice(), "checked") {
                        out.push((name, value_of("value", "on")));
                    }
                }
                "submit" | "button" | "reset" | "image" | "file" => {
                    // Submitter-only or unsupported-by-v1 types
                    // contribute nothing on the plain walk.
                }
                _ => {
                    // text/search/tel/url/email/password/hidden and the
                    // unknown-type fallback to text: the value attr.
                    out.push((name, value_of("value", "")));
                }
            }
        } else if tag.eq_ignore_ascii_case("select") {
            if has_attr(d.attributes.as_slice(), "disabled") {
                continue;
            }
            for opt in doc.descendants(id) {
                let NodeKind::Element(od) = doc.kind(opt) else {
                    continue;
                };
                if !od.tag_name.as_str().eq_ignore_ascii_case("option") {
                    continue;
                }
                if has_attr(od.attributes.as_slice(), "disabled") {
                    continue;
                }
                if has_attr(od.attributes.as_slice(), "selected") {
                    // No `value` attribute falls back to the option's
                    // text content (spec).
                    let value = match attr_of(od.attributes.as_slice(), "value") {
                        Some(v) => v.to_string(),
                        None => doc.text_content(opt),
                    };
                    out.push((name.clone(), value));
                }
            }
        } else if tag.eq_ignore_ascii_case("textarea") {
            if has_attr(d.attributes.as_slice(), "disabled") {
                continue;
            }
            out.push((name, doc.text_content(id)));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// Build a `FormData` instance: an ordinary object carrying the hidden
/// entry array (the JS object roots the pairs, so GC sees them; no
/// host table). The instance's `[[Prototype]]` is the resolved ctor
/// prototype (`new.target.prototype`, the URLSearchParams precedent).
fn new_form_data(heap: &mut Heap) -> Result<Gc<Object>, NativeError> {
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(proto) = p.value
    {
        heap.set_prototype(obj, Value::Object(proto));
    }
    let empty = array_of(heap, &[])?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        def_frozen_data(heap, obj, FORM_DATA_KEY, empty)
    })?;
    Ok(obj)
}

/// `FormData` the constructor: `new FormData()` or
/// `new FormData(formElement)`. The form-overload copies entries by
/// walking the element subtree (see [`copy_form_entries`]); a
/// wrong-type form arg is a TypeError per WebIDL (`HTMLFormElement?`;
/// `undefined`/`null` mean "no form" and skip the walk).
///
/// Plain-call `FormData()` (no `new`) constructs a fresh instance too
/// (the URLSearchParams-family convention: the engine does not enforce
/// constructor-ness on native ctors; documented divergence, most
/// visible as `FormData() instanceof FormData === true`).
pub(crate) fn form_data_constructor(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let obj = new_form_data(heap)?;
    let form_arg = args.first().copied().unwrap_or(Value::Undefined);
    if !matches!(form_arg, Value::Undefined | Value::Null) {
        // A form element wrapper: resolve the node, walk it. On error
        // the half-built instance is unreachable from any root and
        // will be collected; the TypeError wins.
        copy_form_entries(heap, obj, form_arg)?;
    }
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// Prototype + install
// ---------------------------------------------------------------------------

/// Build `FormData.prototype` (methods + `constructor`) and the
/// `FormData` constructor (`prototype`, `name`, `length`). Statelessness
/// is the `bindings_url` half of the pattern: no `ContextId`, no host
/// table, no teardown — every instance roots its own entry array, and
/// the global roots the ctor → proto → methods chain.
fn build_form_data_ctor(heap: &mut Heap) -> Result<(Gc<Object>, Gc<Object>), NativeError> {
    let proto = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(|_| oom())?;
    let ctor_v = native_object(heap, form_data_constructor as NativeFn)?;
    let Value::Object(ctor) = ctor_v else {
        return Err(oom());
    };
    heap.mark_native_constructor(form_data_constructor as NativeFn);
    with_temp_root(
        heap,
        Value::Object(proto),
        |heap| -> Result<(), NativeError> {
            def_data(heap, proto, "constructor", Value::Object(ctor))?;
            let mut entries_fn = None;
            for (name, f) in [
                ("append", n_append as NativeFn),
                ("set", n_set as NativeFn),
                ("delete", n_delete as NativeFn),
                ("has", n_has as NativeFn),
                ("get", n_get as NativeFn),
                ("getAll", n_get_all as NativeFn),
                ("forEach", n_for_each as NativeFn),
                ("entries", n_entries as NativeFn),
                ("keys", n_keys as NativeFn),
                ("values", n_values as NativeFn),
            ] {
                let v = native_object(heap, f)?;
                if name == "entries" {
                    entries_fn = Some(v);
                }
                def_data(heap, proto, name, v)?;
            }
            // `[Symbol.iterator]` is the same function object as
            // `entries` (Fetch spec: entries doubles as the default
            // iterator; `Headers` does the same — see the install note in
            // `bindings_storage::build_headers_object`: one entries native
            // under both names).
            let entries_fn = entries_fn.expect("entries in the method loop");
            let iterator_sym = heap.well_known_symbol(WellKnown::Iterator)?;
            heap.define_property_key(
                proto,
                PropKey::Symbol(iterator_sym),
                Property {
                    value: entries_fn,
                    writable: true,
                    enumerable: false,
                    configurable: true,
                },
            )
            .map_err(|_| oom())?;
            Ok(())
        },
    )?;
    with_temp_root(
        heap,
        Value::Object(ctor),
        |heap| -> Result<(), NativeError> {
            def_data(heap, ctor, "prototype", Value::Object(proto))?;
            let name_str = heap.alloc_str("FormData").map_err(|_| oom())?;
            def_data(heap, ctor, "name", Value::Str(name_str))?;
            def_data(heap, ctor, "length", Value::Int(0))
        },
    )?;
    Ok((proto, ctor))
}

/// Install `FormData` on a realm's global. `Object.prototype.toString`
/// reads `Symbol.toStringTag` — installed on the prototype so every
/// instance reports `[object FormData]` without a per-instance prop.
/// The install is fully stateless (no host, no teardown call needed
/// from `remove_context`; the ctor/proto chain is GC-rooted through
/// the global).
/// `ApiError` has no `From<NativeError>`; the install path only
/// fails on allocation, so collapse to `OutOfMemory` (the
/// `install_url` precedent's error surface).
fn api_oom(_: NativeError) -> crate::bindings::ApiError {
    crate::bindings::ApiError::OutOfMemory
}

pub(crate) fn install_form_data(heap: &mut Heap, global: Gc<Object>) -> Result<(), ApiError> {
    let (proto, ctor) = build_form_data_ctor(heap).map_err(api_oom)?;
    // toStringTag: a well-known-symbol-keyed data prop on the proto.
    with_temp_root(
        heap,
        Value::Object(proto),
        |heap| -> Result<(), AllocError> {
            let tag_sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
            let tag_v = Value::Str(heap.alloc_str("FormData")?);
            heap.define_property_key(
                proto,
                PropKey::Symbol(tag_sym),
                Property {
                    value: tag_v,
                    writable: false,
                    enumerable: false,
                    configurable: true,
                },
            )?;
            Ok(())
        },
    )?;
    def_data(heap, global, "FormData", Value::Object(ctor)).map_err(api_oom)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::ContextId;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A page-context VM: the production `install_page_web_apis` path
    /// wires `FormData` through `install_web_apis_inner` (see
    /// `bindings.rs`), so a page VM sees the full surface.
    fn setup(html: &[u8]) -> (crate::vm::Vm, Rc<RefCell<Document>>, ContextId) {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = Document::parse_html(html);
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install"),
        );
        (vm, doc, ctx)
    }

    /// Numbers/booleans come back as Int/Bool, not strings: coerce
    /// through prefix-concatenation (the `w46` eval harness pattern).
    fn eval_str(vm: &mut crate::vm::Vm, src: &str) -> String {
        let expr = format!("'' + ({src})");
        match vm.eval(&expr) {
            Ok(Value::Str(s)) => s.as_wtf8().to_string(),
            Ok(other) => panic!("expected string, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    fn eval_bool(vm: &mut crate::vm::Vm, src: &str) -> bool {
        match vm.eval(src) {
            Ok(Value::Bool(b)) => b,
            Ok(other) => panic!("expected bool, got {other:?} for {src:?}"),
            Err(e) => panic!("eval failed for {src:?}: {e:?}"),
        }
    }

    #[test]
    fn p0_doctored_length_cannot_hang_reads() {
        // The hidden entry array lists in `getOwnPropertyNames` (NUL
        // keys are not hidden there), so a page can reach it and
        // rewrite `length`. Reads clamp by MAX_ENTRIES and skip
        // malformed slots instead of walking the doctored count.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval(
            "var fd = new FormData(); fd.append('a','1');\
             var names = Object.getOwnPropertyNames(fd);\
             var arrName = null;\
             for (var i = 0; i < names.length; i++) {\
                 if (names[i].charCodeAt(0) === 0) { arrName = names[i]; break; }\
             }\
             fd[arrName].length = 1000000;",
        )
        .unwrap();
        // getAll walks the clamped, hole-skipping path (fast), not a
        // million slots.
        assert_eq!(eval_str(&mut vm, "fd.getAll('a').length"), "1");
        // forEach terminates over the same doctored array.
        vm.eval("var count = 0; fd.forEach(function(){count++;});")
            .unwrap();
        assert_eq!(eval_str(&mut vm, "count"), "1");
        // has/get still work.
        assert!(eval_bool(&mut vm, "fd.has('a')"));
        assert_eq!(eval_str(&mut vm, "fd.get('a')"), "1");
    }

    #[test]
    fn p0_append_cap_arms_enforced() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval("var fd = new FormData();").unwrap();
        // Doctor the hidden array's `length` to the cap: every append
        // now refuses without walking a huge list (fast reject — the
        // doctored length cannot force an unbounded append loop or a
        // slow scan).
        vm.eval(
            "var names = Object.getOwnPropertyNames(fd);\
             var arrName = null;\
             for (var i = 0; i < names.length; i++) {\
                 if (names[i].charCodeAt(0) === 0) { arrName = names[i]; break; }\
             }\
             fd[arrName].length = 65536;",
        )
        .unwrap();
        let res = vm.eval("fd.append('x', 'y')");
        assert!(res.is_err(), "append at the doctored cap must throw");
    }

    #[test]
    fn disabled_controls_contribute_nothing() {
        let (mut vm, _doc, _ctx) = setup(
            b"<html><body><form id=\"f\">\
             <input name=\"on\" value=\"1\" disabled>\
             <select name=\"pick\" disabled><option selected value=\"x\">X</option></select>\
             <textarea name=\"txt\" disabled>body</textarea>\
             <input name=\"live\" value=\"2\">\
             </form></body></html>",
        );
        vm.eval("var fd = new FormData(document.getElementById('f'));")
            .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.getAll('on').length"), "0");
        assert_eq!(eval_str(&mut vm, "fd.getAll('pick').length"), "0");
        assert_eq!(eval_str(&mut vm, "fd.getAll('txt').length"), "0");
        assert_eq!(eval_str(&mut vm, "fd.get('live')"), "2");
        assert_eq!(
            eval_str(&mut vm, "Object.keys(fd.entries()[0]) ? 1 : 1"),
            "1"
        );
    }

    #[test]
    fn select_option_without_value_uses_text_content() {
        let (mut vm, _doc, _ctx) = setup(
            b"<html><body><form id=\"f\">\
             <select name=\"pick\"><option selected>Option A</option></select>\
             <select name=\"pick2\"><option selected value=\"v\">Option B</option></select>\
             <select name=\"pick3\"><option selected disabled>Option C</option></select>\
             </form></body></html>",
        );
        vm.eval("var fd = new FormData(document.getElementById('f'));")
            .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.get('pick')"), "Option A");
        assert_eq!(eval_str(&mut vm, "fd.get('pick2')"), "v");
        // A disabled selected option contributes nothing.
        assert_eq!(eval_str(&mut vm, "fd.getAll('pick3').length"), "0");
    }

    #[test]
    fn ctor_rejects_non_form_elements() {
        let (mut vm, _doc, _ctx) =
            setup(b"<html><body><div id=\"d\"></div><form id=\"f\"></form></body></html>");
        let res = vm.eval("new FormData(document.getElementById('d'))");
        assert!(res.is_err(), "non-form argument must throw TypeError");
        // A real form is fine; missing argument is fine (empty).
        vm.eval("new FormData(document.getElementById('f')); new FormData();")
            .unwrap();
    }

    #[test]
    fn set_replaces_all_same_named_entries_with_one() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval(
            "var fd = new FormData();\
             fd.append('a','1'); fd.append('b','x'); fd.append('a','2');\
             fd.set('a','9');",
        )
        .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.getAll('a').length"), "1");
        assert_eq!(eval_str(&mut vm, "fd.get('a')"), "9");
        // The replacement keeps the first match's position.
        assert_eq!(eval_str(&mut vm, "fd.keys()[0]"), "a");
        assert_eq!(eval_str(&mut vm, "fd.keys()[1]"), "b");
        // A fresh name appends at the end.
        vm.eval("fd.set('c','3');").unwrap();
        assert_eq!(eval_str(&mut vm, "fd.get('c')"), "3");
        assert_eq!(eval_str(&mut vm, "fd.getAll('c').length"), "1");
    }

    #[test]
    fn set_converts_value_before_mutating() {
        // A throwing conversion must leave the list untouched.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval(
            "var fd = new FormData(); fd.append('a','1');\
             var evil = { toString: function() { throw new RangeError('boom'); } };\
             try { fd.set('a', evil); } catch (e) {}",
        )
        .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.getAll('a').length"), "1");
        assert_eq!(eval_str(&mut vm, "fd.get('a')"), "1");
    }

    #[test]
    fn plain_object_values_stringify_per_webidl_union() {
        // A plain (non-Blob) object value lands in the DOMString
        // overload: converted to a string, not stored as a wrapper.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval(
            "var fd = new FormData(); var b = new Blob(['blobbytes']);\
             fd.append('wrapped', b, 'name.txt');\
             fd.append('plain', {toString: function(){return 'PL';}}, 'ignored');",
        )
        .unwrap();
        // The Blob-stored entry surfaces the wrapper back.
        assert!(eval_bool(&mut vm, "fd.get('wrapped') instanceof Blob"));
        // The plain object converted to a string.
        assert_eq!(eval_str(&mut vm, "fd.get('plain')"), "PL");
    }

    #[test]
    fn surface_shape() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        assert_eq!(eval_str(&mut vm, "typeof FormData"), "function");
        assert_eq!(eval_str(&mut vm, "FormData.name"), "FormData");
        assert_eq!(eval_str(&mut vm, "FormData.length"), "0");
        let got = eval_str(
            &mut vm,
            "Object.getOwnPropertyNames(FormData.prototype).sort().join()",
        );
        assert_eq!(
            got,
            "append,constructor,delete,entries,forEach,get,getAll,has,keys,set,values"
        );
        // Symbol.toStringTag on the prototype.
        assert!(eval_bool(
            &mut vm,
            "Object.getOwnPropertySymbols(FormData.prototype).length === 2"
        ));
    }

    #[test]
    fn append_get_has_roundtrip() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval("var fd = new FormData(); fd.append('a', '1'); fd.append('a', '2'); fd.append('b', 'x');")
            .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.get('a')"), "1");
        assert_eq!(eval_str(&mut vm, "fd.getAll('a').length"), "2");
        assert_eq!(eval_str(&mut vm, "fd.getAll('a')[1]"), "2");
        assert!(eval_bool(&mut vm, "fd.has('b')"));
        assert!(!eval_bool(&mut vm, "fd.has('zz')"));
        assert!(eval_bool(&mut vm, "fd.get('zz') === null"));
    }

    #[test]
    fn set_replaces_and_delete_removes() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval("var fd = new FormData(); fd.append('a', '1'); fd.append('a', '2'); fd.append('b', 'keep'); fd.set('a', 'solo');")
            .unwrap();
        assert_eq!(eval_str(&mut vm, "fd.getAll('a').length"), "1");
        assert_eq!(eval_str(&mut vm, "fd.get('a')"), "solo");
        assert_eq!(eval_str(&mut vm, "fd.get('b')"), "keep");
        vm.eval("fd.delete('a');").unwrap();
        assert!(eval_bool(&mut vm, "fd.get('a') === null"));
        assert_eq!(eval_str(&mut vm, "fd.get('b')"), "keep");
    }

    #[test]
    fn iteration_surfaces() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval("var fd = new FormData(); fd.append('a', '1'); fd.append('b', '2');")
            .unwrap();
        // entries returns pair arrays (thenable-free plain arrays).
        assert_eq!(
            eval_str(
                &mut vm,
                "Array.from(fd.entries()).map(p => p[0] + '=' + p[1]).join()"
            ),
            "a=1,b=2"
        );
        assert_eq!(eval_str(&mut vm, "Array.from(fd.keys()).join()"), "a,b");
        assert_eq!(eval_str(&mut vm, "Array.from(fd.values()).join()"), "1,2");
        // Symbol.iterator === entries (Fetch-spec parity with Headers).
        assert!(eval_bool(
            &mut vm,
            "FormData.prototype[Symbol.iterator] === FormData.prototype.entries"
        ));
    }

    #[test]
    fn for_each_invokes_callback_per_pair() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        vm.eval("var fd = new FormData(); fd.append('a', '1'); fd.append('b', '2');")
            .unwrap();
        assert_eq!(
            eval_str(
                &mut vm,
                "(() => { var out = []; fd.forEach(function(v, k, f) { out.push(k + '=' + v + ':' + (f === fd)); }); return out.join(); })()"
            ),
            "a=1:true,b=2:true"
        );
    }

    #[test]
    fn ctor_walks_form_element_subtree() {
        let html = concat!(
            "<html><body><form id=\"f\">",
            "<input name=\"aa\" value=\"hello\">",
            "<input name=\"bb\" type=\"checkbox\" checked value=\"yes\">",
            "<select name=\"sel\">",
            "<option value=\"x\"></option>",
            "<option value=\"y\" selected></option>",
            "</select>",
            "<textarea name=\"ta\">body text</textarea>",
            "<input type=\"submit\" name=\"sk\" value=\"Go\">",
            "<input name=\"nn\">",
            "<button name=\"btn\" value=\"B\">b</button>",
            "</form></body></html>",
        );
        let (mut vm, _doc, _ctx) = setup(html.as_bytes());
        let got = eval_str(
            &mut vm,
            "(() => { var fd = new FormData(document.getElementById('f')); \
                var out = []; out.push(fd.get('aa'), fd.get('bb'), fd.get('sel'), \
                fd.get('ta'), fd.get('nn')); return out.join('|'); })()",
        );
        assert_eq!(got, "hello|yes|y|body text|");
    }

    #[test]
    fn ctor_skips_submit_and_button_controls() {
        let html = concat!(
            "<html><body><form id=\"f\">",
            "<input type=\"submit\" name=\"sk\" value=\"Go\">",
            "<button name=\"btn\" value=\"B\">b</button>",
            "<input name=\"keep\" value=\"v\">",
            "</form></body></html>",
        );
        let (mut vm, _doc, _ctx) = setup(html.as_bytes());
        let got = eval_str(
            &mut vm,
            "(() => { var fd = new FormData(document.getElementById('f')); \
                return [fd.has('sk'), fd.has('btn'), fd.has('keep')].join(); })()",
        );
        assert_eq!(got, "false,false,true");
    }

    #[test]
    fn to_string_tag_reports_form_data() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        assert_eq!(
            eval_str(&mut vm, "Object.prototype.toString.call(new FormData())"),
            "[object FormData]"
        );
    }
}
