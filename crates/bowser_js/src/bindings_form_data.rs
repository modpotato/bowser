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
//! * The (name, blob, filename) append/set arm dispatches on the Blob
//!   island's brand — any other object value is *not* a Blob and
//!   converts to a string (WebIDL union order), documented below; the
//!   entry stores the given `Blob`/`File` wrapper value itself under
//!   `kind=file` (`getAll`/`entries` surface the same wrapper back, so
//!   `fd.get(n) instanceof Blob` holds), and a form `FormData(form)`
//!   walk skips file submissions.
//! * **Multipart.** [`multipart_body_of`] is the `fetch`/`XHR` seam: it
//!   serializes the entries as `multipart/form-data` with a fresh random
//!   boundary, text entries as text parts and file entries as file parts
//!   carrying a `filename` and `Content-Type`. The filename comes from the
//!   `append`/`set` argument, else a `File`'s own name, else `"blob"`; see
//!   the "multipart/form-data serialization" section for the framing,
//!   escaping, path-strip and boundary rules, and the WIRING block at the
//!   end of these docs for the two call sites.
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

// WIRING (by the orchestrator):
//   lib.rs: `mod bindings_form_data;`                          [DONE]
//   bindings.rs install_web_apis_inner:
//     crate::bindings_form_data::install_form_data(heap, global)?;   [DONE]
//   bindings.rs remove_context: nothing (stateless; no host, no holder,
//   no timers — the module drops with the heap).
//
// REMAINING: two call sites for the multipart seam, `multipart_body_of`
// (this module) — both replace an existing "FormData is not supported"
// rejection, so neither needs new plumbing, only a new arm:
//
//  1. `bindings.rs`, `parse_init_body` (the `fetch(input, init)` body
//     reader) — currently the `_ =>` arm after the Blob branch rejects a
//     FormData with
//       "fetch: FormData body is not supported (use a string, ...)"
//     Replace that rejection with:
//       if let Some(r) = crate::bindings_form_data::multipart_body_of(heap, body_arg) {
//           let body = r?;                       // NativeError propagates
//           return Ok(Some((body.bytes, Some(body.content_type()))));
//       }
//     The `Some(content_type())` leg is exactly what the existing
//     "default Content-Type when the init sets none" code already consumes
//     for a Blob body, so `multipart/form-data; boundary=...` lands with no
//     further change. Order matters only in that the blob brand check must
//     stay first (a FormData is not a Blob, so the order is not load-bearing
//     here — both are distinguishable).
//
//  2. `bindings_xhr.rs`, `body_bytes` (the `send(body)` reader) — replace
//     the `_ =>` "not of type (ArrayBufferView or ArrayBuffer or string)"
//     rejection with the same `multipart_body_of` call. XHR's
//     `Content-Type` defaulting is separate (`n_send` pushes
//     `text/plain;charset=UTF-8` when it sees a body and no header), so
//     beyond returning the bytes that path needs to know the boundary:
//     the cleanest wiring is to have `body_bytes` return
//     `Option<(Vec<u8>, Option<String>)>` (bytes + content-type default) and
//     have `n_send` prefer that type over the text/plain default. If the
//     orchestrator wants the smaller diff instead, `n_send` can call
//     `multipart_body_of` itself before falling back to `body_bytes` —
//     either way the `Content-Type` line must be `body.content_type()`, or
//     the server cannot parse the body.
//
// Both call sites pass a `&Heap`; `multipart_body_of` takes `&Heap` (it
// clones blob bytes out of the blob host table and allocates nothing), so
// a `&mut Heap` at the call site coerces without a reborrow dance.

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

/// One stored entry: its name, its value (an interned string or a
/// `Blob`/`File` wrapper), and — for file entries — the explicit
/// `filename` argument the `append`/`set` call supplied, if any.
///
/// The filename is deliberately *not* part of the JS-visible pair model:
/// spec `append(name, blob, filename)` would reify a fresh `File`, which
/// would make `fd.get(n)` return a different object than the page
/// passed in. Keeping it beside the value instead means `getAll`/
/// `entries` keep surfacing the original wrapper (pinned by the
/// `plain_object_values_stringify_per_webidl_union` test), while the
/// serializer can still name the part after the argument. The same
/// slot also carries a `File`'s own name when the argument is absent —
/// resolved at *serialization* time, so a wrapper whose host record was
/// torn down degrades instead of storing a stale copy.
#[derive(Debug, Clone)]
struct Entry {
    name: String,
    value: Value,
    /// Third-slot marker: `true` for the `(name, blob[, filename])` path.
    is_file: bool,
    /// The explicit `filename` argument, when one was given.
    filename: Option<String>,
}

/// Read all entries out of the hidden array as [`Entry`] values,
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
fn read_entries(heap: &Heap, arr: Gc<Object>) -> Vec<Entry> {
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
        let value = slot("1");
        let is_file = matches!(slot("2"), Value::Str(ref s)
            if s.as_wtf8().as_bytes() == KIND_FILE.as_bytes());
        // Slot 3 (the explicit filename) is absent on triples written
        // before this slot existed and on page-forged ones; a
        // non-string slot is treated the same way.
        let filename = match slot("3") {
            Value::Str(s) => Some(s.as_wtf8().to_string()),
            _ => None,
        };
        out.push(Entry {
            name,
            value,
            is_file,
            filename,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Writing entries
// ---------------------------------------------------------------------------

/// Push one `[name, value, kind, filename]` slot onto the hidden entry array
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
    filename: Option<&str>,
) -> Result<(), NativeError> {
    if entry_count(heap, arr) >= MAX_ENTRIES {
        return Err(err_type(format!(
            "FormData: entry limit of {MAX_ENTRIES} reached"
        )));
    }
    let triple = entry_slots(heap, name, value, kind, filename)?;
    // `value` is rooted through the caller's `this`/args only, but the
    // triple must survive the `def_data` below — its key interning
    // allocates.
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
}

/// Build one `[name, value, kind, filename]` array: the stored shape
/// [`read_entries`] decodes. Slot 3 is `null` for text entries and for
/// file entries with no explicit filename. The value is rooted by the
/// caller across this call (it is about to live only in the new array).
fn entry_slots(
    heap: &mut Heap,
    name: &str,
    value: Value,
    kind: &str,
    filename: Option<&str>,
) -> Result<Value, NativeError> {
    let name_v = Value::Str(heap.alloc_str(name).map_err(|_| oom())?);
    let kind_v = Value::Str(heap.alloc_str(kind).map_err(|_| oom())?);
    let filename_v = match filename {
        Some(f) => Value::Str(heap.alloc_str(f).map_err(|_| oom())?),
        None => Value::Null,
    };
    with_temp_root(heap, value, |heap| {
        with_temp_root(heap, name_v, |heap| {
            with_temp_root(heap, kind_v, |heap| {
                with_temp_root(heap, filename_v, |heap| {
                    array_of(heap, &[name_v, value, kind_v, filename_v])
                })
            })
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
    let filtered: Vec<Entry> = if keep_first {
        let mut seen = false;
        entries
            .into_iter()
            .filter(|e| {
                if e.name == name && !seen {
                    seen = true;
                    true
                } else {
                    e.name != name
                }
            })
            .collect()
    } else {
        entries.into_iter().filter(|e| e.name != name).collect()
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
/// append). `stored` is moved into the new slot, so it is rooted across
/// the rebuild.
///
/// Note the append arm's kind: it was hard-coded to [`KIND_STRING`] before
/// the multipart work (a latent bug — `set('n', blob)` on a *new* name
/// stored a Blob wrapper under the string marker, so the serializer would
/// have sent its bytesless `ToString` form instead of the file). The kind
/// now follows the value, the same way the insert arm of the replacement
/// path always did.
fn set_entry(
    heap: &mut Heap,
    arr: Gc<Object>,
    name: &str,
    stored: Value,
    filename: Option<&str>,
) -> Result<(), NativeError> {
    let entries = read_entries(heap, arr);
    let mut replaced = false;
    let file_kind = matches!(stored, Value::Object(_));
    // The replacement takes the first match's position; every later
    // entry with the same name is dropped (spec `set`: one entry per
    // name afterwards). `stored` moves into the first surviving
    // slot; `rewrite_entries` roots the values across the rebuild.
    let mut kept: Vec<Entry> = Vec::with_capacity(entries.len());
    for e in entries {
        if e.name == name {
            if replaced {
                continue;
            }
            replaced = true;
            kept.push(Entry {
                name: name.to_string(),
                value: stored,
                is_file: file_kind,
                filename: filename.map(str::to_string),
            });
        } else {
            kept.push(e);
        }
    }
    if replaced {
        rewrite_entries(heap, arr, &kept)?;
    } else {
        with_temp_root(heap, stored, |heap| {
            append_triple(
                heap,
                arr,
                name,
                stored,
                if file_kind { KIND_FILE } else { KIND_STRING },
                filename,
            )
        })?;
    }
    Ok(())
}

/// Rewrite the hidden array in place from `entries` (fresh triples,
/// fresh `length`): the delete/set paths rebuild the list so the values
/// keep their GC reachability through the new triples.
fn rewrite_entries(heap: &mut Heap, arr: Gc<Object>, entries: &[Entry]) -> Result<(), NativeError> {
    with_temp_root(heap, Value::Object(arr), |heap| {
        let len = entry_count(heap, arr);
        // Root the incoming values while the rebuild allocates: every
        // triple minted here keeps its value reachable only through the
        // array slot, and the loop below allocates (key interning can
        // trigger GC) before the slot exists.
        let entries_base = heap.temp_roots_len();
        for e in entries {
            heap.protect(e.value);
        }
        let result = (|| {
            for (i, e) in entries.iter().enumerate() {
                let kind_str = if e.is_file { KIND_FILE } else { KIND_STRING };
                let triple = entry_slots(heap, &e.name, e.value, kind_str, e.filename.as_deref())?;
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
// multipart/form-data serialization (the fetch/XHR body seam)
// ---------------------------------------------------------------------------
//
// WIRING: `multipart_body_of` is this module's cross-module surface; it
// is called by `fetch` (`bindings.rs::parse_init_body`) and by XHR
// (`bindings_xhr.rs::body_bytes`). Both call sites are live.
//
// WHATWG HTML "multipart/form-data encoding algorithm": every entry becomes
// one part, text entries as a plain part and file entries as a part with a
// `filename` parameter and a `Content-Type` header naming the blob's type.
// The rules below are the spec's, with the divergences called out where
// they apply.
//
// Boundary (spec: "multipart/form-data boundary string"): a hyphen-prefixed
// random string that does not occur in any part's serialized bytes. The
// spec's algorithm draws `[0-9a-zA-Z]` characters at random and retries
// until the result is entropy-unique *and* absent from the payload; that
// second test is what makes a hostile form value unable to terminate a
// part early. This implementation does the same: 24 random characters gives
// ~143 bits, and a collision with page-supplied bytes has to be found by
// the scan that follows (see `boundary_occurs`).
//
// Escaping (spec: "escape a string for multipart/form-data"): in a part's
// `name` parameter `"`, CR and LF become `%22`, `%0D`, `%0A`; in a
// `filename` parameter `"`, CR and LF gain `%0D`/`%0A` and the path
// separators are stripped first (see `filename_for_part`). No other byte
// is touched, so UTF-8 names pass through intact.
//
// Framing: every part is
//
//     --BOUNDARY CRLF
//     Content-Disposition: form-data; name="NAME"[; filename="FILE"] CRLF
//     [Content-Type: TYPE CRLF]
//     CRLF
//     BODY
//     CRLF
//
// followed once, after the last part, by the close delimiter
// `--BOUNDARY--`. The CRLF before the close delimiter belongs to the last
// part's body terminator, not to the delimiter, which is why an empty
// FormData serializes to just `--BOUNDARY--` with no leading CRLF.

/// Number of random boundary characters. 24 characters of `[0-9a-zA-Z]`
/// is ~143 bits of entropy, well past the spec's requirement that the
/// delimiter be "unlikely to occur in the serialized data".
const BOUNDARY_LEN: usize = 24;

/// Cap on the serialized body. `fetch`'s `RequestInit.body` is unbounded
/// in the spec, but this engine hands the bytes to a worker thread and a
/// page-supplied FormData is fully attacker-controlled (its parts are
/// strings and blobs the page itself sized). `MAX_BODY_BYTES` in the net
/// layer is 32 MiB; refuse earlier and with a clearer message rather than
/// letting the serializer build an arbitrarily large `Vec` first.
const MAX_MULTIPART_BYTES: usize = 32 * 1024 * 1024;

/// The `[0-9a-zA-Z]` alphabet the spec's boundary algorithm draws from.
const BOUNDARY_ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// A serialized `multipart/form-data` body and the boundary its framing
/// used, for the caller's `Content-Type` header.
// The fields are read by the live fetch/XHR call sites (bytes for the
// request body, boundary for the `Content-Type`).
#[derive(Debug, Clone)]
pub(crate) struct MultipartBody {
    /// The complete request body, framing included.
    pub bytes: Vec<u8>,
    /// The boundary token, for `multipart/form-data; boundary=...`.
    pub boundary: String,
}

impl MultipartBody {
    /// The `Content-Type` value to send with these bytes.
    pub fn content_type(&self) -> String {
        format!("multipart/form-data; boundary={}", self.boundary)
    }
}

/// Draw `n` boundary characters from OS entropy, falling back to a
/// deterministic-but-unpredictable-enough source if the platform has no
/// entropy source. The fallback exists so a `FormData` body never fails
/// outright on a platform without `/dev/urandom`: the boundary only has to
/// be collision-free against the payload, and the caller still checks that
/// (`boundary_occurs`). Returning `Err` here would fail a request that has
/// nothing to do with crypto.
fn random_boundary_chars(n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    let filled = bowser_net::crypto::fill_random(&mut out).is_ok();
    if !filled {
        // Weak fallback: a stack address, the clock, and a counter through
        // a splitmix-style mix. Never used when `/dev/urandom` works, and
        // the result is still scanned against the payload before use.
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let probe = 0u8;
        let mut state = clock ^ (std::ptr::from_ref(&probe) as usize as u64);
        for slot in &mut out {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            *slot = z as u8;
        }
    }
    // Map every byte into the alphabet. Reducing modulo 62 is slightly
    // biased for byte values, which is irrelevant here: the boundary needs
    // to be unpredictable and unlikely to collide, not a uniform draw.
    for slot in &mut out {
        *slot = BOUNDARY_ALPHABET[*slot as usize % BOUNDARY_ALPHABET.len()];
    }
    out
}

/// Generate a boundary token: exactly `BOUNDARY_LEN` characters from the
/// spec's alphabet, with no `--` prefix. The token is what the
/// `Content-Type` parameter names; RFC 2046's delimiters are that token
/// with `--` in front, which the framing adds. The caller guarantees (via
/// [`boundary_occurs`]) that the token does not appear in the payload,
/// retrying until it does not.
fn generate_boundary_with(mut draw: impl FnMut(usize) -> Vec<u8>) -> String {
    let mut s = String::with_capacity(BOUNDARY_LEN);
    for b in draw(BOUNDARY_LEN) {
        s.push(b as char);
    }
    s
}

/// Does `haystack` contain `needle` as a byte substring?
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// True when `boundary` already appears anywhere in `payload` — the part
/// content, never the framed body (which contains the delimiter by
/// construction).
///
/// Checked without the `--` delimiter prefix as well as with it: a part
/// body containing the bare token cannot be confused with a delimiter on
/// its own (a delimiter line starts with `--`), but scanning both costs one
/// pass and keeps the "absent from the payload" property the spec states
/// literally.
fn boundary_occurs(boundary: &str, payload: &[u8]) -> bool {
    let token = boundary.as_bytes();
    if contains_bytes(payload, token) {
        return true;
    }
    // The delimiter form (RFC 2046 adds `--`): a payload containing
    // `--token` would be parsed as a delimiter line.
    let mut dashed = Vec::with_capacity(token.len() + 2);
    dashed.extend_from_slice(b"--");
    dashed.extend_from_slice(token);
    contains_bytes(payload, &dashed)
}
/// Escape a string for use inside a `Content-Disposition` quoted
/// parameter (HTML "escape a string for multipart/form-data").
///
/// `name` and `filename` parameters escape `"`, CR and LF to `%22`, `%0D`,
/// `%0A`. Everything else — including non-ASCII UTF-8 — passes through
/// byte-for-byte, which is what makes a form with `name="café"`
/// round-trip.
fn escape_for_multipart(s: &str, out: &mut Vec<u8>) {
    for b in s.as_bytes() {
        match b {
            b'"' => out.extend_from_slice(b"%22"),
            b'\r' => out.extend_from_slice(b"%0D"),
            b'\n' => out.extend_from_slice(b"%0A"),
            _ => out.push(*b),
        }
    }
}

/// The filename's last path segment: everything after the final `/` or `\`.
///
/// This is the "file name's path" strip the multipart algorithm requires
/// before a filename reaches the wire. A form value is page-controlled, and
/// without it a server would receive a name shaped like a directory
/// traversal — `append('f', blob, '../etc/passwd')` sends `passwd`.
///
/// Trailing separators are not a segment of their own (`"dir/"` → `"dir"`,
/// `"/"` → `""`), which is Chromium's `BaseName` behaviour and what a page
/// passing a directory-ish name expects. An empty name stays empty rather
/// than becoming the `"blob"` default: that default is applied by
/// [`filename_for_part`] only when there is no filename *source* at all,
/// which is a different question from "the source was empty".
fn strip_filename_path(name: &str) -> String {
    let trimmed = name.trim_end_matches(['/', '\\']);
    match trimmed.rfind(['/', '\\']) {
        Some(idx) => trimmed[idx + 1..].to_string(),
        None => trimmed.to_string(),
    }
}

/// The filename a file entry's part carries, before escaping: the explicit
/// `filename` argument when the page supplied one, else the `File`'s own
/// name, else `"blob"` for a bare `Blob` (the spec's default, which Chrome
/// mirrors — a part built from `new Blob([])` is named `blob`).
///
/// The `File` name is read from the file island's host table, never off the
/// instance: `File.prototype.name` is an inherited getter, so a page can
/// shadow it and the wire would carry the lie.
fn filename_for_part(entry: &Entry, heap: &Heap) -> String {
    let raw = match &entry.filename {
        Some(f) => Some(f.clone()),
        None => crate::bindings_file::file_name_of(heap, entry.value),
    };
    match raw {
        Some(name) => strip_filename_path(&name),
        None => "blob".to_string(),
    }
}

/// One part's resolved payload: what [`write_part`] frames.
struct Part {
    /// The part's body bytes.
    payload: Vec<u8>,
    /// A file part's `Content-Type` value; `None` for text parts and for
    /// blobs whose type is empty (the spec omits the header entirely then
    /// rather than sending an empty one).
    ty: Option<String>,
}

/// Append one part to `body`.
///
/// Framing per RFC 7578: an opening delimiter line, the
/// `Content-Disposition` header, a `Content-Type` header for file parts
/// whose blob has a non-empty type, a blank line, the body, then a CRLF
/// that terminates the body (the spec appends a CRLF after each part).
///
/// A text entry's body is its stored string's bytes, unescaped: the *name*
/// is escaped, the value is raw, which is why a value containing `"` or a
/// CRLF is legal and travels verbatim.
///
/// `content` receives every byte of the part that is *not* framing (the
/// escaped name, the escaped filename, the type, the payload). The boundary
/// must not occur in any of it, and checking this compact buffer is what
/// keeps that test honest: the framed body contains the delimiter by
/// construction, so testing the body would reject every draw.
fn write_part(
    boundary: &str,
    entry: &Entry,
    filename: Option<&str>,
    part: &Part,
    body: &mut Vec<u8>,
    content: &mut Vec<u8>,
) {
    // The part's own bytes first, then the framing around them: `content`
    // collects the middle, `body` the whole.
    let mut middle: Vec<u8> = Vec::new();
    middle.extend_from_slice(b"Content-Disposition: form-data; name=\"");
    escape_for_multipart(&entry.name, &mut middle);
    middle.push(b'"');
    if let Some(filename) = filename {
        // File parts carry a filename parameter; text parts never do.
        middle.extend_from_slice(b"; filename=\"");
        escape_for_multipart(filename, &mut middle);
        middle.push(b'"');
    }
    middle.extend_from_slice(b"\r\n");
    if let Some(ty) = part.ty.as_deref().filter(|t| !t.is_empty()) {
        middle.extend_from_slice(b"Content-Type: ");
        middle.extend_from_slice(ty.as_bytes());
        middle.extend_from_slice(b"\r\n");
    }
    middle.extend_from_slice(b"\r\n");

    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(&middle);
    content.extend_from_slice(&middle);
    body.extend_from_slice(&part.payload);
    content.extend_from_slice(&part.payload);
    body.extend_from_slice(b"\r\n");
}

/// Attempts at drawing a boundary absent from the payload before giving up.
const BOUNDARY_ATTEMPTS: usize = 8;

/// Serialize entries as `multipart/form-data` — the pure half of the seam,
/// split out so the framing, escaping and boundary rules are testable
/// without a heap.
///
/// `file_bytes` resolves a file entry's value to `(bytes, type)` and
/// `file_name` to the filename its part should carry; the heap entry point
/// passes the blob and file islands' readers, the tests pass fixtures.
///
/// The boundary is drawn and then *checked against the finished body*,
/// retrying if it occurs there: the payload is page-controlled, so a form
/// value can legitimately contain any string, including one that looks like
/// a delimiter. Retries are bounded at [`BOUNDARY_ATTEMPTS`] — a fresh draw
/// is ~143 bits, so one collision is already vanishingly unlikely, and
/// looping without a bound on an adversarial payload would be a hang.
fn serialize_multipart(
    entries: &[Entry],
    mut file_bytes: impl FnMut(&Entry) -> Option<Result<(Vec<u8>, Option<String>), NativeError>>,
    mut file_name: impl FnMut(&Entry) -> String,
    mut draw: impl FnMut(usize) -> Vec<u8>,
) -> Result<MultipartBody, NativeError> {
    for _ in 0..BOUNDARY_ATTEMPTS {
        let boundary = generate_boundary_with(&mut draw);
        let mut body: Vec<u8> = Vec::new();
        // Everything but the framing: the bytes the boundary must avoid.
        let mut content: Vec<u8> = Vec::new();
        for entry in entries {
            // Resolve the part first: for a text entry the payload is the
            // stored string, for a file entry the caller's reader.
            let part = if entry.is_file {
                match file_bytes(entry) {
                    Some(Ok((payload, ty))) => Part { payload, ty },
                    Some(Err(_)) | None => Part {
                        payload: Vec::new(),
                        ty: None,
                    },
                }
            } else {
                match entry.value {
                    Value::Str(s) => Part {
                        payload: s.as_wtf8().to_utf8_lossy().into_owned().into_bytes(),
                        ty: None,
                    },
                    // A forged entry whose string slot holds something
                    // else: `read_entries` already skipped what it could
                    // not convert, so this only happens if a page rewrote
                    // the slot afterwards. An empty body beats a coercion.
                    _ => Part {
                        payload: Vec::new(),
                        ty: None,
                    },
                }
            };
            let filename = entry.is_file.then(|| file_name(entry));
            write_part(
                &boundary,
                entry,
                filename.as_deref(),
                &part,
                &mut body,
                &mut content,
            );
            if body.len() > MAX_MULTIPART_BYTES {
                return Err(err_type(format!(
                    "FormData: multipart body exceeds the {MAX_MULTIPART_BYTES}-byte limit"
                )));
            }
        }
        // Close delimiter. The CRLF that precedes it is the last part's
        // body terminator, so it is already in `body`; the delimiter itself
        // is `--BOUNDARY--` with nothing after it, which is why an empty
        // FormData serializes to exactly `--BOUNDARY--`.
        body.extend_from_slice(b"--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(b"--");
        if !boundary_occurs(&boundary, &content) {
            return Ok(MultipartBody {
                bytes: body,
                boundary,
            });
        }
    }
    // Every attempt collided. Refusing is the only safe answer: a body
    // whose delimiter appears inside its own content would be parsed by the
    // server as extra parts, so there is no correct thing to send.
    Err(err_type(
        "FormData: could not generate a boundary absent from the payload",
    ))
}

/// The heap-facing seam: serialize this `FormData`'s entries as
/// `multipart/form-data`.
///
/// `None` when `value` is not a `FormData` (no hidden entry slot) — the
/// caller decides how to report that, matching
/// [`crate::bindings_blob::fetch_body_bytes_of`]'s contract, so one `match`
/// in `fetch` can dispatch across body shapes. `Some(Err(..))` when the
/// object *is* a `FormData` but serialization failed (over the size cap, or
/// no usable boundary).
///
/// This is the only entry point `fetch`'s `RequestInit.body` and `XHR`'s
/// `send()` need: both already branch on the body's value shape, and both
/// want the boundary alongside the bytes for the `Content-Type` default.
pub(crate) fn multipart_body_of(
    heap: &Heap,
    v: Value,
) -> Option<Result<MultipartBody, NativeError>> {
    let arr = entries_of(heap, v)?;
    let entries = read_entries(heap, arr);
    Some(serialize_multipart(
        &entries,
        |entry| crate::bindings_blob::fetch_body_bytes_of(heap, entry.value),
        |entry| filename_for_part(entry, heap),
        random_boundary_chars,
    ))
}

/// Is `v` a `FormData` instance? A brand check for callers that want to
/// dispatch on the type without serializing it first. Kept as a deliberate
/// seam for future callers (fetch/XHR dispatch on `FormData` today via the
/// serialization seams instead); the unit tests pin the brand check.
#[allow(dead_code)]
pub(crate) fn is_form_data_value(heap: &Heap, v: Value) -> bool {
    entries_of(heap, v).is_some()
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

/// `FormData.prototype.append(name, value[, filename])`.
///
/// The Blob overload is dispatched on the second argument's Blob brand.
/// Per spec a Blob value produces a *File*, i.e. `fd.get(n)` would
/// surface a fresh object wrapping the same bytes; v1 stores the
/// wrapper the page passed (so identity survives `get`/`getAll`/`entries`
/// — the `Headers`-precedent divergence recorded in the module docs) and
/// keeps the `filename` argument beside it for the multipart serializer,
/// which is where the name is actually observable on the wire.
///
/// The filename argument is *only* read for a Blob value: per WebIDL
/// `append(name, value, filename)` the third parameter belongs to the
/// Blob overload, so `fd.append('a', 'text', 'ignored')` converts
/// nothing and drops it — matching Chrome, where the extra argument is
/// not even read.
fn n_append(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "append")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    let value_arg = args.get(1).copied().unwrap_or(Value::Undefined);
    // Plain objects are NOT Blobs here: per spec they land in the
    // DOMString overload (convert to string), which is what
    // `{} , filename` does in browsers.
    if crate::bindings_blob::is_blob_value(heap, value_arg) {
        let filename = match args.get(2) {
            Some(v) => Some(arg_to_string(heap, *v)?),
            None => None,
        };
        with_temp_root(heap, value_arg, |heap| {
            append_triple(heap, arr, &name, value_arg, KIND_FILE, filename.as_deref())
        })?;
        return Ok(Value::Undefined);
    }
    let value = arg_to_string(heap, value_arg)?;
    let value_v = Value::Str(heap.alloc_str(&value).map_err(|_| oom())?);
    with_temp_root(heap, value_v, |heap| {
        append_triple(heap, arr, &name, value_v, KIND_STRING, None)
    })?;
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
    // Both conversions happen up front (they may re-enter JS via
    // toString); only after they succeed do we touch the entry list, so
    // a throwing conversion leaves the FormData untouched (spec: `set`
    // runs its conversion steps first).
    let (stored, filename): (Value, Option<String>) =
        if crate::bindings_blob::is_blob_value(heap, value_arg) {
            let filename = match args.get(2) {
                Some(v) => Some(arg_to_string(heap, *v)?),
                None => None,
            };
            (value_arg, filename)
        } else {
            let value = arg_to_string(heap, value_arg)?;
            (Value::Str(heap.alloc_str(&value).map_err(|_| oom())?), None)
        };
    with_temp_root(heap, stored, |heap| {
        set_entry(heap, arr, &name, stored, filename.as_deref())
    })?;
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
    for e in read_entries(heap, arr) {
        if e.name == name {
            return Ok(Value::Bool(true));
        }
    }
    Ok(Value::Bool(false))
}

/// `FormData.prototype.get(name)`: first match, or `null`.
fn n_get(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let (_, arr) = form_data_target(heap, this, "get")?;
    let name = arg_to_string(heap, args.first().copied().unwrap_or(Value::Undefined))?;
    for e in read_entries(heap, arr) {
        if e.name == name {
            return Ok(e.value);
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
        .filter(|e| e.name == name)
        .map(|e| e.value)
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
    for e in &entries {
        heap.protect(e.value);
    }
    let result = (|| -> Result<(), NativeError> {
        for e in &entries {
            let name_v = Value::Str(heap.alloc_str(&e.name).map_err(|_| oom())?);
            crate::builtin_object_array::call_function(
                heap,
                callback,
                this_arg,
                &[e.value, name_v, fd_val],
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
            for e in &entries {
                heap.protect(e.value);
            }
            let result = (|| -> Result<(), NativeError> {
                for (i, e) in entries.iter().enumerate() {
                    let name_v = Value::Str(heap.alloc_str(&e.name).map_err(|_| oom())?);
                    let pair = array_of(heap, &[name_v, e.value])?;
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
        for e in read_entries(heap, arr) {
            let v = Value::Str(heap.alloc_str(&e.name).map_err(|_| oom())?);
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
        .map(|e| e.value)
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
            append_triple(heap, arr, name, value_v, KIND_STRING, None)?;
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
    // ------------------------------------------------------------------
    // multipart/form-data serialization
    // ------------------------------------------------------------------

    /// A text entry. The heap is threaded through because a `Value::Str`
    /// with a heap-side payload is *not* self-rooting: dropping the heap it
    /// was allocated in frees the bytes behind the handle (the
    /// "handles are not roots" trap — building one in a temporary heap
    /// segfaults the moment the serializer reads it).
    fn entry(heap: &mut Heap, name: &str, value: &str) -> Entry {
        let v = Value::Str(heap.alloc_str(value).expect("alloc"));
        Entry {
            name: name.to_string(),
            value: v,
            is_file: false,
            filename: None,
        }
    }

    /// A file entry. The value is a dummy object: the caller-supplied
    /// `file_bytes` closure stands in for the blob island, so its identity
    /// is irrelevant here.
    fn file_entry(heap: &mut Heap, name: &str, filename: Option<&str>) -> Entry {
        let obj = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("alloc");
        Entry {
            name: name.to_string(),
            value: Value::Object(obj),
            is_file: true,
            filename: filename.map(str::to_string),
        }
    }

    /// Serialize with a fixed boundary and no file payloads.
    fn ser(entries: &[Entry]) -> String {
        let body = serialize_multipart(
            entries,
            |_| None,
            |e| e.filename.clone().unwrap_or_else(|| "blob".to_string()),
            |n| {
                // A deterministic filler in the spec alphabet.
                vec![b'x'; n]
            },
        )
        .expect("serialize");
        String::from_utf8(body.bytes).expect("utf-8")
    }

    #[test]
    fn empty_form_data_is_just_the_close_delimiter() {
        // No parts, so no part CRLF: the body is the close delimiter alone.
        let body = ser(&[]);
        assert_eq!(body, "--xxxxxxxxxxxxxxxxxxxxxxxx--");
    }

    #[test]
    fn one_text_part_framing_is_exact() {
        let mut heap = Heap::new();
        let body = ser(&[entry(&mut heap, "a", "1")]);
        let want = "--xxxxxxxxxxxxxxxxxxxxxxxx\r\n\
                    Content-Disposition: form-data; name=\"a\"\r\n\
                    \r\n\
                    1\r\n\
                    --xxxxxxxxxxxxxxxxxxxxxxxx--";
        assert_eq!(body, want);
    }

    #[test]
    fn parts_are_separated_by_their_own_crlf_terminator() {
        let mut heap = Heap::new();
        // Two parts: the first body's CRLF is its terminator, the second
        // delimiter follows immediately — no extra blank line between them.
        let body = ser(&[entry(&mut heap, "a", "1"), entry(&mut heap, "b", "2")]);
        assert!(
            body.contains("1\r\n--xxxxxxxxxxxxxxxxxxxxxxxx\r\n"),
            "missing CRLF-terminated delimiter between parts: {body:?}"
        );
        assert!(!body.contains("1\r\n\r\n--"), "spurious blank line");
        assert_eq!(body.matches("Content-Disposition").count(), 2);
        assert!(body.ends_with("--xxxxxxxxxxxxxxxxxxxxxxxx--"));
    }

    #[test]
    fn text_parts_carry_no_content_type_and_no_filename() {
        let mut heap = Heap::new();
        let body = ser(&[entry(&mut heap, "a", "1")]);
        assert!(!body.contains("Content-Type"));
        assert!(!body.contains("filename"));
    }

    #[test]
    fn file_part_has_filename_and_content_type() {
        let mut heap = Heap::new();
        let body = serialize_multipart(
            &[file_entry(&mut heap, "f", Some("notes.txt"))],
            |_| Some(Ok((b"hi".to_vec(), Some("text/plain".to_string())))),
            |e| e.filename.clone().expect("filename"),
            |n| vec![b'x'; n],
        )
        .expect("serialize");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        let want = "--xxxxxxxxxxxxxxxxxxxxxxxx\r\n\
                    Content-Disposition: form-data; name=\"f\"; filename=\"notes.txt\"\r\n\
                    Content-Type: text/plain\r\n\
                    \r\n\
                    hi\r\n\
                    --xxxxxxxxxxxxxxxxxxxxxxxx--";
        assert_eq!(body, want);
    }

    #[test]
    fn file_part_with_empty_type_omits_the_header() {
        let mut heap = Heap::new();
        // Spec: append `Content-Type` only for a non-empty type, so a
        // `new Blob([])` part has no such header rather than an empty one.
        let body = serialize_multipart(
            &[file_entry(&mut heap, "f", None)],
            |_| Some(Ok((b"x".to_vec(), Some(String::new())))),
            |_| "blob".to_string(),
            |n| vec![b'x'; n],
        )
        .expect("serialize");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        assert!(body.contains("filename=\"blob\""));
        assert!(!body.contains("Content-Type"));
    }

    #[test]
    fn file_part_without_any_payload_serializes_empty() {
        let mut heap = Heap::new();
        // A blob whose host record is gone (or a page-forged kind=file
        // slot) degrades to an empty part rather than failing the request.
        let body = serialize_multipart(
            &[file_entry(&mut heap, "f", Some("gone.bin"))],
            |_| None,
            |e| e.filename.clone().expect("filename"),
            |n| vec![b'x'; n],
        )
        .expect("serialize");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        assert!(body.contains("\r\n\r\n\r\n--"), "empty payload: {body:?}");
    }

    #[test]
    fn quote_cr_and_lf_in_a_name_are_percent_escaped() {
        // The spec's escape: only `"`, CR and LF change, so a value
        // containing other control bytes or UTF-8 passes through.
        let mut out = Vec::new();
        escape_for_multipart("a\"b\rc\nd", &mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "a%22b%0Dc%0Ad");
    }

    #[test]
    fn escaping_leaves_utf8_and_backslashes_alone() {
        let mut out = Vec::new();
        escape_for_multipart("café\\x", &mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "café\\x");
    }

    #[test]
    fn a_quoted_name_cannot_break_out_of_the_parameter() {
        let mut heap = Heap::new();
        // The security property behind the escape: a name crafted to close
        // the quoted string and inject a header stays one parameter.
        let body = ser(&[entry(&mut heap, "a\"; filename=\"evil", "1")]);
        assert_eq!(body.matches("Content-Disposition").count(), 1);
        assert!(!body.contains("filename=\"evil\""));
        assert!(body.contains("name=\"a%22; filename=%22evil\""));
    }

    #[test]
    fn a_crlf_in_a_name_cannot_inject_a_header_line() {
        let mut heap = Heap::new();
        // Same property for CRLF: without the escape a page could add its
        // own `Content-Type` (or another part) to the wire form.
        let body = ser(&[entry(&mut heap, "a\r\nX-Injected: 1", "1")]);
        // The literal text survives (it is part of the name), but the CRLF
        // that would make it a *header line* does not: no escape-free LF is
        // left before it, so the whole thing stays inside the quoted
        // parameter.
        assert!(!body.contains("\r\nX-Injected"));
        assert!(body.contains("name=\"a%0D%0AX-Injected: 1\""));
        // Exactly one header block per part.
        assert_eq!(body.matches("Content-Disposition").count(), 1);
        assert_eq!(body.matches("\r\n\r\n").count(), 1);
    }

    #[test]
    fn text_values_are_not_escaped() {
        let mut heap = Heap::new();
        // Only parameters are escaped; a value containing quotes and CRLF
        // travels verbatim (it is the body, not a quoted parameter).
        let body = ser(&[entry(&mut heap, "a", "x\"y\r\nz")]);
        assert!(body.contains("\r\n\r\nx\"y\r\nz\r\n"));
    }

    #[test]
    fn filename_path_is_stripped_to_the_last_segment() {
        // The spec's "file name's path" step, and what keeps a traversal
        // out of the wire form.
        assert_eq!(strip_filename_path("../etc/passwd"), "passwd");
        assert_eq!(strip_filename_path("dir/sub/name.txt"), "name.txt");
        assert_eq!(
            strip_filename_path("C:\\windows\\system32\\evil.exe"),
            "evil.exe"
        );
        assert_eq!(strip_filename_path("plain.txt"), "plain.txt");
        // Trailing separators are not a segment of their own.
        assert_eq!(strip_filename_path("dir/"), "dir");
        assert_eq!(strip_filename_path("name/"), "name");
        assert_eq!(strip_filename_path("a/b/"), "b");
        assert_eq!(strip_filename_path("/"), "");
        assert_eq!(strip_filename_path(""), "");
    }

    #[test]
    fn filename_escaping_runs_after_the_path_strip() {
        // Order matters: the strip must see the raw name, so a separator
        // that only exists after escaping cannot survive as a path.
        let mut heap = Heap::new();
        let body = serialize_multipart(
            &[file_entry(&mut heap, "f", Some("dir/a\"b.txt"))],
            |_| Some(Ok((Vec::new(), None))),
            |e| strip_filename_path(e.filename.as_deref().expect("filename")),
            |n| vec![b'x'; n],
        )
        .expect("serialize");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        assert!(body.contains("filename=\"a%22b.txt\""), "{body:?}");
    }

    #[test]
    fn generated_boundary_uses_the_spec_alphabet_and_length() {
        // The token carries no `--`: it is the `Content-Type` parameter,
        // and the framing (not the token) supplies the RFC 2046 prefix.
        let token = generate_boundary_with(random_boundary_chars);
        assert_eq!(token.len(), BOUNDARY_LEN);
        assert!(!token.starts_with("--"), "token must be bare: {token:?}");
        assert!(
            token.bytes().all(|c| c.is_ascii_alphanumeric()),
            "token outside [0-9a-zA-Z]: {token:?}"
        );
    }

    #[test]
    fn generated_boundaries_differ_between_calls() {
        // Not a randomness proof, only a guard against a hard-coded
        // constant creeping in: two draws must differ.
        let a = generate_boundary_with(random_boundary_chars);
        let b = generate_boundary_with(random_boundary_chars);
        assert_ne!(a, b);
    }

    #[test]
    fn boundary_detection_finds_the_token_anywhere_in_the_payload() {
        // The bare token counts, and so does the delimiter form with the
        // RFC 2046 `--` prefix (a payload containing that would be read as
        // a delimiter line).
        assert!(boundary_occurs("abc", b"xxabcxx"));
        assert!(boundary_occurs("abc", b"--abc"));
        assert!(boundary_occurs("abc", b"zz--abc--zz"));
        assert!(boundary_occurs("abc", b"abc"));
        assert!(!boundary_occurs("abc", b"ab-c"));
        assert!(!boundary_occurs("abc", b""));
    }

    #[test]
    fn a_payload_that_contains_the_first_boundary_forces_a_redraw() {
        let mut heap = Heap::new();
        // The security property from the spec's boundary algorithm: a form
        // value that happens to contain the delimiter cannot terminate a
        // part early, because the serializer draws again.
        let hostile = "beforexxxxxxxxxxxxxxxxxxxxxxxxafter";
        let body = serialize_multipart(
            &[entry(&mut heap, "a", hostile)],
            |_| None,
            |_| "blob".to_string(),
            |n| vec![b'x'; n],
        );
        // Every draw is the same filler here, so all attempts collide and
        // the serializer refuses rather than emitting an ambiguous body.
        assert!(
            body.is_err(),
            "a boundary present in the payload must not be accepted"
        );

        // With a second, distinct draw available the retry succeeds and the
        // payload survives intact inside its part.
        let mut draws = 0;
        let body = serialize_multipart(
            &[entry(&mut heap, "a", hostile)],
            |_| None,
            |_| "blob".to_string(),
            |n| {
                draws += 1;
                if draws == 1 {
                    vec![b'x'; n]
                } else {
                    vec![b'q'; n]
                }
            },
        )
        .expect("second draw must be accepted");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        assert_eq!(draws, 2, "the first draw collided, the second did not");
        assert!(body.starts_with("--qqqqqq"), "{body:?}");
        assert!(body.contains(hostile));
    }

    #[test]
    fn content_type_carries_the_boundary() {
        let body = serialize_multipart(&[], |_| None, |_| "blob".to_string(), |n| vec![b'x'; n])
            .expect("serialize");
        assert_eq!(
            body.content_type(),
            format!("multipart/form-data; boundary={}", body.boundary)
        );
    }

    #[test]
    fn oversize_body_is_refused() {
        // The cap exists because a page-sized FormData goes to a worker
        // thread; check the arithmetic at the boundary rather than
        // allocating 32 MiB in the test.
        let mut heap = Heap::new();
        let big = "x".repeat(MAX_MULTIPART_BYTES / 2 + 1);
        let v = Value::Str(heap.alloc_str(&big).expect("alloc"));
        let entries = [
            Entry {
                name: "a".to_string(),
                value: v,
                is_file: false,
                filename: None,
            },
            Entry {
                name: "b".to_string(),
                value: v,
                is_file: false,
                filename: None,
            },
        ];
        let r = serialize_multipart(
            &entries,
            |_| None,
            |_| "blob".to_string(),
            |n| vec![b'x'; n],
        );
        assert!(r.is_err(), "two half-cap bodies must exceed the cap");
    }

    // ------------------------------------------------------------------
    // end-to-end: a real FormData in a page realm, serialized
    // ------------------------------------------------------------------

    /// Serialize a `FormData` built by `script` (which must leave it in the
    /// global `fd`) and return `(body, boundary)`.
    fn serialize_fd(vm: &mut crate::vm::Vm, script: &str) -> (String, String) {
        vm.eval(script).expect("build fd");
        let fd = vm.eval("fd").expect("read back fd");
        let body = multipart_body_of(vm.heap(), fd)
            .expect("fd is a FormData")
            .expect("serialize");
        (
            String::from_utf8(body.bytes).expect("utf-8 wire form"),
            body.boundary,
        )
    }

    #[test]
    fn e2e_text_entries_reach_the_wire_in_order() {
        // The whole path: `append` from script, entries read back through
        // the hidden array, framing written. Order is insertion order.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, boundary) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); fd.append('a', '1'); fd.append('b', 'two');",
        );
        assert!(body.starts_with(&format!("--{boundary}\r\n")));
        assert!(body.ends_with(&format!("--{boundary}--")));
        let a = body.find("name=\"a\"").expect("part a");
        let b = body.find("name=\"b\"").expect("part b");
        assert!(a < b, "insertion order preserved: {body:?}");
        assert!(body.contains("\r\n\r\n1\r\n"));
        assert!(body.contains("\r\n\r\ntwo\r\n"));
    }

    #[test]
    fn e2e_blob_filename_argument_names_the_part() {
        // The refactor's reason for existing: the `filename` argument is
        // stored beside the value (not reified into a File), and it is what
        // the part is named after.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); fd.append('upload', new Blob(['hello'], {type: 'text/plain'}), 'notes.txt');",
        );
        assert!(
            body.contains("name=\"upload\"; filename=\"notes.txt\""),
            "{body:?}"
        );
        assert!(body.contains("Content-Type: text/plain\r\n"), "{body:?}");
        assert!(body.contains("\r\n\r\nhello\r\n"), "{body:?}");
    }

    #[test]
    fn e2e_blob_without_a_filename_is_named_blob() {
        // Spec default for a bare Blob.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); fd.append('f', new Blob(['x']));",
        );
        assert!(body.contains("filename=\"blob\""), "{body:?}");
        // An empty type contributes no Content-Type header at all.
        assert!(!body.contains("Content-Type"), "{body:?}");
    }

    #[test]
    fn e2e_file_instance_uses_its_own_name_when_no_filename_given() {
        // `File`'s name, read from the file island's host table — not the
        // page-visible (and shadowable) `name` getter.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); \
             fd.append('doc', new File(['body'], 'report.txt', {type: 'text/plain'}));",
        );
        assert!(body.contains("filename=\"report.txt\""), "{body:?}");
    }

    #[test]
    fn e2e_explicit_filename_wins_over_the_files_own_name() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); \
             fd.append('doc', new File(['b'], 'orig.txt'), 'renamed.txt');",
        );
        assert!(body.contains("filename=\"renamed.txt\""), "{body:?}");
        assert!(!body.contains("orig.txt"), "{body:?}");
    }

    #[test]
    fn e2e_filename_path_is_stripped_on_the_wire() {
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); fd.append('f', new Blob(['x']), '../../etc/passwd');",
        );
        assert!(body.contains("filename=\"passwd\""), "{body:?}");
        assert!(!body.contains(".."), "no traversal on the wire: {body:?}");
    }

    #[test]
    fn e2e_text_entry_ignores_a_third_argument() {
        // WebIDL: `filename` belongs to the Blob overload, so a text append
        // never gains one (Chrome does not even read the argument).
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); fd.append('a', 'text', 'ignored.txt');",
        );
        assert!(!body.contains("filename"), "{body:?}");
        assert!(body.contains("\r\n\r\ntext\r\n"), "{body:?}");
    }

    #[test]
    fn e2e_set_replaces_the_filename_too() {
        // `set` rebuilds the entry, so the filename must follow the value it
        // replaces rather than lingering from the old entry.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, _) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); \
             fd.append('f', new Blob(['1']), 'first.txt'); \
             fd.set('f', new Blob(['2']), 'second.txt');",
        );
        assert!(body.contains("filename=\"second.txt\""), "{body:?}");
        assert!(!body.contains("first.txt"), "{body:?}");
        assert_eq!(body.matches("name=\"f\"").count(), 1);
        assert!(body.contains("\r\n\r\n2\r\n"), "{body:?}");
    }

    #[test]
    fn e2e_get_all_still_surfaces_the_original_blob_wrapper() {
        // The divergence the entry model exists to preserve: storing the
        // filename beside the value keeps `get`/`getAll` returning the very
        // object the page appended (spec would return a fresh File).
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        assert!(eval_bool(
            &mut vm,
            "var b = new Blob(['x']); var fd = new FormData(); \
             fd.append('f', b, 'n.txt'); \
             fd.get('f') === b && fd.getAll('f')[0] === b"
        ));
        // ...and the filename still reached the entry (the wire proves it).
        let fd = vm.eval("fd").expect("fd");
        let body = multipart_body_of(vm.heap(), fd)
            .expect("FormData")
            .expect("serialize");
        let body = String::from_utf8(body.bytes).expect("utf-8");
        assert!(body.contains("filename=\"n.txt\""), "{body:?}");
    }

    #[test]
    fn e2e_boundary_is_absent_from_the_payload() {
        // The property the retry loop exists for: a form value holding a
        // delimiter-shaped string cannot be mistaken for framing.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        let (body, boundary) = serialize_fd(
            &mut vm,
            "var fd = new FormData(); \
             fd.append('a', 'prefix--' + 'x'.repeat(40) + '--suffix');",
        );
        // The payload's own text is intact...
        assert!(body.contains("prefix--xxxx"), "{body:?}");
        // ...and its delimiters are not the real one.
        let mut hits = 0;
        for (i, _) in body.match_indices(&format!("--{boundary}")) {
            assert!(
                i == 0 || body.as_bytes()[i - 2..i] == *b"\r\n",
                "delimiter only at line starts: {body:?}"
            );
            hits += 1;
        }
        assert_eq!(hits, 2, "one open + one close delimiter: {body:?}");
    }

    #[test]
    fn e2e_non_form_data_is_not_serialized() {
        // The `None` contract callers dispatch on.
        let (mut vm, _doc, _ctx) = setup(b"<html><body></body></html>");
        // Evaluate first, then borrow the heap: `heap()` holds an immutable
        // borrow of the VM that `eval` needs mutably.
        let blob = vm.eval("new Blob(['x'])").expect("blob");
        assert!(!is_form_data_value(vm.heap(), blob));
        assert!(multipart_body_of(vm.heap(), blob).is_none());
        let fd = vm.eval("new FormData()").expect("fd");
        assert!(is_form_data_value(vm.heap(), fd));
    }
}
