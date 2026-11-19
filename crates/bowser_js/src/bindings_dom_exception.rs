//! `DOMException`: the WebIDL error type every DOM API throws
//! (WebIDL §3.2, the `DOMException` interface; DOM Standard §1.4's
//! legacy code table).
//!
//! Until now the engine had **no** `DOMException` type at all: every
//! binding that needed one threw a `TypeError` with the DOM name
//! embedded in the message text (the convention documented at
//! `bowser_dom::PopoverError`, `bindings_canvas`, `bindings_crypto`,
//! `bindings_idb`, …). Page script therefore had no way to branch on
//! `err.name === 'NotFoundError'` — the machine-readable shape simply
//! did not exist. This module installs the missing global. It does not
//! (and cannot, from here) re-point the existing throw sites: they keep
//! their `TypeError`-with-name-in-message behavior until the wiring
//! pass rewrites them.
//!
//! ## What is installed
//!
//! * a global `DOMException` constructor (`length` 0, like the
//!   platform's), writable / non-enumerable / configurable (spec §18
//!   global-binding attributes; Chrome-verified),
//! * `DOMException.prototype`, chained to `%Error.prototype%` so
//!   `new DOMException(...) instanceof Error` holds (Chrome parity),
//!   carrying `constructor`, `Symbol.toStringTag` = `"DOMException"`,
//!   the `name`/`message`/`code` accessors, `toString`, and the full
//!   legacy constant set,
//! * the same legacy constants on the constructor object itself
//!   (Chrome defines them on both).
//!
//! ## Instance shape
//!
//! `new DOMException(message = "", name = "Error")` builds an **ordinary
//! object** (no `ObjectKind` tag: the engine's error objects are
//! ordinary too, and a new tag would be unreachable from here). Its
//! prototype is `new.target.prototype` when that names an object (so
//! `class D extends DOMException` and `Reflect.construct` both work —
//! better than the `CustomEvent` island, which must bake a realm id onto
//! the constructor and therefore fails closed for subclasses), else
//! `%Object.prototype%` per `OrdinaryCreateFromConstructor` step 5.
//!
//! Every instance carries:
//!
//! * hidden slots `"\u{0}bowser:domexception-name"` /
//!   `"…-message"` — the authoritative state. Their **presence is the
//!   brand**: the prototype accessors answer from them and throw when
//!   they are missing, so `Object.create(DOMException.prototype).name`
//!   is a `TypeError` (Chrome: `Illegal invocation`),
//! * own read-only data properties `name`, `message`, `code`
//!   (non-writable, enumerable, configurable — this crate's read-only
//!   data convention, see `bindings_event`'s `def_readonly`). The brief
//!   asked for own members; Chrome keeps them as *branded prototype
//!   accessors* instead, and that difference is observable (see
//!   divergences below).
//!
//! No host table, no timers, no `Gc` handles in Rust state: everything
//! lives in the object's own hidden slots, so instances are collected
//! with the heap and there is nothing to tear down per context.
//! [`remove_dom_exception_context`] exists only to match the installer
//! shape of its siblings and is a documented no-op.
//!
//! ## Legacy codes
//!
//! `code` is derived from `name` once, at construction, from the
//! WhatWG "legacy code" table. Only the names in that table get a
//! non-zero code; every other name (including the reserved ones the
//! platform never throws, e.g. `ValidationError`) reports `0` —
//! Chrome-verified. The **constants** are a superset: all 25 legacy
//! `*_ERR` values exist on both the constructor and the prototype, with
//! their historical numbers, even where no name maps back to them.
//!
//! ## Divergences from the web platform
//!
//! * **Own data members instead of branded accessors.** Chrome's
//!   `name`/`message`/`code` are accessors on the prototype reading an
//!   internal slot, so a fresh instance has *no* own properties:
//!   `Object.keys(new DOMException('a','b'))` is `[]` and
//!   `JSON.stringify` gives `"{}"`. Here the three members are own,
//!   enumerable data properties, so the keys list is
//!   `["name","message","code"]` and `JSON.stringify` emits them. This
//!   is the shape the task asked for (self-describing, machine
//!   readable without a prototype walk) and it is pinned by a test so
//!   the difference stays deliberate. The prototype accessors still
//!   exist and answer identically — they are what you see after
//!   `delete e.name`, and they are the brand check.
//! * **Read-only means non-writable, not setter-less.** Assignment to
//!   the own members is ignored in sloppy mode and throws in strict
//!   mode (non-writable own data property: both are spec-correct). The
//!   prototype accessors carry a no-op setter — again the engine-wide
//!   read-only convention (`n_readonly_set` in `bindings_event`), so a
//!   *strict* assignment to a shadowed-then-deleted member silently
//!   does nothing where Chrome throws `TypeError` for a missing setter.
//! * **`toString` is owned by `DOMException.prototype`.** The spec has
//!   `DOMException.prototype.toString` be the *same function object* as
//!   `Error.prototype.toString`; here it is a separate native with
//!   identical behavior (`[[Get]]` of `name`/`message`, `"Error"`
//!   default, `name + ": " + message` composition, bare `name` when the
//!   message is empty). Owning it keeps `new DOMException().toString()`
//!   working on a heap with no `Error` intrinsics at all (bare test
//!   heaps), which matters more than function identity.
//! * **No `stack`.** The engine's `Error` objects carry no `stack`
//!   either (there is no caller-chain introspection), so a
//!   `DOMException` has no `stack` property at all:
//!   `typeof new DOMException().stack === "undefined"`, where Chrome
//!   reports `"string"`. Nothing is emulated — an empty or fabricated
//!   stack would be a lie that breaks `if (e.stack)` feature probes.
//! * **`Symbol.toStringTag` is a plain data property** (non-writable,
//!   non-enumerable, configurable: `Object.prototype.toString` reads
//!   data tags only, `accessor tags` are a documented engine v1 gap),
//!   so `Object.prototype.toString.call(e)` is `"[object DOMException]"`
//!   exactly like Chrome.
//! * **No `DOMException` ⇒ `TypeError` migration anywhere yet.** Every
//!   existing throw site still throws its `TypeError` with the DOM name
//!   in the message. This module only makes the *type* available so the
//!   migration has somewhere to land.
//!

use crate::bindings::{ApiError, ContextId, def_accessor, def_native, err_type};
use crate::builtin_object_array::{spec_get, to_string_js};
use crate::builtin_reflect_proxy::{js_num, new_native_constructor};
use crate::gc::{AllocError, Gc, Heap, PropKey, WellKnown};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::vm::active_new_target;
use crate::wtf8::{Wtf8, Wtf8Buf};

/// Hidden slot holding the `name` this exception was built with. Its
/// presence on a receiver is the brand the prototype accessors check.
const NAME_SLOT: &str = "\u{0}bowser:domexception-name";

/// Hidden slot holding the `message`.
const MESSAGE_SLOT: &str = "\u{0}bowser:domexception-message";

/// The exception thrown by an accessor on an unbranded receiver. Chrome
/// words it `Illegal invocation`; the leading method name keeps the
/// engine's "which call was it" error hygiene.
const BRAND_ERROR: &str = "Illegal invocation";

/// The `name` → `code` table from WebIDL's legacy `DOMException` codes
/// (§"Legacy code constants"), listing only the names the platform
/// actually throws. Every other name (including the reserved
/// `ValidationError`, `QuotaExceededError`, …) reports `0`.
const THROWN_CODES: &[(&str, i32)] = &[
    ("IndexSizeError", 1),
    ("HierarchyRequestError", 3),
    ("WrongDocumentError", 4),
    ("InvalidCharacterError", 5),
    ("NoModificationAllowedError", 7),
    ("NotFoundError", 8),
    ("NotSupportedError", 9),
    ("InvalidStateError", 11),
    ("SyntaxError", 12),
    ("InvalidModificationError", 13),
    ("NamespaceError", 14),
    ("InvalidAccessError", 15),
    ("SecurityError", 18),
    ("NetworkError", 19),
    ("AbortError", 20),
    ("TimeoutError", 23),
    ("DataCloneError", 25),
    ("InvalidNodeTypeError", 24),
];

/// Every legacy constant, including the reserved ones that no name maps
/// to. Chrome defines all of these on both the constructor and the
/// prototype; they are kept for `if (e.code === DOMException.QUOTA_EXCEEDED_ERR)`
/// style feature detection.
const LEGACY_CONSTANTS: &[(&str, i32)] = &[
    ("INDEX_SIZE_ERR", 1),
    ("DOMSTRING_SIZE_ERR", 2),
    ("HIERARCHY_REQUEST_ERR", 3),
    ("WRONG_DOCUMENT_ERR", 4),
    ("INVALID_CHARACTER_ERR", 5),
    ("NO_DATA_ALLOWED_ERR", 6),
    ("NO_MODIFICATION_ALLOWED_ERR", 7),
    ("NOT_FOUND_ERR", 8),
    ("NOT_SUPPORTED_ERR", 9),
    ("INUSE_ATTRIBUTE_ERR", 10),
    ("INVALID_STATE_ERR", 11),
    ("SYNTAX_ERR", 12),
    ("INVALID_MODIFICATION_ERR", 13),
    ("NAMESPACE_ERR", 14),
    ("INVALID_ACCESS_ERR", 15),
    ("VALIDATION_ERR", 16),
    ("TYPE_MISMATCH_ERR", 17),
    ("SECURITY_ERR", 18),
    ("NETWORK_ERR", 19),
    ("ABORT_ERR", 20),
    ("URL_MISMATCH_ERR", 21),
    ("QUOTA_EXCEEDED_ERR", 22),
    ("TIMEOUT_ERR", 23),
    ("INVALID_NODE_TYPE_ERR", 24),
    ("DATA_CLONE_ERR", 25),
];

/// The legacy `code` for a `name`, or `0` when the name is not one the
/// platform throws (WebIDL legacy table).
fn code_of(name: &str) -> i32 {
    THROWN_CODES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, code)| code)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Instance construction
// ---------------------------------------------------------------------------

/// One fully-resolved construction: the stringified arguments and the
/// derived legacy code. Built before the instance allocates so a
/// throwing `toString` cannot leave a half-built object behind.
struct ExceptionParams {
    name: Wtf8Buf,
    message: Wtf8Buf,
    code: i32,
}

/// Read the `(message, name)` arguments with their WebIDL `DOMString`
/// defaults: a **missing or `undefined`** argument takes the default
/// (`""` / `"Error"`); anything else — `null` included — is stringified
/// (`new DOMException(null, null)` ⇒ name `"null"`, message `"null"`,
/// Chrome-verified).
fn read_params(heap: &mut Heap, args: &[Value]) -> Result<ExceptionParams, NativeError> {
    let message = match args.first() {
        None | Some(Value::Undefined) => Wtf8Buf::new(),
        Some(v) => to_string_js(heap, *v)?,
    };
    if message.len() > MAX_STRING_BYTES {
        return Err(err_type("DOMException: message is too long"));
    }
    let name = match args.get(1) {
        None | Some(Value::Undefined) => Wtf8Buf::from("Error"),
        Some(v) => to_string_js(heap, *v)?,
    };
    if name.len() > MAX_STRING_BYTES {
        return Err(err_type("DOMException: name is too long"));
    }
    // The legacy table is pure ASCII, so a lossless `&str` probe is exact
    // whenever the name is well formed; a name carrying a lone surrogate
    // cannot equal any table entry, so it takes the `0` arm (Chrome does
    // the same for any unknown name).
    let code = match name.as_wtf8().as_utf8() {
        Some(s) => code_of(s),
        None => 0,
    };
    Ok(ExceptionParams {
        name,
        message,
        code,
    })
}

/// Cap on the stored `name`/`message` sizes, in WTF-8 **bytes** (what
/// [`Wtf8Buf::len`] reports; a byte bound is what actually bounds
/// memory). WebIDL places no limit — the platform will happily build a
/// megabyte-long `DOMException` message — but the engine bounds
/// script-controlled storage everywhere (`bindings_form_data`'s entry
/// cap, `bindings_eventsource`'s data cap), and an exception is no place
/// to make an exception.
const MAX_STRING_BYTES: usize = 1 << 20;

/// The prototype for this construction: `new.target.prototype` when it
/// names an object (`OrdinaryCreateFromConstructor`, keeping
/// `class D extends DOMException` and `Reflect.construct` honest), else
/// `%Object.prototype%` (spec step 5 — a tampered or absent prototype
/// falls back rather than failing).
fn construct_proto(heap: &Heap) -> Value {
    if let Some(Value::Object(ctor)) = active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && matches!(p.value, Value::Object(_))
    {
        return p.value;
    }
    heap.object_prototype
        .map(Value::Object)
        .unwrap_or(Value::Null)
}

/// `new DOMException(message = "", name = "Error")`.
///
/// Called with `new` only: a plain call reaches here with no
/// `new.target` and throws `TypeError`, which is what the platform does
/// (WebIDL constructors are not callable).
fn n_dom_exception_ctor(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    if active_new_target().is_none() {
        return Err(err_type(
            "Failed to construct 'DOMException': Please use the 'new' operator",
        ));
    }
    let p = read_params(heap, args)?;
    let proto = construct_proto(heap);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    // The instance is unreachable until returned; hold it across the
    // allocations below (every `alloc_str`/`def` can collect).
    let base = heap.protect(Value::Object(obj));
    let built = build_instance(heap, obj, proto, &p);
    heap.release_temp(base);
    built.map(Value::Object)
}

/// Fill one instance: prototype link, hidden slots, the three own
/// read-only members, and the hidden brand marker.
fn build_instance(
    heap: &mut Heap,
    obj: Gc<Object>,
    proto: Value,
    p: &ExceptionParams,
) -> Result<Gc<Object>, NativeError> {
    heap.set_prototype(obj, proto);
    let name_val = alloc_str(heap, &p.name)?;
    let message_val = alloc_str(heap, &p.message)?;
    def_readonly(heap, obj, "name", name_val)?;
    def_readonly(heap, obj, "message", message_val)?;
    def_readonly(heap, obj, "code", js_num(f64::from(p.code)))?;
    // The brand slots come **after** the visible members so a collection
    // during their allocation can never leave an instance that answers
    // the accessors but looks unbranded. (Rooted by the caller either
    // way.) They stay writable so the internal define path can overwrite
    // them; page code cannot see a NUL-prefixed key.
    def_hidden(heap, obj, NAME_SLOT, name_val)?;
    def_hidden(heap, obj, MESSAGE_SLOT, message_val)?;
    Ok(obj)
}

/// `Value::Str` from a [`Wtf8Buf`], preserving lone surrogates.
fn alloc_str(heap: &mut Heap, buf: &Wtf8Buf) -> Result<Value, NativeError> {
    Ok(Value::Str(heap.alloc_str_wtf8(buf.as_wtf8())?))
}

/// A read-only own data property: non-writable, enumerable, configurable
/// (this crate's read-only data convention — `def_readonly` in
/// `bindings_event` is private, so the twin lives here).
fn def_readonly(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            writable: false,
            ..Property::data(value)
        },
    )
    .map_err(NativeError::from)
}

/// A hidden internal slot: writable, non-enumerable, non-configurable
/// (the `hidden` shape `bindings_file` uses).
fn def_hidden(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    value: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            writable: true,
            enumerable: false,
            configurable: false,
            ..Property::data(value)
        },
    )
    .map_err(NativeError::from)
}

// ---------------------------------------------------------------------------
// Prototype accessors (the brand check)
// ---------------------------------------------------------------------------

/// The receiver as an object, or the brand `TypeError`.
fn branded_receiver(this: Value, what: &str) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type(format!("{what}: {BRAND_ERROR}"))),
    }
}

/// Read one hidden slot off the receiver; a missing slot means the
/// receiver was never built by this constructor (`Object.create(
/// DOMException.prototype)`, a foreign object, `prototype` itself) —
/// the brand check, answered the way Chrome does.
fn brand_slot(heap: &Heap, this: Value, key: &str, what: &str) -> Result<Value, NativeError> {
    let obj = branded_receiver(this, what)?;
    match heap.get_property(obj, Wtf8::from_str(key)) {
        Some(p) => Ok(p.value),
        None => Err(err_type(format!("{what}: {BRAND_ERROR}"))),
    }
}

/// Assignments to the read-only attributes are ignored (sloppy) or
/// throw (strict) — non-writable own members do the work; the accessor's
/// setter is the engine-wide silent no-op twin (`n_readonly_set`).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn n_name_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = brand_slot(heap, this, NAME_SLOT, "get name")?;
    Ok(v)
}

fn n_message_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let v = brand_slot(heap, this, MESSAGE_SLOT, "get message")?;
    Ok(v)
}

/// `code`: derived from the *stored* name at construction, so
/// `Object.defineProperty(e, "name", …)` afterwards does not move it
/// (Chrome-verified: rewriting `name` leaves `code` at the original
/// value).
fn n_code_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let name = brand_slot(heap, this, NAME_SLOT, "get code")?;
    let Value::Str(s) = name else {
        return Ok(js_num(0.0));
    };
    Ok(js_num(f64::from(match s.as_wtf8().as_utf8() {
        Some(text) => code_of(text),
        None => 0,
    })))
}

/// `DOMException.prototype.toString()`: `name` alone when `message` is
/// empty, `name + ": " + message` otherwise, `"Error"` for an absent
/// `name` — the `Error.prototype.toString` algorithm (ECMA-262
/// 20.5.3.4), which is the same algorithm WebIDL points at.
///
/// Both members are read with `[[Get]]`, so a receiver that merely
/// *looks* like an exception (own or inherited `name`/`message`) works:
/// Chrome's `toString` is `Error.prototype.toString` verbatim and does
/// the same.
fn n_to_string(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type(format!("toString: {BRAND_ERROR}")));
    };
    let name = match spec_get(heap, obj, Wtf8::from_str("name"))? {
        Value::Undefined => Wtf8Buf::from("Error"),
        v => to_string_js(heap, v)?,
    };
    let message = match spec_get(heap, obj, Wtf8::from_str("message"))? {
        Value::Undefined => Wtf8Buf::new(),
        v => to_string_js(heap, v)?,
    };
    let out = if name.is_empty() {
        message
    } else if message.is_empty() {
        name
    } else {
        let mut out = name;
        out.push_str(": ");
        out.push_wtf8(message.as_wtf8());
        out
    };
    Ok(Value::Str(heap.alloc_wtf8_owned(out)?))
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// Install `DOMException` on `global`: the constructor, its prototype
/// (chained to `%Error.prototype%`), the branded accessors, `toString`,
/// `Symbol.toStringTag`, and the legacy constants on both objects.
///
/// Argument shape matches the sibling installers
/// (`bindings_event::install_event_ctors`, `bindings_canvas`): heap,
/// global, context id. The `ctx` is accepted for symmetry and **not
/// used** — the engine's error intrinsics are heap-global, not
/// per-context, and this module keeps no host-side state, so there is
/// no realm table to key. `Result<(), ApiError>` reports OOM only (every
/// define below fails solely on allocation).
// WIRING: called from `install_web_apis_inner` in `bindings.rs`.
pub fn install_dom_exception(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let _ = ctx;
    let ctor = new_native_constructor(heap, "DOMException", n_dom_exception_ctor, 0)
        .map_err(|_| ApiError::OutOfMemory)?;
    // `ctor` is unreachable until it reaches `global`; hold it (and the
    // prototype below) across every allocation.
    let base = heap.protect(Value::Object(ctor));
    let built = build_class(heap, global, ctor);
    heap.release_temp(base);
    built.map_err(ApiError::from)
}

/// The prototype half of the install (split out so the caller's temporary
/// root covers the constructor across all of it).
fn build_class(heap: &mut Heap, global: Gc<Object>, ctor: Gc<Object>) -> Result<(), AllocError> {
    let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let proto_base = heap.protect(Value::Object(proto));
    let built = build_proto(heap, global, ctor, proto);
    heap.release_temp(proto_base);
    built
}

/// `DOMException.prototype` members plus the global binding.
fn build_proto(
    heap: &mut Heap,
    global: Gc<Object>,
    ctor: Gc<Object>,
    proto: Gc<Object>,
) -> Result<(), AllocError> {
    // `%Error.prototype%` when the error intrinsics exist (they always do
    // on a `Vm`; a bare `Heap` may not), else `%Object.prototype%`.
    let parent = heap
        .error_prototype
        .or(heap.object_prototype)
        .map(Value::Object)
        .unwrap_or(Value::Null);
    heap.set_prototype(proto, parent);
    heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
    def_accessor(heap, proto, "name", n_name_get, n_readonly_set)?;
    def_accessor(heap, proto, "message", n_message_get, n_readonly_set)?;
    def_accessor(heap, proto, "code", n_code_get, n_readonly_set)?;
    def_native(heap, proto, "toString", n_to_string)?;
    define_tag(heap, proto)?;
    define_constants(heap, proto)?;
    define_constants(heap, ctor)?;
    heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
    // The global binding: writable, non-enumerable, configurable (§18).
    heap.define_property_str(
        global,
        "DOMException",
        Property {
            value: Value::Object(ctor),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )
}

/// `proto[Symbol.toStringTag] = "DOMException"`: non-writable,
/// non-enumerable, configurable (Chrome-verified). A data property —
/// `Object.prototype.toString` reads data tags only.
fn define_tag(heap: &mut Heap, proto: Gc<Object>) -> Result<(), AllocError> {
    let sym = heap.well_known_symbol(WellKnown::ToStringTag)?;
    let tag = heap.alloc_str("DOMException")?;
    heap.define_property_key(
        proto,
        PropKey::Symbol(sym),
        Property {
            value: Value::Str(tag),
            writable: false,
            enumerable: false,
            configurable: true,
        },
    )
}

/// Every legacy `*_ERR` constant: non-writable, **enumerable**,
/// non-configurable (Chrome-verified on both objects). `for (const k in
/// DOMException)` therefore lists them, which is how feature-detection
/// shims sniff the table.
fn define_constants(heap: &mut Heap, target: Gc<Object>) -> Result<(), AllocError> {
    for &(name, code) in LEGACY_CONSTANTS {
        heap.define_property_str(
            target,
            name,
            Property {
                value: js_num(f64::from(code)),
                writable: false,
                enumerable: true,
                configurable: false,
            },
        )?;
    }
    Ok(())
}

/// Tear down this module's per-context state — of which there is none:
/// instances keep their whole state in hidden slots on themselves and
/// are collected with the heap, and the install touches only the
/// heap-global error intrinsics. Present so `remove_context`'s call
/// sequence stays uniform across the `bindings_*` installers.
pub fn remove_dom_exception_context(_ctx: ContextId) {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{remove_context, web_apis};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A production-install fixture: the full page web-API set (so the
    /// error intrinsics exist and `%Error.prototype%` is real) on a
    /// parsed document. The registry holds the document weakly, so the
    /// fixture keeps the `Rc` alive.
    struct Fx {
        vm: crate::vm::Vm,
        // Kept alive on purpose: `WebApis` holds only a Weak reference to the
        // document and every DOM binding fails closed once it is dropped.
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) =
            bowser_dom::Document::parse_html(b"<html><body><div id=\"a\"></div></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install web apis"),
        );
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis is not an object");
        };
        install_dom_exception(vm.heap_mut(), g, ctx).expect("install DOMException");
        Fx { vm, doc, ctx }
    }

    /// Eval and read the result back as a string (`join`/`String(...)`
    /// results), the `bindings_event` `log` pattern.
    fn log(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string for {src:?}, got {v:?}"),
        }
    }

    /// The error text of a source expected to throw.
    fn err(fx: &mut Fx, src: &str) -> String {
        fx.vm
            .eval(src)
            .expect_err(&format!("{src} must throw"))
            .to_string()
    }

    #[test]
    fn constructor_shape_and_defaults() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "[DOMException.length, DOMException.name, \
                  new DOMException().name, new DOMException().message, \
                  new DOMException().code, new DOMException().toString()].join(',');"
            ),
            "0,DOMException,Error,,0,Error"
        );
        // Explicit members, and the WebIDL default for `undefined` only
        // (`null` stringifies).
        assert_eq!(
            log(
                &mut fx,
                "[new DOMException('x','AbortError').toString(), \
                  new DOMException(undefined,'AbortError').toString(), \
                  new DOMException(null,null).toString()].join('|');"
            ),
            "AbortError: x|AbortError|null: null"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn legacy_code_mapping() {
        let mut fx = setup();
        // Every name the platform throws maps to its legacy code; a
        // reserved-but-never-thrown name and an invented one both map to
        // 0 (Chrome parity).
        assert_eq!(
            log(
                &mut fx,
                "var probe = ['IndexSizeError','HierarchyRequestError', \
                    'WrongDocumentError','InvalidCharacterError', \
                    'NoModificationAllowedError','NotFoundError','NotSupportedError', \
                    'InvalidStateError','SyntaxError','InvalidModificationError', \
                    'NamespaceError','InvalidAccessError','SecurityError','NetworkError', \
                    'AbortError','TimeoutError','DataCloneError','InvalidNodeTypeError', \
                    'ValidationError','QuotaExceededError','Nope']; \
                 probe.map(function(n) { return String(new DOMException('m', n).code); }).join(',');"
            ),
            "1,3,4,5,7,8,9,11,12,13,14,15,18,19,20,23,25,24,0,0,0"
        );
        // The code is frozen at construction: rewriting `name` afterwards
        // does not move it (only the prototype accessor sees the change).
        assert_eq!(
            log(
                &mut fx,
                "var e = new DOMException('m','AbortError'); \
                 Object.defineProperty(e, 'name', {value: 'SyntaxError'}); \
                 [e.name, e.code].join(',');"
            ),
            // `code` is an own data property, so it keeps its value; the
            // redeclared `name` shadows the prototype accessor.
            "SyntaxError,20"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn legacy_constants_on_constructor_and_prototype() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "[DOMException.INDEX_SIZE_ERR, DOMException.ABORT_ERR, \
                  DOMException.DATA_CLONE_ERR, DOMException.QUOTA_EXCEEDED_ERR, \
                  DOMException.VALIDATION_ERR, \
                  DOMException.prototype.ABORT_ERR, \
                  DOMException.prototype.INVALID_NODE_TYPE_ERR, \
                  new DOMException('m','AbortError').ABORT_ERR].join(',');"
            ),
            "1,20,25,22,16,20,24,20"
        );
        // Attribute shape: enumerable + non-writable + non-configurable,
        // like Chrome (this is how `for...in` sniffing works).
        assert_eq!(
            log(
                &mut fx,
                "var d = Object.getOwnPropertyDescriptor(DOMException, 'ABORT_ERR'); \
                 [d.enumerable, d.writable, d.configurable, d.value].join(',');"
            ),
            "true,false,false,20"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn prototype_chain_and_instanceof() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "var e = new DOMException('m','NotFoundError'); \
                 [e instanceof DOMException, e instanceof Error, \
                  Object.getPrototypeOf(e) === DOMException.prototype, \
                  Object.getPrototypeOf(DOMException.prototype) === Error.prototype, \
                  Object.prototype.toString.call(e), \
                  e.constructor === DOMException].join(',');"
            ),
            "true,true,true,true,[object DOMException],true"
        );
        // A subclass keeps its own prototype (OrdinaryCreateFromConstructor).
        assert_eq!(
            log(
                &mut fx,
                "class MyErr extends DOMException {}; \
                 var e = new MyErr('m','AbortError'); \
                 [e instanceof MyErr, e instanceof DOMException, e instanceof Error, \
                  e.toString(), e.code].join(',');"
            ),
            "true,true,true,AbortError: m,20"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn members_are_read_only() {
        let mut fx = setup();
        // Own members: non-writable, enumerable, configurable.
        assert_eq!(
            log(
                &mut fx,
                "var d = Object.getOwnPropertyDescriptor(new DOMException('a','b'), 'message'); \
                 [d.writable, d.enumerable, d.configurable, d.value].join(',');"
            ),
            "false,true,true,a"
        );
        // Sloppy assignment is ignored; strict assignment throws.
        assert_eq!(
            log(
                &mut fx,
                "var e = new DOMException('a','AbortError'); \
                 e.message = 'zz'; e.code = 99; e.name = 'Nope'; \
                 [e.message, e.code, e.name, e.toString()].join(',');"
            ),
            "a,20,AbortError,AbortError: a"
        );
        let strict = err(
            &mut fx,
            "'use strict'; var e = new DOMException('a','AbortError'); e.name = 'x';",
        );
        assert!(
            strict.contains("TypeError"),
            "strict assign should be a TypeError, got {strict}"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn accessors_brand_check_and_after_delete() {
        let mut fx = setup();
        // Deleting the own member exposes the branded prototype accessor,
        // which still answers.
        assert_eq!(
            log(
                &mut fx,
                "var e = new DOMException('gone','AbortError'); delete e.name; \
                 delete e.message; delete e.code; \
                 [e.hasOwnProperty('name'), e.name, e.message, e.code, e.toString()].join(',');"
            ),
            "false,AbortError,gone,20,AbortError: gone"
        );
        // An unbranded receiver throws from every accessor, the way
        // Chrome reports `Illegal invocation`.
        for src in [
            "Object.create(DOMException.prototype).name",
            "Object.create(DOMException.prototype).message",
            "Object.create(DOMException.prototype).code",
            "DOMException.prototype.name",
        ] {
            let text = err(&mut fx, src);
            assert!(
                text.contains("TypeError") && text.contains("Illegal invocation"),
                "{src} -> {text}"
            );
        }
        remove_context(fx.ctx);
    }

    #[test]
    fn to_string_algorithm() {
        let mut fx = setup();
        assert_eq!(
            log(
                &mut fx,
                "[new DOMException('x','AbortError').toString(), \
                  new DOMException('', 'AbortError').toString(), \
                  new DOMException('x').toString(), \
                  new DOMException().toString()].join('|');"
            ),
            "AbortError: x|AbortError|Error: x|Error"
        );
        // `toString` is a `[[Get]]`-based method (the Error algorithm), so
        // a lookalike object stringifies identically and a `name` getter
        // runs.
        assert_eq!(
            log(
                &mut fx,
                "globalThis.tagRuns = 0; \
                 var fake = { get name() { tagRuns++; return 'Custom'; }, message: 'detail' }; \
                 [DOMException.prototype.toString.call(fake), tagRuns].join(',');"
            ),
            "Custom: detail,1"
        );
        // Absent `name` defaults to "Error"; a non-object receiver throws.
        let text = err(&mut fx, "DOMException.prototype.toString.call(7)");
        assert!(text.contains("TypeError"), "{text}");
        remove_context(fx.ctx);
    }

    #[test]
    fn construct_without_new_throws() {
        let mut fx = setup();
        let text = err(&mut fx, "DOMException('a','AbortError')");
        assert!(
            text.contains("TypeError") && text.contains("'new' operator"),
            "{text}"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn reflect_construct_and_bad_prototype_fallback() {
        let mut fx = setup();
        // `Reflect.construct` with a foreign `new.target` uses its
        // `prototype` (OrdinaryCreateFromConstructor), unlike the
        // `CustomEvent` island which must fail closed.
        assert_eq!(
            log(
                &mut fx,
                "function F() {}; \
                 var e = Reflect.construct(DOMException, ['m','TimeoutError'], F); \
                 [e instanceof F, e instanceof DOMException, e.code, e.name].join(',');"
            ),
            "true,false,23,TimeoutError"
        );
        // A non-object `prototype` falls back to `Object.prototype`
        // instead of failing the construction (spec step 5). The fallback
        // prototype is observable through `toString`: the instance no
        // longer inherits `DOMException.prototype.toString`, so
        // `Object.prototype.toString` answers — exactly what Chrome does
        // for the same input (`Reflect.construct` with a primitive
        // `prototype`).
        assert_eq!(
            log(
                &mut fx,
                "function G() {}; G.prototype = 42; \
                 var e = Reflect.construct(DOMException, ['m'], G); \
                 [Object.getPrototypeOf(e) === Object.prototype, \
                  e.name, e.message, e.code, String(e)].join(',');"
            ),
            "true,Error,m,0,[object Object]"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn no_stack_and_own_member_divergence_are_pinned() {
        let mut fx = setup();
        // No `stack`: the engine's `Error` has none either, and a
        // fabricated one would break `if (e.stack)` feature probes.
        assert_eq!(
            log(&mut fx, "typeof new DOMException('a','AbortError').stack;"),
            "undefined"
        );
        // Divergence from Chrome (documented): the three members are own,
        // enumerable data properties rather than branded accessors, so
        // `Object.keys`/`JSON.stringify` see them.
        assert_eq!(
            log(
                &mut fx,
                "var e = new DOMException('a','AbortError'); \
                 [Object.keys(e).join('-'), JSON.stringify(e)].join('|');"
            ),
            "name-message-code|{\"name\":\"AbortError\",\"message\":\"a\",\"code\":20}"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn install_shape_and_context_teardown() {
        // Bare-heap install: no page web APIs at all, so the prototype
        // chains to `Object.prototype` and `toString` still works — the
        // reason this module owns its own `toString` instead of aliasing
        // `Error.prototype.toString`.
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .expect("global");
        let ctx = ContextId(4242);
        {
            let base = heap.protect(Value::Object(global));
            install_dom_exception(&mut heap, global, ctx).expect("install");
            heap.release_temp(base);
        }
        // Dispatch the constructor directly (no VM): resolve it off the
        // global and drive the native with a `new.target`.
        let Value::Object(ctor) = heap
            .get_property(global, Wtf8::from_str("DOMException"))
            .map(|p| p.value)
            .expect("DOMException on global")
        else {
            panic!("DOMException is not an object");
        };
        let prev = crate::vm::set_new_target(Some(Value::Object(ctor)));
        let heap_base = heap.protect(Value::Object(global));
        let thrown = {
            let msg = heap.alloc_str("boom").expect("msg");
            let nm = heap.alloc_str("AbortError").expect("name");
            n_dom_exception_ctor(
                &mut heap,
                Value::Undefined,
                &[Value::Str(msg), Value::Str(nm)],
            )
        };
        heap.release_temp(heap_base);
        crate::vm::set_new_target(prev);
        let Value::Object(inst) = thrown.expect("constructed") else {
            panic!("constructor did not return an object");
        };
        let proto = heap
            .get_property(ctor, Wtf8::from_str("prototype"))
            .map(|p| p.value)
            .expect("prototype");
        assert_eq!(heap.get(inst).prototype, proto);
        for (key, want) in [("name", "AbortError"), ("message", "boom")] {
            let got = heap
                .get_property(inst, Wtf8::from_str(key))
                .map(|p| p.value)
                .expect(key);
            assert_eq!(got, Value::Str(heap.alloc_str(want).unwrap()));
        }
        let code = heap
            .get_property(inst, Wtf8::from_str("code"))
            .map(|p| p.value)
            .expect("code");
        assert_eq!(code, Value::Int(20));
        // Teardown: a documented no-op, but callable.
        remove_dom_exception_context(ctx);
        assert!(web_apis(ctx).is_none(), "no host table was created");
    }
}
