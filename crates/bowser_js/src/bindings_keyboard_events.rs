//! `KeyboardEvent`, `FocusEvent`, and `InputEvent`: the UI Events
//! (§5) constructor trio the engine's event-constructor set lacks.
//! `bindings.rs` installs `Event`, `WheelEvent`, `TouchEvent`, `Touch`,
//! `TouchList`, `MouseEvent`, `PointerEvent`, `SnapEvent`, and
//! `ToggleEvent` (see `install_event_classes`); none of the three
//! classes here exists anywhere in the crate yet, so this module owns
//! them outright — no fallback/no-clobber dance like the `CustomEvent`
//! island (`bindings_event`), whose fallback `Event` exists only for
//! heaps the engine's own install never touched.
//!
//! ## Instance shape
//!
//! Each constructor builds an ordinary object mirroring the engine
//! wrapper's per-instance surface (`wrap_event`'s shape — that
//! machinery is private to `bindings.rs`, so the surface is reproduced
//! rather than shared; the same boundary the `CustomEvent` island
//! hit):
//!
//! * data properties `type`, `bubbles`, `cancelable`, `composed`,
//!   `timeStamp` — **non-writable** (enumerable, configurable), per the
//!   spec's read-only attributes; the engine's own wrappers are looser
//!   (plain writable `def` members), the divergence the `CustomEvent`
//!   island documents and this module repeats. `timeStamp` is captured
//!   at construction from [`web_apis_now_ms`](crate::bindings::web_apis_now_ms)
//!   — the same time-origin clock `wrap_event` reads; `0.0` when the
//!   realm never registered web APIs (bare heaps),
//! * the class members are **own readonly data properties** on the
//!   instance (the `WheelEvent` deltas precedent: immutable
//!   init-dictionary values, not prototype accessors — the
//!   mouse/pointer accessors exist because one wrapper shape serves
//!   several event families off shared `dom::PointerData`, which is
//!   private). `KeyboardEvent`: `key`, `code`, `location`,
//!   `ctrlKey`/`shiftKey`/`altKey`/`metaKey`, `repeat`, `isComposing`,
//!   `charCode`/`keyCode`/`which`. `FocusEvent`: `relatedTarget`.
//!   `InputEvent`: `data`, `dataTransfer`, `inputType`, `isComposing`.
//!   Storing the values on the object itself keeps any `Value` member
//!   (`relatedTarget`, `dataTransfer`) GC-reachable through the event
//!   object — never through a Rust-side handle,
//! * accessors `defaultPrevented`, `target`/`currentTarget` (always
//!   `false`/`null`/`0` — the spec's answers for an event that has
//!   never been dispatched), `eventPhase`, `isTrusted` (always
//!   `false`: script-created events are never trusted), `cancelBubble`,
//!   `returnValue`; methods `preventDefault()`, `stopPropagation()`,
//!   `stopImmediatePropagation()`, `composedPath()` (always `[]`),
//! * the hidden realm id `"\u{0}bowser:ctx"` (mirroring every wrapper)
//!   plus flag storage under the same `"…bindings-event:*"` keys the
//!   `CustomEvent` island uses, so a future dispatch integration can
//!   recognize both modules' objects with one check. There is **no**
//!   `"\u{0}bowser:event"` dispatch handle: no state is registered in
//!   `WebApis::events`/`event_states` (private; see the wiring note).
//!
//! `KeyboardEvent.prototype`/`FocusEvent.prototype`/
//! `InputEvent.prototype`'s prototype is the global
//! `Event.prototype` (resolved at install), so `instanceof Event`
//! holds; each stays a distinct object carrying `constructor` (and
//! `getModifierState` for the keyboard one), mirroring how
//! `WheelEvent.prototype` extends `Event.prototype` in `bindings.rs`.
//! No `GcRoots` stash: the prototypes are reachable from the global
//! (`KeyboardEvent.prototype`), which is a root — the engine stashes
//! its prototypes because host dispatch resolves them without a
//! global reference, a path this module does not have.
//!
//! ## Dispatch
//!
//! Events minted here are **inert**: the engine's dispatch loop never
//! consults them (no event handle — module docs above).
//! `target.dispatchEvent(obj)` still works through `event_of`'s
//! plain-object path — it *clones* `type`/`bubbles`/`cancelable` into
//! a fresh engine wrapper and additionally reads `key` (the shape the
//! testdriver key dispatch uses), so a dispatched `KeyboardEvent`
//! keeps its type and `key` in front of listeners. The other class
//! members (`ctrlKey`, `code`, `relatedTarget`, `data`, ...) do not
//! survive the clone, and the delivered wrapper is a different object
//! than the one passed.
//!
//! ## Divergences from the spec (and from the engine's wrappers)
//!
//! * **Data members are genuinely read-only.** Every public member is
//!   non-writable (sloppy assignment silently ignores, strict throws),
//!   where the engine's wrapper members are writable. Script mutation
//!   of event state was never legitimate; this enforces it (the
//!   `CustomEvent` island's divergence, repeated).
//! * **`location`/`charCode`/`keyCode`/`which` are WebIDL
//!   `unsigned long`.** ToUint32 (modulo 2^32, sign fix-up, non-finite
//!   → 0) — the exact conversion `bindings.rs`'s private
//!   `to_u32_webidl` applies to `WheelEvent`'s `deltaMode` (a `-1`
//!   location reads as `4294967295`). No 0..=3 enum range gate: the
//!   spec types `location` as a plain `unsigned long`, and Chrome
//!   likewise reports out-of-range values verbatim
//!   (`{location: 9}` reads as `9`).
//! * **`charCode`/`keyCode`/`which` are read from the init dict.**
//!   `KeyboardEventInit` does not define them (browsers derive them
//!   from `key`/`code`); Chrome nevertheless honors them in the
//!   constructor while Firefox reports the `0` default. This module
//!   follows Chrome — the members are listed in the constructor's
//!   contract and tests.
//! * **`getModifierState` answers from the event's own four flags.**
//!   `"Alt"`, `"Control"`, `"Shift"`, `"Meta"` read the init flags;
//!   every other key (`"AltGraph"`, `"CapsLock"`, `"Fn"`, unknown
//!   strings, ...) reads as `false` — the same shape
//!   `MouseEvent.prototype.getModifierState` has (the stored flags
//!   are the whole truth; there is no live keyboard state to ask).
//! * **`relatedTarget`/`dataTransfer` accept any value.** The spec
//!   types them `EventTarget?`/`DataTransfer?`; the constructor stores
//!   the value verbatim (no wrapper validation — the `CustomEvent`
//!   `detail` precedent for `any?` members), so a number or string
//!   round-trips instead of throwing.
//! * **DOMString members stringify per WebIDL.** `key`/`code`/
//!   `inputType` are non-nullable `DOMString` (default `""`): an
//!   explicit `null` reads as `"null"` (no `LegacyNullToEmptyString`,
//!   the `ToggleEventInit` precedent in `bindings.rs`); an absent or
//!   `undefined` member takes its default. `data` is `DOMString?`:
//!   `null`/absent/`undefined` all read as `null`, any other value
//!   stringifies (`{data: 42}` reads as `"42"`).
//! * **Dictionary reads use full `[[Get]]`.** Inherited members count
//!   and accessor getters run with the options object as receiver
//!   (side effects run), mirroring `read_event_init`/`dict_get`.
//! * **Call form throws; missing or `undefined` type throws.** Without
//!   `new` the constructor cannot resolve its realm id through
//!   `new.target` and throws `TypeError` (the engine `Event`
//!   constructor's own behavior).
//! * **Subclasses without the baked realm id fail closed.**
//!   `class A extends KeyboardEvent {}` cannot resolve a realm through
//!   `new.target`, so construction throws `TypeError` (the engine's
//!   documented v1 gap, mirrored by the `CustomEvent` island).
//!
//! ## Wiring status
//!
//! The module's sole install entry point
//! ([`install_keyboard_events`]) is not yet called from
//! `install_web_apis_inner` — that call belongs to `bindings.rs`, which
//! this module must not edit. Until the wiring lands, every item is
//! unreachable from the crate root, so the module carries a
//! module-level `allow(dead_code)` (the `animation.rs` skeleton
//! precedent); the tests reach the install directly.
#![allow(dead_code)]

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, def_accessor, def_native, err_type,
    web_apis_now_ms, with_temp_root,
};
use crate::builtin_object_array::{call_function, to_number, walk_proto_chain};
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Canceled flag storage (hidden): `preventDefault()` sets it, the
/// `defaultPrevented`/`returnValue` accessors read it. The same key
/// the `CustomEvent` island uses — a future dispatch integration can
/// recognize both modules' objects with one check.
const PREVENTED_KEY: &str = "\u{0}bowser:bindings-event:canceled";

/// Stop-propagation flag storage (hidden): `stopPropagation()`,
/// `stopImmediatePropagation()`, and the `cancelBubble` setter set it;
/// the `cancelBubble` getter reads it.
const STOP_KEY: &str = "\u{0}bowser:bindings-event:stopped";

/// The `EventInit` base every constructor reads plus the
/// construction-time facts: the class members ride in the per-class
/// structs the readers return next to this one.
struct EventParams {
    ctx: u32,
    etype: String,
    bubbles: bool,
    cancelable: bool,
    composed: bool,
    time_stamp: f64,
}

/// `KeyboardEventInit` members (UI Events §5.5.5) beyond the base:
/// `key`/`code` (DOMString, default `""`), `location` (unsigned long,
/// default 0), the four modifier flags + `repeat`/`isComposing`
/// (boolean, default `false`), and the legacy `charCode`/`keyCode`/
/// `which` numbers the spec leaves undefined here (divergence in the
/// module docs: read for Chrome parity).
struct KeyboardInit {
    key: String,
    code: String,
    location: u32,
    ctrl: bool,
    shift: bool,
    alt: bool,
    meta: bool,
    repeat: bool,
    is_composing: bool,
    char_code: u32,
    key_code: u32,
    which: u32,
}

/// `FocusEventInit` members: `relatedTarget` (`EventTarget?`, default
/// `null`) — stored verbatim, any value accepted (module docs).
struct FocusInit {
    related_target: Value,
}

/// `InputEventInit` members: `data` (`DOMString?`, default `null`),
/// `dataTransfer` (`DataTransfer?` — verbatim, any value accepted),
/// `inputType` (DOMString, default `""`), `isComposing` (boolean,
/// default `false`).
struct InputInit {
    data: Value,
    data_transfer: Value,
    input_type: String,
    is_composing: bool,
}

/// Define one data property (the bindings `def` mirror, with the
/// native-side error type).
fn def(heap: &mut Heap, obj: Gc<Object>, name: &str, val: Value) -> Result<(), NativeError> {
    heap.define_property_str(obj, name, Property::data(val))
        .map_err(NativeError::from)
}

/// Define a readonly data property (non-writable, still enumerable and
/// configurable): how this module stores the immutable init facts and
/// the hidden flags, matching the engine's read-only data convention
/// (`def_readonly` in `bindings.rs`, which is private).
fn def_readonly(
    heap: &mut Heap,
    obj: Gc<Object>,
    name: &str,
    val: Value,
) -> Result<(), NativeError> {
    heap.define_property_str(
        obj,
        name,
        Property {
            writable: false,
            ..Property::data(val)
        },
    )
    .map_err(NativeError::from)
}

/// One dictionary-member probe: a data property hit or an accessor
/// whose getter must run (the receiver is the options object, so
/// getter side effects run, WebIDL's "present member" rule).
enum DictHit {
    Data(Value),
    Getter(Value),
}

/// `[[Get]]` of one dictionary member off the options object: own
/// properties first, then the prototype chain (an inherited member
/// counts), invoking accessor getters with the options object as
/// receiver. Absent members yield `None`; a present member yields
/// `Some(value)` — including `Some(Undefined)` for a member that is
/// present with the value `undefined` (callers decide what that
/// means; the DOMString reader turns it into the default, matching
/// `read_toggle_init`'s absent/undefined rule). Mirrors `dict_get` in
/// `bindings.rs`, which is private.
fn dict_lookup(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<Option<Value>, NativeError> {
    // The walk borrows the heap immutably; the getter call below needs
    // it mutably, so the value is extracted first.
    let hit = {
        let heap = &*heap;
        walk_proto_chain(heap, obj, |o| {
            if let Some(p) = heap.get_property(o, Wtf8::from_str(name)) {
                Some(DictHit::Data(p.value))
            } else {
                heap.get_accessor(o, Wtf8::from_str(name))
                    .filter(|a| matches!(a.get, Value::Object(_)))
                    .map(|a| DictHit::Getter(a.get))
            }
        })
    };
    match hit {
        None => Ok(None),
        Some(DictHit::Data(v)) => Ok(Some(v)),
        Some(DictHit::Getter(getter)) => {
            // Running the getter executes script and may collect: root
            // the receiver across the call (the `dict_get` precedent).
            let receiver = Value::Object(obj);
            let base = heap.protect(receiver);
            let r = call_function(heap, getter, receiver, &[]);
            heap.release_temp(base);
            Ok(match r? {
                Value::Undefined => None,
                v => Some(v),
            })
        }
    }
}

/// The `ToBoolean` reading of one boolean dictionary member (`false`
/// when absent or `undefined`, per the WebIDL `boolean` conversion).
fn dict_bool(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<bool, NativeError> {
    Ok(dict_lookup(heap, obj, name)?
        .map(|v| v.is_truthy())
        .unwrap_or(false))
}

/// A non-nullable `DOMString` member (default `""`): an absent or
/// `undefined` member reads as the empty string; any other value
/// stringifies per the WebIDL DOMString conversion (`null` →
/// `"null"` — no `LegacyNullToEmptyString` here, the
/// `read_toggle_init` precedent).
fn dict_string(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<String, NativeError> {
    match dict_lookup(heap, obj, name)? {
        Some(v) => arg_to_string(heap, v),
        None => Ok(String::new()),
    }
}

/// A nullable `DOMString?` member (default `null`): `null`, absent, and
/// `undefined` all read as `null`; any other value stringifies.
fn dict_string_or_null(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<Value, NativeError> {
    match dict_lookup(heap, obj, name)? {
        None | Some(Value::Null) | Some(Value::Undefined) => Ok(Value::Null),
        // Stringify into a local first, then allocate: `alloc_str` and
        // `arg_to_string` both take `&mut Heap`, so one expression
        // cannot hold both borrows.
        Some(v) => {
            let s = arg_to_string(heap, v)?;
            Ok(Value::Str(heap.alloc_str(&s).map_err(NativeError::from)?))
        }
    }
}

/// An `any`-typed / verbatim member (default `null`): the value is
/// stored as-is (an explicit `undefined` reads as the default `null`,
/// matching the `CustomEvent` island's `detail: undefined` → `null`
/// Chrome parity). Any JS value is accepted, none cloned.
fn dict_value_or_null(heap: &mut Heap, obj: Gc<Object>, name: &str) -> Result<Value, NativeError> {
    Ok(dict_lookup(heap, obj, name)?
        .filter(|v| !v.is_undefined())
        .unwrap_or(Value::Null))
}

/// WebIDL `unsigned long`: ECMAScript `ToUint32` (modulo 2^32, with
/// the sign fix-up; a non-finite number reads as 0). Mirrors
/// `to_u32_webidl` in `bindings.rs`, which is private — the exact
/// conversion `WheelEvent`'s `deltaMode` documents (`-1` survives as
/// `4294967295`).
fn to_u32_webidl(v: Value) -> Result<u32, NativeError> {
    let n = to_number(v)?;
    if !n.is_finite() {
        return Ok(0);
    }
    let m = n.trunc() % 4294967296.0;
    Ok((if m < 0.0 { m + 4294967296.0 } else { m }) as u32)
}

/// The prototype link for a construction: `new.target.prototype` when
/// it names an object (keeps `Reflect.construct` and subclasses
/// honest, the engine `Event` constructor's `ctor_proto` precedent),
/// else the installed class prototype `fallback`.
fn ctor_proto(heap: &Heap, fallback: Option<Gc<Object>>) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    fallback
}

/// The realm id baked onto the constructor at install: reached through
/// `new.target`, because a constructor call never has a receiver to
/// mine (the engine's `ctor_apis`/`URL_BASE_KEY` precedent). Fails
/// closed when `new.target` is absent (a plain call, no `new`) or
/// lacks the baked id (an unregistered subclass).
fn ctor_context(heap: &Heap, what: &str) -> Result<u32, NativeError> {
    let Some(Value::Object(ctor)) = crate::vm::active_new_target() else {
        return Err(err_type(format!(
            "{what}: constructor called without new.target"
        )));
    };
    match heap.get_property(ctor, Wtf8::from_str(CTX_KEY)) {
        Some(p) => match p.value {
            Value::Int(id) => Ok(id as u32),
            _ => Err(err_type(format!(
                "{what}: constructor called with invalid context"
            ))),
        },
        None => Err(err_type(format!(
            "{what}: constructor called without a context"
        ))),
    }
}

/// An `Object?` options argument, per WebIDL: absent, `undefined`, or
/// `null` all mean "empty dictionary"; any other non-object throws
/// `TypeError` (the rule `read_event_init` enforces for every init in
/// `bindings.rs`).
fn options_object(init: Option<Value>, what: &str) -> Result<Option<Gc<Object>>, NativeError> {
    match init {
        None | Some(Value::Undefined) | Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(Some(o)),
        Some(_) => Err(err_type(format!("{what}: init argument must be an object"))),
    }
}

/// The `EventInit` base + construction-time facts (the type string,
/// the three flags, the timestamp). The dictionary is read before the
/// instance allocates so the getter side effects it may run cannot see
/// a half-built object.
fn read_event_params(
    heap: &mut Heap,
    what: &'static str,
    args: &[Value],
) -> Result<EventParams, NativeError> {
    let ctx = ctor_context(heap, what)?;
    let etype = match args.first() {
        Some(v) if !v.is_undefined() => arg_to_string(heap, *v)?,
        _ => return Err(err_type(format!("{what}: type argument required"))),
    };
    let (bubbles, cancelable, composed) = match options_object(args.get(1).copied(), what)? {
        None => (false, false, false),
        Some(obj) => (
            dict_bool(heap, obj, "bubbles")?,
            dict_bool(heap, obj, "cancelable")?,
            dict_bool(heap, obj, "composed")?,
        ),
    };
    Ok(EventParams {
        ctx,
        etype,
        bubbles,
        cancelable,
        composed,
        // The same time-origin clock the engine's wrappers read
        // (`wrap_event`'s `time_origin`-elapsed); `0.0` when this realm
        // never registered web APIs (a bare heap, no clock to ask).
        time_stamp: web_apis_now_ms(ctx).unwrap_or(0.0),
    })
}

/// The `KeyboardEventInit` members (the options argument of the
/// keyboard constructor; `None` is the empty dictionary).
fn read_keyboard_init(heap: &mut Heap, init: Option<Value>) -> Result<KeyboardInit, NativeError> {
    let Some(obj) = options_object(init, "KeyboardEvent")? else {
        return Ok(KeyboardInit {
            key: String::new(),
            code: String::new(),
            location: 0,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
            repeat: false,
            is_composing: false,
            char_code: 0,
            key_code: 0,
            which: 0,
        });
    };
    // The flag closure borrows `heap` mutably one read at a time (the
    // `read_touch_event_init` ordering), so the string reads below
    // interleave safely.
    Ok(KeyboardInit {
        key: dict_string(heap, obj, "key")?,
        code: dict_string(heap, obj, "code")?,
        location: dict_lookup(heap, obj, "location")?
            .map(to_u32_webidl)
            .transpose()?
            .unwrap_or(0),
        ctrl: dict_bool(heap, obj, "ctrlKey")?,
        shift: dict_bool(heap, obj, "shiftKey")?,
        alt: dict_bool(heap, obj, "altKey")?,
        meta: dict_bool(heap, obj, "metaKey")?,
        repeat: dict_bool(heap, obj, "repeat")?,
        is_composing: dict_bool(heap, obj, "isComposing")?,
        // Legacy numbers: not in `KeyboardEventInit` (module docs);
        // Chrome honors them, so they are read for parity.
        char_code: dict_lookup(heap, obj, "charCode")?
            .map(to_u32_webidl)
            .transpose()?
            .unwrap_or(0),
        key_code: dict_lookup(heap, obj, "keyCode")?
            .map(to_u32_webidl)
            .transpose()?
            .unwrap_or(0),
        which: dict_lookup(heap, obj, "which")?
            .map(to_u32_webidl)
            .transpose()?
            .unwrap_or(0),
    })
}

/// The `FocusEventInit` members.
fn read_focus_init(heap: &mut Heap, init: Option<Value>) -> Result<FocusInit, NativeError> {
    let Some(obj) = options_object(init, "FocusEvent")? else {
        return Ok(FocusInit {
            related_target: Value::Null,
        });
    };
    Ok(FocusInit {
        related_target: dict_value_or_null(heap, obj, "relatedTarget")?,
    })
}

/// The `InputEventInit` members.
fn read_input_init(heap: &mut Heap, init: Option<Value>) -> Result<InputInit, NativeError> {
    let Some(obj) = options_object(init, "InputEvent")? else {
        return Ok(InputInit {
            data: Value::Null,
            data_transfer: Value::Null,
            input_type: String::new(),
            is_composing: false,
        });
    };
    Ok(InputInit {
        data: dict_string_or_null(heap, obj, "data")?,
        data_transfer: dict_value_or_null(heap, obj, "dataTransfer")?,
        input_type: dict_string(heap, obj, "inputType")?,
        is_composing: dict_bool(heap, obj, "isComposing")?,
    })
}

// ---------------------------------------------------------------------------
// Instance build
// ---------------------------------------------------------------------------

/// Build the `Event`-base body every instance shares: the prototype
/// link, hidden realm/flag storage, the `EventInit` data members, the
/// per-dispatch accessors, and the four methods. The class members
/// belong to the per-class builders (they differ per constructor).
fn build_event_instance(
    heap: &mut Heap,
    p: &EventParams,
    obj: Gc<Object>,
    proto: Option<Gc<Object>>,
) -> Result<(), NativeError> {
    // The prototype link first (the `wrap_event_with_proto` shape): a
    // subclass's `new.target.prototype` when it names an object, else
    // the installed class prototype, so `instanceof KeyboardEvent` (and
    // friends) hold for every construction path.
    if let Some(p) = proto {
        heap.set_prototype(obj, Value::Object(p));
    }
    // Hidden storage mirrors every wrapper's realm link and keeps all
    // mutable flag state inside the event object itself: no host
    // table to leak or tear down. There is deliberately **no**
    // `"\u{0}bowser:event"` handle here — no dispatch state is
    // registered for these objects (module docs, wiring note).
    def(heap, obj, CTX_KEY, Value::Int(p.ctx as i32))?;
    def_readonly(heap, obj, PREVENTED_KEY, Value::Bool(false))?;
    def_readonly(heap, obj, STOP_KEY, Value::Bool(false))?;
    let type_str = Value::Str(heap.alloc_str(&p.etype)?);
    def_readonly(heap, obj, "type", type_str)?;
    def_readonly(heap, obj, "bubbles", Value::Bool(p.bubbles))?;
    def_readonly(heap, obj, "cancelable", Value::Bool(p.cancelable))?;
    def_readonly(heap, obj, "composed", Value::Bool(p.composed))?;
    def_readonly(heap, obj, "timeStamp", Value::Float(p.time_stamp))?;
    def_accessor(
        heap,
        obj,
        "defaultPrevented",
        n_default_prevented_get,
        n_readonly_set,
    )?;
    def_accessor(heap, obj, "target", n_null_get, n_readonly_set)?;
    def_accessor(heap, obj, "currentTarget", n_null_get, n_readonly_set)?;
    def_accessor(heap, obj, "eventPhase", n_zero_get, n_readonly_set)?;
    def_accessor(heap, obj, "isTrusted", n_false_get, n_readonly_set)?;
    def_accessor(
        heap,
        obj,
        "cancelBubble",
        n_cancel_bubble_get,
        n_cancel_bubble_set,
    )?;
    def_accessor(
        heap,
        obj,
        "returnValue",
        n_return_value_get,
        n_return_value_set,
    )?;
    def_native(heap, obj, "preventDefault", n_prevent_default)?;
    def_native(heap, obj, "stopPropagation", n_stop_propagation)?;
    def_native(
        heap,
        obj,
        "stopImmediatePropagation",
        n_stop_immediate_propagation,
    )?;
    def_native(heap, obj, "composedPath", n_composed_path)?;
    Ok(())
}

/// The receiver as an object, or the shared invalid-receiver error.
fn this_object(this: Value, what: &str) -> Result<Gc<Object>, NativeError> {
    match this {
        Value::Object(o) => Ok(o),
        _ => Err(err_type(format!("{what}: invalid receiver"))),
    }
}

/// Read a readonly data property off the receiver.
fn own_bool(heap: &Heap, this: Value, name: &str, what: &str) -> Result<bool, NativeError> {
    let o = this_object(this, what)?;
    Ok(heap
        .get_property(o, Wtf8::from_str(name))
        .is_some_and(|p| p.value.is_truthy()))
}

/// Overwrite one of the hidden readonly flags: the internal
/// `define_property_str` path replaces regardless of attributes (it
/// is not a spec-checked page write), the same rewrite trick the
/// engine's own getters use (`def_readonly` + replace).
fn set_hidden_flag(
    heap: &mut Heap,
    this: Value,
    key: &str,
    v: bool,
    what: &str,
) -> Result<(), NativeError> {
    let o = this_object(this, what)?;
    heap.define_property_str(
        o,
        key,
        Property {
            writable: false,
            ..Property::data(Value::Bool(v))
        },
    )
    .map_err(NativeError::from)
}

/// `preventDefault()` (DOM §2.9): sets the canceled flag **only when
/// the event is cancelable** — otherwise a no-op and `defaultPrevented`
/// stays `false` (the spec gate the engine's own
/// `dom::Event::prevent_default` encodes). Returns `undefined`.
fn n_prevent_default(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    if own_bool(heap, this, "cancelable", "preventDefault")? {
        set_hidden_flag(heap, this, PREVENTED_KEY, true, "preventDefault")?;
    }
    Ok(Value::Undefined)
}

/// `stopPropagation()` (DOM §2.9): sets the stop flag. No dispatch
/// loop reads it (module docs), so the flag is observable only
/// through `cancelBubble`. Returns `undefined`.
fn n_stop_propagation(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    set_hidden_flag(heap, this, STOP_KEY, true, "stopPropagation")?;
    Ok(Value::Undefined)
}

/// `stopImmediatePropagation()` (DOM §2.9): per the spec this sets
/// *both* the stop and the immediate-stop flags. No dispatch loop
/// exists to distinguish them, so both methods set the one key the
/// spec's shared flag maps to (the `CustomEvent` island's shape).
fn n_stop_immediate_propagation(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    set_hidden_flag(heap, this, STOP_KEY, true, "stopImmediatePropagation")?;
    Ok(Value::Undefined)
}

/// `cancelBubble` getter (legacy alias): the stop flag.
fn n_cancel_bubble_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Ok(Value::Bool(own_bool(heap, this, STOP_KEY, "cancelBubble")?))
}

/// `cancelBubble` setter (legacy alias): setting `true` stops
/// propagation exactly like [`n_stop_propagation`]; any other value is
/// a no-op (DOM legacy semantics, matching the engine's setter).
fn n_cancel_bubble_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    if args.first().is_some_and(|v| v.is_truthy()) {
        set_hidden_flag(heap, this, STOP_KEY, true, "cancelBubble")?;
    }
    Ok(Value::Undefined)
}

/// `defaultPrevented` getter: the canceled flag.
fn n_default_prevented_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Ok(Value::Bool(own_bool(
        heap,
        this,
        PREVENTED_KEY,
        "defaultPrevented",
    )?))
}

/// `returnValue` getter (legacy): the inverse of the canceled flag.
fn n_return_value_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let prevented = own_bool(heap, this, PREVENTED_KEY, "returnValue")?;
    Ok(Value::Bool(!prevented))
}

/// `returnValue` setter (legacy): setting `false` cancels (subject to
/// cancelability, exactly like [`n_prevent_default`]); any other value
/// is a no-op. Matches the engine's `returnValue` setter semantics.
fn n_return_value_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    if args.first().is_some_and(|v| !v.is_truthy())
        && own_bool(heap, this, "cancelable", "returnValue")?
    {
        set_hidden_flag(heap, this, PREVENTED_KEY, true, "returnValue")?;
    }
    Ok(Value::Undefined)
}

/// `target`/`currentTarget`: `null` — these events are never
/// dispatched, so no dispatch ever sets them (the spec's off-dispatch
/// answer; permanently the honest answer here).
fn n_null_get(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Null)
}

/// `eventPhase`: `0` (`NONE`) — never dispatched.
fn n_zero_get(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Int(0))
}

/// `isTrusted`: `false` — script-created events are never trusted.
fn n_false_get(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Bool(false))
}

/// `composedPath()`: `[]` — no dispatch-time path exists (DOM's
/// off-dispatch answer). A dense array via [`Heap::new_dense_array`],
/// which links `Array.prototype` (the engine's own allocation path),
/// so `instanceof Array` holds; the dense store already reports
/// `length` 0.
fn n_composed_path(heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let arr = heap.new_dense_array().map_err(NativeError::from)?;
    Ok(Value::Object(arr))
}

/// The read-only no-op setter every accessor pairs with: assignments
/// to readonly attributes are silently ignored in sloppy mode and
/// throw in strict mode (the engine-wide `n_readonly_set`
/// convention; that native is private to `bindings.rs`, so this is the
/// module's twin).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// `KeyboardEvent.prototype.getModifierState(keyArg)` (UI Events
/// §5.5.6): the modifier state this event carries. The four flags
/// stored as the event's own readonly `ctrlKey`/`shiftKey`/`altKey`/
/// `metaKey` members answer for `"Control"`, `"Shift"`, `"Alt"`, and
/// `"Meta"`; every other key (`"AltGraph"`, `"CapsLock"`, `"Fn"`,
/// unknown strings, ...) reads as `false` — the same shape
/// `MouseEvent.prototype.getModifierState` has. An argument is
/// required (the shared native's `err_type` shape); a non-string
/// argument stringifies per the DOMString conversion, like the mouse
/// native.
fn n_get_modifier_state(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Some(arg) = args.first().copied() else {
        return Err(err_type("getModifierState: argument required"));
    };
    let key = arg_to_string(heap, arg)?;
    let flag = |name: &str| own_bool(heap, this, name, "getModifierState");
    Ok(Value::Bool(match key.as_str() {
        "Alt" => flag("altKey")?,
        "Control" => flag("ctrlKey")?,
        "Shift" => flag("shiftKey")?,
        "Meta" => flag("metaKey")?,
        _ => false,
    }))
}

// WIRING: the orchestrator should later extend the engine's dispatch
// (`event_of`/`dispatch_event_inner` in `bindings.rs`) to accept these
// objects as first-class events: recognize this module's hidden
// `PREVENTED_KEY`/`STOP_KEY` storage (keys shared with the
// `CustomEvent` island), deliver the *same* object to listeners
// instead of cloning `type`/`bubbles`/`cancelable` into a fresh
// wrapper, and surface `ctrlKey`/`code`/`relatedTarget`/`data`/... on
// the delivered wrapper (today `event_of`'s plain-object path clones
// only `type`/`bubbles`/`cancelable`/`key`/`state`, dropping the rest
// — see the module docs). Until that lands, events minted here are
// inert-but-dispatchable: the engine's existing plain-object dispatch
// path already clones them safely (keeping `type` and, for the
// keyboard family, `key`).

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// The global's own `Event.prototype`, when the engine's own `Event`
/// install put one there (resolved once at install): what every class
/// prototype here chains to, so `instanceof Event` holds without this
/// module owning a second `Event` identity.
fn global_event_proto(heap: &Heap, global: Gc<Object>) -> Option<Gc<Object>> {
    let ev = walk_proto_chain(heap, global, |o| {
        heap.get_property(o, Wtf8::from_str("Event"))
            .filter(|p| matches!(p.value, Value::Object(_)))
            .map(|p| p.value)
    })?;
    let Value::Object(ctor) = ev else {
        return None;
    };
    let p = heap.get_property(ctor, Wtf8::from_str("prototype"))?;
    match p.value {
        Value::Object(o) => Some(o),
        _ => None,
    }
}

/// A `u32` member as a JS number: `Value::Float` always. WebIDL
/// `unsigned long` values above `2^31` exceed the `i32` tag, and the
/// engine's `WheelEvent.prototype` getters likewise answer Floats
/// for `deltaMode`, so a `{location: -1}` round-trips as the exact
/// `4294967295` rather than a wrapped negative.
fn u32_prop(v: u32) -> Value {
    Value::Float(f64::from(v))
}

/// `new KeyboardEvent(type, init?)` (UI Events §5.5.1): the shared
/// instance body plus the `KeyboardEventInit` members as own readonly
/// data properties, linked to `KeyboardEvent.prototype` (or a
/// subclass prototype) — whose prototype is the global
/// `Event.prototype`, so `instanceof Event` holds.
fn n_keyboard_event_ctor(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let p = read_event_params(heap, "KeyboardEvent", args)?;
    let init = read_keyboard_init(heap, args.get(1).copied())?;
    let proto = ctor_proto(heap, None);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build_event_instance(heap, &p, obj, proto)?;
        let key_str = Value::Str(heap.alloc_str(&init.key)?);
        def_readonly(heap, obj, "key", key_str)?;
        let code_str = Value::Str(heap.alloc_str(&init.code)?);
        def_readonly(heap, obj, "code", code_str)?;
        def_readonly(heap, obj, "location", u32_prop(init.location))?;
        def_readonly(heap, obj, "ctrlKey", Value::Bool(init.ctrl))?;
        def_readonly(heap, obj, "shiftKey", Value::Bool(init.shift))?;
        def_readonly(heap, obj, "altKey", Value::Bool(init.alt))?;
        def_readonly(heap, obj, "metaKey", Value::Bool(init.meta))?;
        def_readonly(heap, obj, "repeat", Value::Bool(init.repeat))?;
        def_readonly(heap, obj, "isComposing", Value::Bool(init.is_composing))?;
        def_readonly(heap, obj, "charCode", u32_prop(init.char_code))?;
        def_readonly(heap, obj, "keyCode", u32_prop(init.key_code))?;
        def_readonly(heap, obj, "which", u32_prop(init.which))?;
        Ok(Value::Object(obj))
    })
}

/// `new FocusEvent(type, init?)` (UI Events §6.5.1): the shared
/// instance body plus `relatedTarget` as an own readonly data
/// property, linked to `FocusEvent.prototype`.
fn n_focus_event_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let p = read_event_params(heap, "FocusEvent", args)?;
    let init = read_focus_init(heap, args.get(1).copied())?;
    let proto = ctor_proto(heap, None);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build_event_instance(heap, &p, obj, proto)?;
        def_readonly(heap, obj, "relatedTarget", init.related_target)?;
        Ok(Value::Object(obj))
    })
}

/// `new InputEvent(type, init?)` (UI Events §7.5.2): the shared
/// instance body plus the `InputEventInit` members as own readonly
/// data properties, linked to `InputEvent.prototype`.
fn n_input_event_ctor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let p = read_event_params(heap, "InputEvent", args)?;
    let init = read_input_init(heap, args.get(1).copied())?;
    let proto = ctor_proto(heap, None);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build_event_instance(heap, &p, obj, proto)?;
        // `data` is `DOMString?`: the reader already answered `null`
        // or a string, so the value stores verbatim.
        def_readonly(heap, obj, "data", init.data)?;
        def_readonly(heap, obj, "dataTransfer", init.data_transfer)?;
        let ty = Value::Str(heap.alloc_str(&init.input_type)?);
        def_readonly(heap, obj, "inputType", ty)?;
        def_readonly(heap, obj, "isComposing", Value::Bool(init.is_composing))?;
        Ok(Value::Object(obj))
    })
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// Install one constructor cell: the native ctor object, the
/// `prototype` with its `constructor` link, the realm id, and the
/// global definition, returning the prototype handle. The
/// prototype's parent is `Event.prototype` (the three classes extend
/// it per UI Events). All under temporary roots (every alloc below
/// can collect); `Result<_, AllocError>` matches the
/// `install_event_classes` precedent (a define only fails on OOM).
fn install_one_ctor(
    heap: &mut Heap,
    global: Gc<Object>,
    name: &str,
    ctor_fn: NativeFn,
    event_proto: Option<Gc<Object>>,
    ctx: u32,
) -> Result<Gc<Object>, AllocError> {
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(ctor_fn)))?;
    // The class is a constructor (WebIDL `IsConstructor`), like every
    // event class `install_event_classes` defines.
    heap.mark_native_constructor(ctor_fn);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            // `Class.prototype`'s prototype is `Event.prototype` when
            // there is one to chain to (the engine's install always
            // ran first); a bare heap (no web-API install) leaves the
            // fresh object's default `Object.prototype` parent, which
            // is the WebIDL chain for a class prototype there.
            if let Some(p) = event_proto {
                heap.set_prototype(proto, Value::Object(p));
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            Ok(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx as i32)))?;
        heap.define_property_str(global, name, Property::data(Value::Object(ctor)))?;
        Ok(proto)
    })
}

/// Install the `KeyboardEvent`, `FocusEvent`, and `InputEvent`
/// constructors on `global`. The hidden realm id baked onto each
/// constructor ([`CTX_KEY`]) carries no host-side state in this
/// module — the id only feeds [`web_apis_now_ms`] so `timeStamp`
/// reads the realm's time-origin clock (the same domain the engine's
/// wrappers' `timeStamp` reads), plus the `new.target` realm
/// resolution the engine's own constructors use.
///
/// The argument trio (the heap, the global object, the context id)
/// matches the sibling island installer
/// (`bindings_event::install_event_ctors`); the engine's own
/// `install_event_classes` takes `gc_roots` additionally, but the
/// roots are private to `bindings.rs` and nothing here needs them —
/// the prototypes are reachable through the globals
/// (`KeyboardEvent.prototype`), so no stash is consulted.
// WIRING: the orchestrator calls this from `install_web_apis_inner`
// after `install_event_classes` (which owns `Event` and installs
// `Event.prototype`), alongside the other
// `crate::bindings_*::install_*` calls.
pub(crate) fn install_keyboard_events(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    // The global `Event.prototype` (none on a truly bare heap): the
    // chain every class prototype here links to.
    let event_proto = global_event_proto(heap, global);
    let kbd_proto = install_one_ctor(
        heap,
        global,
        "KeyboardEvent",
        n_keyboard_event_ctor,
        event_proto,
        ctx.0,
    )?;
    // `getModifierState` lives on `KeyboardEvent.prototype` — the one
    // method these classes carry (the members are own data
    // properties, so they need no accessors).
    def_native(heap, kbd_proto, "getModifierState", n_get_modifier_state)?;
    install_one_ctor(
        heap,
        global,
        "FocusEvent",
        n_focus_event_ctor,
        event_proto,
        ctx.0,
    )?;
    install_one_ctor(
        heap,
        global,
        "InputEvent",
        n_input_event_ctor,
        event_proto,
        ctx.0,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::remove_context;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A production-install fixture: the full web-API surface (so
    /// `Event` is the engine's dispatch-integrated one) on a parsed
    /// document. The `bindings_event` island's fixture: the document
    /// `Rc` stays alive (the registry stores only a weak handle), and
    /// the module's install is driven directly on the production
    /// heap because the orchestrator's wiring lives outside this
    /// module.
    struct Fx {
        vm: crate::vm::Vm,
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = crate::vm::Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(
            b"<html><head></head><body><div id=\"outer\"><div id=\"inner\"></div></div></body></html>",
        );
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install"),
        );
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object");
        };
        install_keyboard_events(vm.heap_mut(), g, ctx).expect("install keyboard events");
        Fx { vm, doc, ctx }
    }

    /// Eval and stringify, the `eval_log` pattern.
    fn log(fx: &mut Fx, src: &str) -> String {
        let v = fx.vm.eval(src).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn keyboard_event_defaults() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new KeyboardEvent('keydown'); \
             [e.type, e.key, e.code, e.location, \
              e.ctrlKey, e.shiftKey, e.altKey, e.metaKey, \
              e.repeat, e.isComposing, e.charCode, e.keyCode, e.which, \
              e.bubbles, e.cancelable].join(',');",
        );
        assert_eq!(
            s,
            "keydown,,,0,false,false,false,false,false,false,0,0,0,false,false"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn keyboard_event_dict_round_trip() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new KeyboardEvent('keydown', { \
                 key: 'a', code: 'KeyA', location: 1, \
                 ctrlKey: true, shiftKey: true, altKey: false, metaKey: false, \
                 repeat: true, isComposing: true, charCode: 97, keyCode: 65, which: 65, \
             }); \
             [e.type, e.key, e.code, e.location, e.ctrlKey, e.shiftKey, \
              e.altKey, e.metaKey, e.repeat, e.isComposing, e.charCode, e.keyCode, e.which].join(',');",
        );
        assert_eq!(
            s,
            "keydown,a,KeyA,1,true,true,false,false,true,true,97,65,65"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn keyboard_event_key_code_strings() {
        let mut fx = setup();
        // The special keys get URI-quoted values, per UI Events.
        let s = log(
            &mut fx,
            "var a = new KeyboardEvent('keydown', {key: 'Escape', code: 'Escape'}); \
             var b = new KeyboardEvent('keypress', {key: 'Mute', code: 'AudioVolumeMute'}); \
             [a.key, a.code, b.key, b.code, a.location].join(',');",
        );
        assert_eq!(s, "Escape,Escape,Mute,AudioVolumeMute,0");
        remove_context(fx.ctx);
    }

    #[test]
    fn keyboard_event_modifiers_and_get_modifier_state() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new KeyboardEvent('keydown', {ctrlKey: true, altKey: true}); \
             [e.getModifierState('Control'), e.getModifierState('Alt'), \
              e.getModifierState('Shift'), e.getModifierState('Meta'), \
              e.getModifierState('CapsLock'), e.getModifierState('Hyper'), \
              e.getModifierState(''), e.getModifierState('altk')].join(',');",
        );
        assert_eq!(s, "true,true,false,false,false,false,false,false");
        // Missing argument: TypeError, the shared native's shape.
        assert!(fx.vm.eval("e.getModifierState()").is_err());
        remove_context(fx.ctx);
    }

    #[test]
    fn keyboard_event_location_uint32_coercion() {
        let mut fx = setup();
        // WebIDL unsigned long: ToUint32. -1 -> 4294967295, NaN/Infinity
        // -> 0, and a float truncates. No 0..=3 range gate (module
        // docs: plain `unsigned long`).
        let s = log(
            &mut fx,
            "var a = new KeyboardEvent('keydown', {location: -1}); \
             var b = new KeyboardEvent('keydown', {location: NaN}); \
             var c = new KeyboardEvent('keydown', {location: Infinity}); \
             var d = new KeyboardEvent('keydown', {location: 2.9}); \
             [a.location, b.location, c.location, d.location].join(',');",
        );
        assert_eq!(s, "4294967295,0,0,2");
        remove_context(fx.ctx);
    }

    #[test]
    fn keyboard_event_legacy_numbers_uint32() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new KeyboardEvent('keypress', {charCode: -1, keyCode: -1, which: -1}); \
             [e.charCode, e.keyCode, e.which].join(',');",
        );
        assert_eq!(s, "4294967295,4294967295,4294967295");
        remove_context(fx.ctx);
    }

    #[test]
    fn focus_event_defaults_and_round_trip() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var a = new FocusEvent('blur'); \
             [a.type, a.relatedTarget === null, a.bubbles, a.cancelable].join(',');",
        );
        assert_eq!(s, "blur,true,false,false");
        // `relatedTarget` accepts any value (module docs) and
        // round-trips by identity.
        let s = log(
            &mut fx,
            "var btn = document.getElementById('inner'); \
             var b = new FocusEvent('focus', {relatedTarget: btn, bubbles: true}); \
             [b.relatedTarget === btn, b.bubbles, b.type].join(',');",
        );
        assert_eq!(s, "true,true,focus");
        // A non-wrapper value round-trips too (verbatim storage).
        let s = log(
            &mut fx,
            "var c = new FocusEvent('focusin', {relatedTarget: 42}); \
             [c.relatedTarget === 42, typeof c.relatedTarget].join(',');",
        );
        assert_eq!(s, "true,number");
        remove_context(fx.ctx);
    }

    #[test]
    fn input_event_defaults_and_round_trip() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new InputEvent('beforeinput'); \
             [e.type, e.data === null, e.dataTransfer === null, e.inputType, e.isComposing].join(',');",
        );
        assert_eq!(s, "beforeinput,true,true,,false");
        let s = log(
            &mut fx,
            "var e = new InputEvent('beforeinput', { \
                 data: 'abc', dataTransfer: {kind: 'dt'}, inputType: 'insertText', isComposing: true, \
             }); \
             [e.data, e.dataTransfer.kind, e.inputType, e.isComposing].join(',');",
        );
        assert_eq!(s, "abc,dt,insertText,true");
        // `data: null` and `data: undefined` both read as `null` (the
        // `DOMString?` conversion); a number stringifies.
        let s = log(
            &mut fx,
            "var a = new InputEvent('beforeinput', {data: null}); \
             var b = new InputEvent('beforeinput', {data: undefined}); \
             var c = new InputEvent('beforeinput', {data: 42}); \
             [a.data === null, b.data === null, c.data].join(',');",
        );
        assert_eq!(s, "true,true,42");
        remove_context(fx.ctx);
    }

    #[test]
    fn base_event_shape_shared() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var k = new KeyboardEvent('keydown', {bubbles: true, cancelable: true}); \
             var f = new FocusEvent('focus'); \
             var i = new InputEvent('input'); \
             [k.composed, k.defaultPrevented, k.target === null, k.currentTarget === null, \
              k.eventPhase, k.isTrusted, k.returnValue, k.cancelBubble, \
              k.composedPath().length, k.composedPath() instanceof Array, \
              f.composed, f.eventPhase, i.composed, i.eventPhase].join(',');",
        );
        assert_eq!(
            s,
            "false,false,true,true,0,false,true,false,0,true,false,0,false,0"
        );
        // `EventInit` honored for all three.
        let s = log(
            &mut fx,
            "var a = new KeyboardEvent('x', {bubbles: true, cancelable: true}); \
             var b = new FocusEvent('x', {bubbles: true}); \
             var c = new InputEvent('x', {composed: true}); \
             [a.bubbles, a.cancelable, b.bubbles, c.composed].join(',');",
        );
        assert_eq!(s, "true,true,true,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn event_methods_and_flags() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var a = new KeyboardEvent('keydown', {cancelable: true}); \
             var b = new KeyboardEvent('keydown'); \
             a.preventDefault(); b.preventDefault(); \
             var c = new KeyboardEvent('keydown'); \
             c.stopPropagation(); \
             var d = new KeyboardEvent('keydown'); \
             d.stopImmediatePropagation(); \
             [a.defaultPrevented, b.defaultPrevented, a.returnValue, \
              c.cancelBubble, d.cancelBubble].join(',');",
        );
        assert_eq!(s, "true,false,false,true,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn ctor_rejects_missing_new_and_type() {
        let mut fx = setup();
        for src in [
            "KeyboardEvent('x')",
            "FocusEvent('x')",
            "InputEvent('x')",
            "new KeyboardEvent()",
            "new KeyboardEvent(undefined)",
            "new FocusEvent()",
            "new InputEvent()",
        ] {
            let err = fx.vm.eval(src).unwrap_err().to_string();
            assert!(
                err.contains("TypeError"),
                "{src} threw {err}, want TypeError"
            );
        }
        remove_context(fx.ctx);
    }

    #[test]
    fn init_non_object_throws() {
        let mut fx = setup();
        for src in [
            "new KeyboardEvent('x', 42)",
            "new KeyboardEvent('x', 'bubbles')",
            "new KeyboardEvent('x', true)",
            "new FocusEvent('x', 42)",
            "new InputEvent('x', 42)",
        ] {
            let err = fx.vm.eval(src).unwrap_err().to_string();
            assert!(
                err.contains("TypeError"),
                "{src} threw {err}, want TypeError"
            );
        }
        // undefined/null/absent all mean the empty dictionary.
        fx.vm
            .eval(
                "new KeyboardEvent('x', undefined); new KeyboardEvent('x', null); \
                 new KeyboardEvent('x'); new FocusEvent('x', undefined); \
                 new InputEvent('x', undefined);",
            )
            .expect("empty dict forms");
        remove_context(fx.ctx);
    }

    #[test]
    fn prototype_chains_to_event_prototype() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "[new KeyboardEvent('x') instanceof KeyboardEvent, \
              new KeyboardEvent('x') instanceof Event, \
              Object.getPrototypeOf(KeyboardEvent.prototype) === Event.prototype, \
              new FocusEvent('x') instanceof FocusEvent, \
              new FocusEvent('x') instanceof Event, \
              Object.getPrototypeOf(FocusEvent.prototype) === Event.prototype, \
              new InputEvent('x') instanceof InputEvent, \
              new InputEvent('x') instanceof Event, \
              Object.getPrototypeOf(InputEvent.prototype) === Event.prototype, \
              KeyboardEvent.prototype.constructor === KeyboardEvent].join(',');",
        );
        assert_eq!(s, "true,true,true,true,true,true,true,true,true,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn subclass_and_reflect_construct_fail_closed() {
        let mut fx = setup();
        // No baked realm id on the subclass/new.target constructor: a
        // subclass cannot resolve a realm, so construction fails
        // closed (the engine's own ctor design, mirrored here).
        for src in [
            "class A extends KeyboardEvent {}; new A('x');",
            "function F() {}; Reflect.construct(FocusEvent, ['x'], F);",
            "function G() {}; Reflect.construct(InputEvent, ['x'], G);",
        ] {
            let err = fx.vm.eval(src).unwrap_err().to_string();
            assert!(err.contains("TypeError"), "{src} -> {err} (want TypeError)");
        }
        // The plain construction path is unaffected.
        assert!(fx.vm.eval("new FocusEvent('x').type").is_ok());
        remove_context(fx.ctx);
    }

    #[test]
    fn init_members_are_readonly() {
        let mut fx = setup();
        // The public members are non-writable: a sloppy assignment is
        // silently ignored (the engine-wide read-only convention never
        // throws; `n_readonly_set` is the twin).
        let s = log(
            &mut fx,
            "var k = new KeyboardEvent('keydown', {key: 'a', ctrlKey: true, location: 2}); \
             k.key = 'b'; k.ctrlKey = false; k.location = 0; k.type = 'nope'; \
             var f = new FocusEvent('focus'); \
             f.relatedTarget = null; \
             var i = new InputEvent('input', {data: 'x', inputType: 'insertText'}); \
             i.data = 'y'; i.inputType = 'insertLineBreak'; \
             [k.key, k.ctrlKey, k.location, k.type, \
              f.relatedTarget === null, i.data, i.inputType].join(',');",
        );
        assert_eq!(s, "a,true,2,keydown,true,x,insertText");
        remove_context(fx.ctx);
    }

    #[test]
    fn inherited_dict_members_and_getters_run() {
        let mut fx = setup();
        // Full `[[Get]]`: an inherited member counts, and an accessor
        // getter runs with the options object as receiver.
        let s = log(
            &mut fx,
            "globalThis.reads = 0; \
             var opts = {}; \
             Object.defineProperty(opts, 'key', {get: function() { reads++; return 'z'; }}); \
             var e = new KeyboardEvent('keydown', opts); \
             [e.key, reads].join(',');",
        );
        assert_eq!(s, "z,1");
        let s = log(
            &mut fx,
            "var base = {repeat: true}; \
             var o = Object.create(base); \
             var e = new KeyboardEvent('keydown', o); \
             [e.repeat].join(',');",
        );
        assert_eq!(s, "true");
        remove_context(fx.ctx);
    }

    #[test]
    fn dispatch_works_through_plain_object_path() {
        let mut fx = setup();
        // Inert-but-dispatchable: the engine's plain-object dispatch
        // path clones `type`/`bubbles`/`cancelable` (plus `key`, the
        // testdriver shape) into a fresh engine wrapper. Identity
        // differs and the other class members drop.
        let s = log(
            &mut fx,
            "var src = new KeyboardEvent('keydown', {bubbles: true, cancelable: true, key: 'a', code: 'KeyA'}); \
             globalThis.got = null; \
             document.getElementById('inner').addEventListener('keydown', function(ev) { \
                 got = [ev.type, ev.bubbles, ev.cancelable, ev === src, \
                        ev.key, typeof ev.code].join(','); \
             }); \
             document.getElementById('inner').dispatchEvent(src); got;",
        );
        assert_eq!(s, "keydown,true,true,false,a,undefined");
        remove_context(fx.ctx);
    }

    #[test]
    fn time_stamp_numeric() {
        let mut fx = setup();
        let v = fx
            .vm
            .eval("new FocusEvent('x').timeStamp")
            .expect("timeStamp");
        assert!(
            matches!(v, Value::Float(f) if f >= 0.0 && f.is_finite()),
            "timeStamp not a non-negative finite number: {v:?}"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn bare_heap_install_without_web_apis() {
        // A bare VM heap (no web-API install): the classes install
        // fine (no `Event.prototype` to chain to — the fallback chain
        // is the fresh prototype's default parent), and `timeStamp`
        // reads `0.0` (no realm clock to ask).
        let mut vm = crate::vm::Vm::new();
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object");
        };
        install_keyboard_events(vm.heap_mut(), g, ContextId(0)).expect("install");
        let v = vm
            .eval(
                "var e = new KeyboardEvent('keydown', {key: 'q'}); \
                 [e.key, e.location, e.timeStamp, e instanceof KeyboardEvent].join(',');",
            )
            .expect("eval");
        match v {
            Value::Str(s) => {
                assert_eq!(s.as_wtf8().to_string(), "q,0,0,true");
            }
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn str_formatting_of_members() {
        let mut fx = setup();
        // DOMString conversion: numbers stringify (42 → "42"),
        // `null` → "null" (no LegacyNullToEmptyString).
        let s = log(
            &mut fx,
            "var a = new KeyboardEvent('keydown', {key: 42, code: null}); \
             var b = new InputEvent('input', {inputType: null}); \
             [a.key, a.code, b.inputType === 'null', typeof b.inputType].join(',');",
        );
        assert_eq!(s, "42,null,true,string");
        remove_context(fx.ctx);
    }
}
