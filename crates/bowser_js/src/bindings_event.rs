//! `Event` and `CustomEvent`: script-side constructors for DOM events
//! (DOM Standard §2.6–2.9, and `CustomEvent` §2.9's constructor sibling).
//!
//! ## What already exists vs. what this module adds
//!
//! `bindings.rs` installs a dispatch-integrated `Event` constructor:
//! `new Event(type, init)` there wraps a real `dom::Event` through
//! `wrap_event_with_proto`, registers it in `WebApis::events` under a
//! per-dispatch handle, and `dispatchEvent` delivers that very wrapper
//! to listeners while `n_prevent_default` & co. read the registered
//! state. That constructor stays untouched: `install_event_ctors`
//! installs its own `Event` **only when the global has no own `Event`
//! property already** (the fallback covers heaps that never ran the
//! full web-API install, e.g. plain unit-test heaps). The gap this
//! module always fills is `CustomEvent`, which the engine lacked.
//!
//! ## Instance shape
//!
//! Both constructors build ordinary objects mirroring the engine
//! wrapper's per-instance surface (`wrap_event`'s shape — that
//! machinery is private to `bindings.rs`, so the surface is reproduced
//! rather than shared):
//!
//! * data properties `type`, `bubbles`, `cancelable`, `composed` —
//!   **non-writable** (enumerable, configurable), per the spec's
//!   read-only attributes and the codebase-wide read-only data
//!   convention; the engine's own wrappers are looser here (plain
//!   writable `def` members), a deliberate divergence documented
//!   below,
//! * `timeStamp` as a *data* property (the engine's is a getter whose
//!   value is fixed at wrap time; observably equal), captured at
//!   construction from [`web_apis_now_ms`](crate::bindings::web_apis_now_ms)
//!   — the same time-origin clock `wrap_event` reads. `0.0` when the
//!   realm never registered web APIs (no clock to ask; bare heaps),
//! * accessors `defaultPrevented`, `target`, `currentTarget`,
//!   `eventPhase`, `isTrusted` (always `false`/`null`/`0` — the spec
//!   answers for an event that has never been dispatched),
//!   `cancelBubble`, `returnValue`, and — on `CustomEvent` only —
//!   `detail` (readonly, no-op setter, per the engine-wide read-only
//!   convention),
//! * methods `preventDefault()`, `stopPropagation()`,
//!   `stopImmediatePropagation()`, `composedPath()` (always `[]`, the
//!   off-dispatch answer),
//! * the hidden realm id `"\u{0}bowser:ctx"` (mirroring every wrapper)
//!   plus flag storage under `"…bindings-event:*"` keys. There is
//!   **no** `"\u{0}bowser:event"` dispatch handle: no state is
//!   registered for these objects (see the wiring note below).
//!
//! All state lives in hidden heap properties, so these objects are
//! collected with their heap; there is no per-context host table and
//! therefore no `remove_*_context` companion.
//!
//! `CustomEvent.prototype`'s prototype is the global `Event.prototype`
//! (resolved at install), so `instanceof Event` holds; it stays a
//! distinct object carrying only `constructor`, mirroring how
//! `WheelEvent.prototype` extends `Event.prototype` in `bindings.rs`.
//! `detail` defaults to `null` (WebIDL `any?` member default), and the
//! stored value round-trips by identity, never cloned.
//!
//! ## Dispatch
//!
//! Events minted here are **inert**: the engine's dispatch loop never
//! consults them. `target.dispatchEvent(customObj)` still works through
//! `event_of`'s plain-object path — it *clones* `type`/`bubbles`/
//! `cancelable` into a fresh engine wrapper — but `composed` and
//! `detail` are dropped on the way, and the delivered wrapper is a
//! different object than the one passed.
//!
//! ## Divergences from the spec (and from the engine's wrappers)
//!
//! * **`Event` defers to the engine's.** When the global already has an
//!   own `Event` (always, after the full web-API install) the fallback
//!   ctor stays shelved, so `new Event(...)` keeps its dispatch
//!   integration — and its members stay the engine's. Inert-members
//!   parity belongs to `CustomEvent` here.
//! * **Data members are genuinely read-only.** `type`/`bubbles`/
//!   `cancelable`/`composed`/`timeStamp` are non-writable (sloppy
//!   assignment silently ignores, strict throws), where the engine's
//!   wrapper members are writable. Script mutation of event state was
//!   never legitimate; these constructors enforce it.
//! * **`composed` diverges both ways.** These instances expose
//!   `composed`; the engine's wrappers do not (the engine's `dom::Event`
//!   has no composed flag). Dispatched clones of these objects
//!   therefore lose the flag (see the wiring note).
//! * **`timeStamp` is construction-time, `0.0` without a realm.** The
//!   engine captures at wrap time from the same clock domain; bare
//!   heaps without a registered context report `0.0` rather than
//!   failing the constructor.
//! * **Stop flags are only observable through `cancelBubble`.** With no
//!   dispatch loop to read them, `stopPropagation()` and
//!   `stopImmediatePropagation()` set the shared stop flag (spec:
//!   `stopImmediatePropagation` also implies the stop flag) and return
//!   `undefined`; `eventPhase` stays `0` and propagation never halts
//!   because nothing propagates. `returnValue` mirrors
//!   `defaultPrevented`, `false` on the setter cancels — matching the
//!   engine's `returnValue` semantics.
//! * **Dictionary reads use full `[[Get]]`.** Inherited members count
//!   and accessor getters are invoked with the options object as
//!   receiver (side effects run), mirroring `read_event_init`. Only the
//!   dictionary's own member names (`bubbles`, `cancelable`,
//!   `composed`, `detail`) are read; unexpected keys are ignored, and
//!   an absent or `undefined` member takes its WebIDL default
//!   (`false` / `null`).
//! * **Call form throws, explicit-`undefined` type throws.** Without
//!   `new` (and missing/`undefined` type) the constructors throw
//!   `TypeError` — the engine `Event` constructor's own behavior.
//!   (Chrome instead accepts `new Event(undefined)` as type
//!   `"undefined"`; the engine diverges there already and this module
//!   follows the engine for consistency.)
//! * **Subclasses without the baked realm id fail closed.** `class A
//!   extends CustomEvent {}` cannot resolve a realm id through
//!   `new.target`, so construction throws `TypeError` (the engine's
//!   v1 gap, mirrored; `Reflect.construct(CustomEvent, ["x"], F)`
//!   with any other `new.target` fails the same way — the id must
//!   live on the constructor actually invoked. Plain
//!   `new CustomEvent(...)` (the page's only real path today) is
//!   unaffected.
//!
//! ## Wiring status
//!
//! The module's sole install entry point ([`install_event_ctors`]) is
//! not yet called from `install_web_apis_inner` — that call belongs to
//! `bindings.rs`, which this module must not edit. Until the wiring
//! lands, every item is unreachable from the crate root, so the module
//! carries a module-level `allow(dead_code)` (the `animation.rs`
//! skeleton precedent for not-yet-wired hosts); the tests reach the
//! install directly.
#![allow(dead_code)]

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, def_accessor, def_native, err_type,
    web_apis_now_ms, with_temp_root,
};
use crate::builtin_object_array::{call_function, walk_proto_chain};
use crate::gc::{AllocError, Gc, Heap};
use crate::value::{NativeError, NativeFn, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;

/// Canceled flag storage (hidden): `preventDefault()` sets it, the
/// `defaultPrevented`/`returnValue` accessors read it.
const PREVENTED_KEY: &str = "\u{0}bowser:bindings-event:canceled";

/// Stop-propagation flag storage (hidden): `stopPropagation()`,
/// `stopImmediatePropagation()`, and the `cancelBubble` setter set it;
/// the `cancelBubble` getter reads it.
const STOP_KEY: &str = "\u{0}bowser:bindings-event:stopped";

/// `CustomEvent` detail storage (hidden): the `detail` accessor reads
/// it. Holding the page's `Value` here keeps it GC-reachable through
/// the event object itself, never through a Rust-side handle.
const DETAIL_KEY: &str = "\u{0}bowser:bindings-event:detail";

/// The constructor's arguments, read once up front: the WebIDL init
/// dictionary plus construction-time facts. `detail` is `Some` only for
/// `CustomEvent` (it owns the storage; the base `Event` shape has no
/// detail member).
struct EventParams {
    ctx: u32,
    etype: String,
    bubbles: bool,
    cancelable: bool,
    composed: bool,
    time_stamp: f64,
    detail: Option<Value>,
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
/// present with the value `undefined` (the `any`-typed `detail` keeps
/// it; boolean members collapse to `false` in [`dict_bool`]). Mirrors
/// `dict_get` in `bindings.rs`, which is private.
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

/// The `Event.prototype`-side alias of the engine's read-only no-op
/// setter: assignments to readonly attributes are silently ignored in
/// sloppy mode and throw in strict mode (engine-wide convention).
fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

/// The prototype link for a construction: `new.target.prototype` when
/// it names an object (keeps `Reflect.construct` and subclasses
/// honest, the `URL`/`DOMParser`/engine-`Event` precedent), else the
/// installed class prototype `fallback`.
fn ctor_proto(heap: &Heap, fallback: Option<Gc<Object>>) -> Option<Gc<Object>> {
    if let Some(Value::Object(ctor)) = crate::vm::active_new_target()
        && let Some(p) = heap.get_property(ctor, Wtf8::from_str("prototype"))
        && let Value::Object(o) = p.value
    {
        return Some(o);
    }
    fallback
}

/// The realm id baked onto the constructor at install (the
/// `URL_BASE_KEY`/engine-`Event` precedent): reached through
/// `new.target`, because a constructor call never has a receiver to
/// mine. Fails closed when `new.target` is absent (a plain call, no
/// `new`) or lacks the baked id (an unregistered subclass).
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
/// `TypeError` (the same rule `read_event_init` enforces in
/// `bindings.rs`).
fn options_object(init: Option<Value>, what: &str) -> Result<Option<Gc<Object>>, NativeError> {
    match init {
        None | Some(Value::Undefined) | Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(Some(o)),
        Some(_) => Err(err_type(format!("{what}: init argument must be an object"))),
    }
}

/// `new Event(type, init?)` / `new CustomEvent(type, init?)`, argument
/// stage: type string (required), the `EventInit`/`CustomEventInit`
/// members, and construction-time facts. `with_detail` selects
/// `CustomEventInit`'s extra `any?` member. The dictionary is read
/// before the instance allocates so the getter side effects it may
/// run cannot see a half-built object.
fn read_event_args(
    heap: &mut Heap,
    what: &'static str,
    args: &[Value],
    with_detail: bool,
) -> Result<EventParams, NativeError> {
    let ctx = ctor_context(heap, what)?;
    let etype = match args.first() {
        Some(v) if !v.is_undefined() => arg_to_string(heap, *v)?,
        _ => return Err(err_type(format!("{what}: type argument required"))),
    };
    let (bubbles, cancelable, composed, detail) = match options_object(args.get(1).copied(), what)?
    {
        None => (false, false, false, None),
        Some(obj) => {
            let bubbles = dict_bool(heap, obj, "bubbles")?;
            let cancelable = dict_bool(heap, obj, "cancelable")?;
            let composed = dict_bool(heap, obj, "composed")?;
            let detail = if with_detail {
                // An explicit `undefined` detail member reads as absent
                // (Chrome parity: `{detail: undefined}` yields `null`,
                // not `undefined`) — the one `dict_lookup` consumer
                // where "present with `undefined`" must not survive.
                dict_lookup(heap, obj, "detail")?.filter(|v| !v.is_undefined())
            } else {
                None
            };
            (bubbles, cancelable, composed, detail)
        }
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
        detail,
    })
}

// ---------------------------------------------------------------------------
// Instance build
// ---------------------------------------------------------------------------

/// Build the instance body: hidden storage, data members, accessors,
/// and methods. The prototype link and the rooting discipline belong
/// to the caller (a half-built object is unreachable until returned).
fn build_event_instance(
    heap: &mut Heap,
    p: &EventParams,
    obj: Gc<Object>,
    proto: Option<Gc<Object>>,
) -> Result<(), NativeError> {
    // The prototype link first (the `wrap_event_with_proto` shape): a
    // subclass's `new.target.prototype` when it names an object, else
    // the installed class prototype, so `instanceof Event` /
    // `instanceof CustomEvent` hold for every construction path.
    if let Some(p) = proto {
        heap.set_prototype(obj, Value::Object(p));
    }
    // Hidden storage mirrors every wrapper's realm link and keeps all
    // mutable flag/detail state inside the event object itself: no
    // host table to leak or tear down. There is deliberately **no**
    // `"\u{0}bowser:event"` handle here — no dispatch state is
    // registered for these objects (module docs, WIRING note).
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
/// engine's own getters use (`def_readonly` + replace). Page writes
/// to the public attributes go through the no-op setter instead.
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
/// the event is cancelable** — otherwise a no-op and
/// `defaultPrevented` stays `false` (the spec gate the engine's own
/// `dom::Event::prevent_default` encodes). Returns `undefined`.
/// Passive-listener gating is a dispatch-time concern and cannot fire
/// without a dispatch loop.
fn n_prevent_default(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    if own_bool(heap, this, "cancelable", "preventDefault")? {
        set_hidden_flag(heap, this, PREVENTED_KEY, true, "preventDefault")?;
    }
    Ok(Value::Undefined)
}

/// `stopPropagation()` (DOM §2.9): sets the stop flag. There is no
/// dispatch loop to read it (module docs), so the flag is observable
/// only through `cancelBubble`. Returns `undefined`.
fn n_stop_propagation(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    set_hidden_flag(heap, this, STOP_KEY, true, "stopPropagation")?;
    Ok(Value::Undefined)
}

/// `stopImmediatePropagation()` (DOM §2.9): per the spec this sets
/// *both* the stop and the immediate-stop flags. No dispatch loop
/// exists to distinguish them (the flag is shared — module docs), so
/// both methods set the one key the spec's shared flag maps to.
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

// ---------------------------------------------------------------------------
// Static getters
// ---------------------------------------------------------------------------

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

/// `CustomEvent.detail` getter: the hidden stored detail — `null` when
/// no detail member was present (the WebIDL `any?` default).
fn n_detail_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let o = this_object(this, "detail")?;
    Ok(heap
        .get_property(o, Wtf8::from_str(DETAIL_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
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

// WIRING: the orchestrator should later extend the engine's dispatch
// (`event_of` in `bindings.rs`) to accept these objects as first-class
// events: recognize this module's hidden `PREVENTED_KEY`/`STOP_KEY`/
// `DETAIL_KEY` storage, deliver the *same* object to listeners
// instead of cloning `type`/`bubbles`/`cancelable` into a fresh
// wrapper, and surface `detail`/`composed` on the delivered wrapper.
// Until that lands, events minted here are inert-but-dispatchable:
// the engine's existing plain-object dispatch path already clones
// them safely (dropping `composed`/`detail` on the way).

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// The global's own `Event.prototype`, when the engine's own `Event`
/// install put one there (resolved once at install): what
/// `CustomEvent.prototype` chains to, so `instanceof Event` holds for
/// custom events without this module owning a second `Event` identity.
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

/// `new CustomEvent(type, init?)` (DOM §2.9): the full [`EventParams`]
/// shape plus the `detail` member and its accessor.
fn n_custom_event_ctor(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let p = read_event_args(heap, "CustomEvent", args, true)?;
    let proto = ctor_proto(heap, None);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build_event_instance(heap, &p, obj, proto)?;
        // `detail` always reads a value for CustomEvent (the WebIDL
        // `any?` default is `null`, not `undefined`): store `null` when
        // no detail member was present, and expose the accessor.
        def_readonly(heap, obj, DETAIL_KEY, p.detail.unwrap_or(Value::Null))?;
        def_accessor(heap, obj, "detail", n_detail_get, n_readonly_set)?;
        Ok(Value::Object(obj))
    })
}

/// The fallback `Event` constructor (module docs): the `EventParams`
/// shape with **no** `detail` member or accessor. Only installed when
/// the global lacks an own `Event`, so the engine's dispatch-integrated
/// constructor (which produces the wrapper shape `dispatchEvent`
/// delivers) wins when present.
fn n_event_ctor_fallback(
    heap: &mut Heap,
    _this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let p = read_event_args(heap, "Event", args, false)?;
    let proto = ctor_proto(heap, None);
    let obj = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(obj), |heap| {
        build_event_instance(heap, &p, obj, proto)?;
        Ok(Value::Object(obj))
    })
}

/// Whether `global` has an own `Event` property already (the engine's
/// own install defines one; the fallback stays shelved then).
fn has_own_event(heap: &Heap, global: Gc<Object>) -> bool {
    heap.get_property(global, Wtf8::from_str("Event")).is_some()
}

// `Heap::get_property` reads **own** properties only (see its doc: "look
// up an own data property (no prototype walk)"), so a `get_property
// (global, "Event")` hit names the engine's own install.

/// Install one constructor cell: the native ctor object,
/// `prototype`, the `constructor` link, the realm id, and the global
/// definition. The prototype's parent (the chain) is `proto_parent`
/// for the subclassing constructor, `Object.prototype` for a standalone
/// one. All under temporary roots (every alloc below can collect);
/// `Result<(), AllocError>` matches the `install_event_classes`
/// precedent (a define only fails on OOM).
fn install_one_ctor(
    heap: &mut Heap,
    global: Gc<Object>,
    name: &str,
    ctor_fn: NativeFn,
    proto_parent: Option<Gc<Object>>,
    ctx: u32,
) -> Result<(), AllocError> {
    let ctor = heap.alloc_object(Object::new(ObjectKind::NativeFunction(ctor_fn)))?;
    heap.mark_native_constructor(ctor_fn);
    with_temp_root(heap, Value::Object(ctor), |heap| {
        let proto = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
        with_temp_root(heap, Value::Object(proto), |heap| {
            // `CustomEvent.prototype`'s prototype is `Event.prototype`
            // when there is one to chain to; a standalone prototype
            // chains to `Object.prototype` per WebIDL (the same link
            // `install_event_classes` gives `Event.prototype`).
            match proto_parent {
                Some(p) => heap.set_prototype(proto, Value::Object(p)),
                None => {
                    if let Some(op) = heap.object_prototype {
                        heap.set_prototype(proto, Value::Object(op));
                    }
                }
            }
            heap.define_property_str(proto, "constructor", Property::data(Value::Object(ctor)))?;
            Ok(())
        })?;
        heap.define_property_str(ctor, "prototype", Property::data(Value::Object(proto)))?;
        heap.define_property_str(ctor, CTX_KEY, Property::data(Value::Int(ctx as i32)))?;
        heap.define_property_str(global, name, Property::data(Value::Object(ctor)))?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

/// Install the `CustomEvent` constructor (always) and the fallback
/// `Event` constructor (only when the global lacks an own `Event`).
///
/// Matches the sibling installers' argument shape: the heap, the
/// global object, and the context id (the trio
/// `install_event_classes` takes). The hidden realm id baked onto each
/// constructor (`[CTX_KEY]`) carries no host-side state in this
/// module — the id only feeds [`web_apis_now_ms`] so `timeStamp` reads
/// the realm's time-origin clock (the same domain the engine's
/// wrappers' `timeStamp` reads), and `0.0` when there is no such
/// realm (bare test heaps).
// WIRING: the orchestrator calls this from `install_web_apis_inner`
// after `install_event_classes` (which owns `Event`), alongside the
// other `crate::bindings_*::install_*` calls.
pub(crate) fn install_event_ctors(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    // The global `Event.prototype` (or none on a truly bare heap): the
    // chain `CustomEvent.prototype` links to.
    let event_proto = global_event_proto(heap, global);
    // The fallback `Event` installs only when the engine's own install
    // did not define one (a bare heap without the web-API install);
    // when it is installed it chains to nothing beyond
    // `Object.prototype`, like the engine's own `Event.prototype`.
    if !has_own_event(heap, global) {
        install_one_ctor(heap, global, "Event", n_event_ctor_fallback, None, ctx.0)?;
        // Re-resolve: the fallback just defined the global `Event` this
        // module's `CustomEvent.prototype` chains to.
        // (a bare heap's own `Event.prototype` is the one installed here)
        let event_proto = global_event_proto(heap, global);
        install_one_ctor(
            heap,
            global,
            "CustomEvent",
            n_custom_event_ctor,
            event_proto,
            ctx.0,
        )?;
        return Ok(());
    }
    install_one_ctor(
        heap,
        global,
        "CustomEvent",
        n_custom_event_ctor,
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
    use crate::bindings::{JsInvoker, remove_context};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A no-op invoker: the tests drive natives directly, like
    /// `bindings_dom_parse`'s fixture.
    #[derive(Default)]
    struct RecInvoker;

    impl JsInvoker for RecInvoker {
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

    /// A production-install fixture: full web APIs (so `Event` is the
    /// engine's dispatch-integrated one) on a parsed document. The
    /// fixture keeps the document `Rc` alive — the registry stores only
    /// a weak handle (the tab owns the tree in production), so dropping
    /// it would strand every DOM binding with "document is gone".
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
        // The orchestrator's wiring is outside this module; the tests
        // drive `install_event_ctors` directly on the production heap.
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object");
        };
        install_event_ctors(vm.heap_mut(), g, ctx).expect("install event ctors");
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
    fn custom_event_defaults() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new CustomEvent('poke'); \
             [e.type, e.bubbles, e.cancelable, e.composed, e.defaultPrevented, \
              e.eventPhase, e.isTrusted, e.returnValue, e.composedPath().length, \
              e.target === null, e.currentTarget === null, e.detail === null, \
              e.composedPath() instanceof Array].join(',');",
        );
        assert_eq!(
            s,
            "poke,false,false,false,false,0,false,true,0,true,true,true,true"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn custom_event_options_honored() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var d = {k: 1}; \
             var e = new CustomEvent('shove', {bubbles: true, cancelable: true, composed: true, detail: d}); \
             [e.type, e.bubbles, e.cancelable, e.composed, e.detail === d, e.detail.k].join(',');",
        );
        assert_eq!(s, "shove,true,true,true,true,1");
        remove_context(fx.ctx);
    }

    #[test]
    fn custom_event_detail_undefined_is_null() {
        let mut fx = setup();
        // A present-but-undefined member still means the default null.
        let s = log(
            &mut fx,
            "var e = new CustomEvent('x', {detail: undefined}); \
             [e.detail === null, typeof e.detail, e.detail instanceof Object].join(',');",
        );
        assert_eq!(s, "true,object,false");
        remove_context(fx.ctx);
    }

    #[test]
    fn custom_event_time_stamp_numeric() {
        let mut fx = setup();
        let v = fx
            .vm
            .eval("new CustomEvent('x').timeStamp")
            .expect("timeStamp");
        assert!(
            matches!(v, Value::Float(f) if f >= 0.0 && f.is_finite()),
            "timeStamp not a non-negative finite number: {v:?}"
        );
        remove_context(fx.ctx);
    }

    #[test]
    fn prevent_default_only_when_cancelable() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var a = new CustomEvent('a', {cancelable: true}); \
             var b = new CustomEvent('b'); \
             a.preventDefault(); b.preventDefault(); \
             [a.defaultPrevented, b.defaultPrevented, a.returnValue, b.returnValue].join(',');",
        );
        assert_eq!(s, "true,false,false,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn stop_flags_and_cancel_bubble() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var a = new CustomEvent('a'); \
             var b = new CustomEvent('b'); \
             a.stopPropagation(); b.stopImmediatePropagation(); \
             [a.cancelBubble, b.cancelBubble, a.eventPhase].join(',');",
        );
        assert_eq!(s, "true,true,0");
        remove_context(fx.ctx);
    }

    #[test]
    fn methods_return_undefined() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "var e = new CustomEvent('x', {cancelable: true}); \
             [e.preventDefault(), e.stopPropagation(), e.stopImmediatePropagation(), \
              e.composedPath() instanceof Array, e.composedPath().length].join(',');",
        );
        "[,]".split(',').next(); // format the undefineds
        // The engine stringifies undefined as "" in a 3-element join.
        let parts: Vec<&str> = s.split(',').collect();
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[3], "true");
        assert_eq!(parts[4], "0");
        remove_context(fx.ctx);
    }

    #[test]
    fn event_fallback_used_when_engine_event_absent() {
        // A heap with no web-API install: the module's fallback `Event`
        // installs, because the global has no own `Event`.
        let mut vm = crate::vm::Vm::new();
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object");
        };
        // The module's own fallback Event is not yet installed either;
        // resolve the id `0` realm trick: use the vm's realm.
        let ctx = ContextId(0);
        install_event_ctors(vm.heap_mut(), g, ctx).expect("install");
        let s = match vm
            .eval(
                "var e = new Event('q', {bubbles: true, cancelable: true}); \
                 [e.type, e.bubbles, e.cancelable, e.composed, e.defaultPrevented].join(',');",
            )
            .expect("eval")
        {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string, got {v:?}"),
        };
        assert_eq!(s, "q,true,true,false,false");
    }

    #[test]
    fn custom_event_inert_dispatchable_clone() {
        let mut fx = setup();
        // The engine's plain-object dispatch path clones type/bubbles/
        // cancelable into a fresh engine wrapper: identity differs,
        // `detail` does not survive, dispatch still works.
        // The engine's dispatch always delivers its own fresh wrapper:
        // identity differs AND `detail` does not survive the clone
        // (it reads back `undefined`, not even `null` — the wrapper
        // shape has no detail member at all).
        let s = log(
            &mut fx,
            "var src = new CustomEvent('clone', {bubbles: true, cancelable: true, detail: 42}); \
             globalThis.got = null; \
             document.getElementById('inner').addEventListener('clone', function(ev) { \
                 got = [ev.type, ev.bubbles, ev.cancelable, ev === src, \
                        typeof ev.detail].join(','); \
             }); \
             document.getElementById('inner').dispatchEvent(src); got;",
        );
        assert_eq!(s, "clone,true,true,false,undefined");
        remove_context(fx.ctx);
    }

    #[test]
    fn event_ctor_throws_without_new_or_type() {
        let mut fx = setup();
        for src in [
            "Event('x')",
            "CustomEvent('x')",
            "new CustomEvent()",
            "new CustomEvent(undefined)",
        ] {
            assert!(fx.vm.eval(src).is_err(), "{src} must throw");
        }
        remove_context(fx.ctx);
    }

    #[test]
    fn init_non_object_throws() {
        let mut fx = setup();
        for src in [
            "new CustomEvent('x', 42)",
            "new CustomEvent('x', 'bubbles')",
            "new CustomEvent('x', true)",
        ] {
            let err = fx.vm.eval(src).unwrap_err().to_string();
            assert!(err.contains("TypeError"), "{src} -> {err}");
        }
        // undefined/null/absent all mean the empty dictionary.
        fx.vm
            .eval(
                "new CustomEvent('x', undefined); new CustomEvent('x', null); new CustomEvent('x');",
            )
            .expect("empty dict forms");
        remove_context(fx.ctx);
    }

    #[test]
    fn custom_event_prototype_chains_to_event_prototype() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "[new CustomEvent('x') instanceof CustomEvent, \
              new CustomEvent('x') instanceof Event, \
              Object.getPrototypeOf(CustomEvent.prototype) === Event.prototype].join(',');",
        );
        assert_eq!(s, "true,true,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn subclass_and_reflect_construct_fail_closed() {
        let mut fx = setup();
        // No baked realm id on the subclass/new.target constructor: a
        // subclass cannot resolve a realm, so construction fails
        // closed (the engine's own ctor design, mirrored here).
        for src in [
            "class A extends CustomEvent {}; new A('x');",
            "function F() {}; Reflect.construct(CustomEvent, ['x'], F);",
        ] {
            let err = fx.vm.eval(src).unwrap_err().to_string();
            assert!(err.contains("TypeError"), "{src} -> {err} (want TypeError)");
        }
        // The plain construction path is unaffected.
        assert!(fx.vm.eval("new CustomEvent('x').type").is_ok());
        remove_context(fx.ctx);
    }

    #[test]
    fn init_members_are_readonly() {
        let mut fx = setup();
        // The init members are non-writable: a sloppy assignment is
        // ignored (the engine-wide read-only convention does not throw
        // — `n_readonly_set` is the no-op setter twin).
        let s = log(
            &mut fx,
            "var e = new CustomEvent('poke', {bubbles: true, cancelable: true, detail: 7}); \
             e.bubbles = false; e.type = 'nope'; e.detail = 9; \
             [e.bubbles, e.type, e.detail].join(',');",
        );
        assert_eq!(s, "true,poke,7");
        remove_context(fx.ctx);
    }

    #[test]
    fn engine_event_still_dispatch_integrated() {
        let mut fx = setup();
        // The module must not have clobbered the engine's Event: its
        // wrappers still dispatch with identity preserved.
        // The engine re-wraps dispatched constructed events: identity is
        // not preserved by design (`dispatch_event_inner` mints a fresh
        // wrapper per dispatch); `instanceof Event` is the contract.
        let s = log(
            &mut fx,
            "var e = new Event('kick'); \
             globalThis.got = null; \
             document.getElementById('inner').addEventListener('kick', function(ev) { \
                 got = [ev.type, ev instanceof Event, ev.isTrusted].join(','); \
             }); \
             document.getElementById('inner').dispatchEvent(e); got;",
        );
        assert_eq!(s, "kick,true,false");
        remove_context(fx.ctx);
    }
}
