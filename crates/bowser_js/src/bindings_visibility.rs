//! `document.visibilityState`, `document.hidden`, `document.hasFocus()` and
//! `visibilitychange`.
//!
//! Visibility is a host-owned fact: the engine never guesses it. The embedder
//! installs the flag through [`install_visibility`] and reports changes via
//! [`dispatch_visibility_change`]; this mirrors the `matchMedia` viewport
//! bridge already used by `bowser_app`.
//!
//! # Wiring
//!
//! `bindings.rs` calls `install_visibility` in `install_web_apis_inner` after
//! the document wrapper exists and `remove_visibility_context` in
//! `remove_context`. The app calls [`dispatch_visibility_change`] through a
//! `Vm` method when the window is hidden, shown, focused or blurred.

//! # V1 boundaries
//!
//! `document.hasFocus()` reports a host-supplied flag that starts `true`;
//! no embedder blur/focus bridge exists yet. The `visibilitychange` event
//! object is a plain object with the spec's fields, not an `Event` instance
//! from the engine's wrapper cache. `onvisibilitychange` accepts any object
//! (WebIDL would require a callable), matching the v1 handler model used by
//! the surrounding islands. None of these affect the visibility transition
//! semantics: the new flag is installed before listeners run, and repeated
//! reports of the same state fire nothing.

use crate::bindings::{ApiError, ContextId, def_accessor, def_native};
use crate::builtin_object_array::{call_function, walk_proto_chain};
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use std::cell::RefCell;
use std::collections::HashMap;

const VIS_HOLDER_KEY: &str = "\u{0}bowser:visibility:holder";
const VIS_HIDDEN_KEY: &str = "\u{0}bowser:visibility:hidden";
const VIS_FOCUS_KEY: &str = "\u{0}bowser:visibility:focus";
const VIS_ONVC_KEY: &str = "\u{0}bowser:visibility:onvc";
/// Canonical `document.dispatchEvent`, captured at install so a page cannot
/// divert the event by overwriting the method.
const VIS_DISPATCH_KEY: &str = "\u{0}bowser:visibility:dispatch";
/// Hidden global hook: `Vm::set_document_visibility` calls this from an
/// `eval` so page bytecode listeners run with the active interpreter.
pub(crate) const VIS_FIRE_KEY: &str = "\u{0}bowser:fireVisibility";

#[derive(Clone, Copy, Debug)]
struct VisibilityHost {
    global: Gc<Object>,
    hidden: bool,
}

thread_local! {
    static HOSTS: RefCell<HashMap<u32, VisibilityHost>> = RefCell::new(HashMap::new());
}

fn with_host<T>(ctx: ContextId, f: impl FnOnce(&VisibilityHost) -> T) -> Option<T> {
    HOSTS.with(|h| h.borrow().get(&ctx.0).map(f))
}

fn ctx_of(heap: &Heap, this: Value) -> Option<ContextId> {
    let Value::Object(o) = this else {
        return None;
    };
    heap.get_property(o, Wtf8::from_str(crate::bindings::CTX_KEY))
        .and_then(|p| {
            if let Value::Int(id) = p.value {
                Some(ContextId(id as u32))
            } else {
                None
            }
        })
}

fn hidden_of(heap: &Heap, this: Value) -> bool {
    ctx_of(heap, this)
        .and_then(|ctx| with_host(ctx, |h| h.hidden))
        .unwrap_or(false)
}

fn focus_of(heap: &Heap, this: Value) -> bool {
    let Some(ctx) = ctx_of(heap, this) else {
        return false;
    };
    with_host(ctx, |h| {
        match heap.get_property(h.global, Wtf8::from_str(VIS_FOCUS_KEY)) {
            Some(p) => p.value.is_truthy(),
            None => true,
        }
    })
    .unwrap_or(false)
}

fn n_visibility_state(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let s = if hidden_of(heap, this) {
        "hidden"
    } else {
        "visible"
    };
    Ok(Value::Str(heap.alloc_str(s)?))
}

fn n_hidden_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Bool(hidden_of(heap, this)))
}

fn n_readonly_set(_heap: &mut Heap, _this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Undefined)
}

fn n_has_focus(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    Ok(Value::Bool(focus_of(heap, this)))
}

fn n_onvc_get(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Err(NativeError::TypeError("Illegal invocation".to_owned()));
    };
    Ok(heap
        .get_property(doc, Wtf8::from_str(VIS_ONVC_KEY))
        .map(|p| p.value)
        .unwrap_or(Value::Null))
}

fn n_onvc_set(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(doc) = this else {
        return Err(NativeError::TypeError("Illegal invocation".to_owned()));
    };
    let v = match args.first().copied() {
        Some(v @ (Value::Object(_) | Value::Undefined | Value::Null)) => v,
        _ => Value::Null,
    };
    heap.define_property_str(doc, VIS_ONVC_KEY, Property::data(v))?;
    Ok(Value::Undefined)
}

/// Install the visibility surface on the document wrapper.
pub fn install_visibility(
    heap: &mut Heap,
    global: Gc<Object>,
    ctx: ContextId,
) -> Result<(), ApiError> {
    let doc = match heap.get_property(global, Wtf8::from_str("document")) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Ok(()),
        },
        None => return Ok(()),
    };
    let holder = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // `dispatchEvent` lives on the shared node prototype, not as an own
    // property of the document wrapper; `get_property` is own-scope only.
    let dispatch = walk_proto_chain(heap, doc, |o| {
        heap.get_property(o, Wtf8::from_str("dispatchEvent"))
            .map(|p| p.value)
    })
    .unwrap_or(Value::Undefined);
    heap.define_property_str(holder, VIS_DISPATCH_KEY, Property::data(dispatch))?;
    heap.define_property_str(
        global,
        VIS_HOLDER_KEY,
        Property::data(Value::Object(holder)),
    )?;
    // The embedder rewrites these flags on every visibility/focus change, so
    // they must be writable (and configurable for context teardown).
    heap.define_property_str(
        global,
        VIS_HIDDEN_KEY,
        Property {
            value: Value::Bool(false),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    heap.define_property_str(
        global,
        VIS_FOCUS_KEY,
        Property {
            value: Value::Bool(true),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )?;
    heap.define_property_str(doc, VIS_ONVC_KEY, Property::data(Value::Null))?;
    HOSTS.with(|h| {
        h.borrow_mut().insert(
            ctx.0,
            VisibilityHost {
                global,
                hidden: false,
            },
        );
    });
    def_accessor(
        heap,
        doc,
        "visibilityState",
        n_visibility_state,
        n_readonly_set,
    )?;
    def_accessor(heap, doc, "hidden", n_hidden_get, n_readonly_set)?;
    def_native(heap, doc, "hasFocus", n_has_focus)?;
    def_accessor(heap, doc, "onvisibilitychange", n_onvc_get, n_onvc_set)?;
    def_native(heap, global, VIS_FIRE_KEY, n_fire_visibility)?;
    Ok(())
}

/// Hidden native behind `Vm::set_document_visibility`.
pub(crate) fn n_fire_visibility(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let Some(ctx) = ctx_of(heap, this) else {
        return Ok(Value::Bool(false));
    };
    let hidden = args.first().is_some_and(|v| v.is_truthy());
    dispatch_visibility_change(heap, this, hidden)?;
    let _ = ctx;
    Ok(Value::Bool(true))
}

/// Drop a context's visibility state.
pub fn remove_visibility_context(ctx: ContextId) {
    HOSTS.with(|h| {
        h.borrow_mut().remove(&ctx.0);
    });
}

/// Update the host flag and fire `visibilitychange` at the document.
/// Returns the number of registered listeners the canonical dispatch saw.
pub fn dispatch_visibility_change(
    heap: &mut Heap,
    this: Value,
    hidden: bool,
) -> Result<(), NativeError> {
    let Some(ctx) = ctx_of(heap, this) else {
        return Ok(());
    };
    let Some(h) = with_host(ctx, |h| *h) else {
        return Ok(());
    };
    // The event fires on a transition, not on every embedder notification.
    if h.hidden == hidden {
        return Ok(());
    }
    let holder = match heap.get_property(h.global, Wtf8::from_str(VIS_HOLDER_KEY)) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Ok(()),
        },
        None => return Ok(()),
    };
    let dispatch = match heap.get_property(holder, Wtf8::from_str(VIS_DISPATCH_KEY)) {
        Some(p) => p.value,
        None => return Ok(()),
    };
    let doc = match heap.get_property(h.global, Wtf8::from_str("document")) {
        Some(p) => match p.value {
            Value::Object(o) => o,
            _ => return Ok(()),
        },
        None => return Ok(()),
    };
    // The new flag must be visible *inside* the event listeners.
    HOSTS.with(|hosts| {
        if let Some(state) = hosts.borrow_mut().get_mut(&ctx.0) {
            state.hidden = hidden;
        }
    });
    heap.define_property_str(
        h.global,
        VIS_HIDDEN_KEY,
        Property::data(Value::Bool(hidden)),
    )?;
    let event = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    // `event` is unreachable from the global until dispatch; root it across
    // every allocation and callback below.
    let event_root = heap.protect(Value::Object(event));
    let result = (|| {
        let ty = heap.alloc_str("visibilitychange")?;
        heap.define_property_str(event, "type", Property::data(Value::Str(ty)))?;
        heap.define_property_str(event, "target", Property::data(Value::Object(doc)))?;
        heap.define_property_str(event, "currentTarget", Property::data(Value::Object(doc)))?;
        heap.define_property_str(event, "bubbles", Property::data(Value::Bool(false)))?;
        heap.define_property_str(event, "cancelable", Property::data(Value::Bool(false)))?;
        let state = heap.alloc_str(if hidden { "hidden" } else { "visible" })?;
        heap.define_property_str(event, "visibilityState", Property::data(Value::Str(state)))?;
        heap.define_property_str(event, "hidden", Property::data(Value::Bool(hidden)))?;
        // The inline handler is registered on document itself and (like the
        // browser) runs before script-added target listeners.
        if let Some(onvc) = heap.get_property(doc, Wtf8::from_str(VIS_ONVC_KEY))
            && matches!(onvc.value, Value::Object(_))
        {
            let _ = call_function(
                heap,
                onvc.value,
                Value::Object(doc),
                &[Value::Object(event)],
            );
        }
        call_function(heap, dispatch, Value::Object(doc), &[Value::Object(event)])?;
        Ok::<(), NativeError>(())
    })();
    heap.release_temp(event_root);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use bowser_dom::Document;
    use std::rc::Rc;

    fn text(v: Value) -> String {
        match v {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            other => panic!("expected string, got {other:?}"),
        }
    }

    fn vm_with_page() -> (Vm, u32, Rc<std::cell::RefCell<Document>>) {
        let (doc, _) =
            Document::parse_html(b"<html><head></head><body><div id='a'>x</div></body></html>");
        let doc = Rc::new(std::cell::RefCell::new(doc));
        let mut vm = Vm::new();
        let ctx = vm
            .install_page_web_apis(
                doc.clone(),
                bowser_url::parse("http://example.com/", None).unwrap(),
                "Test/1.0",
            )
            .unwrap();
        (vm, ctx, doc)
    }

    #[test]
    fn initial_state_is_visible_and_focused() {
        let (mut vm, _, _doc) = vm_with_page();
        let state = vm
            .eval("document.visibilityState + ':' + document.hidden + ':' + document.hasFocus()")
            .unwrap();
        assert_eq!(text(state), "visible:false:true");
    }

    #[test]
    fn hidden_flag_is_observed_inside_listeners() {
        let (mut vm, ctx, _doc) = vm_with_page();
        vm.eval(
            "globalThis.log=[]; \
             document.addEventListener('visibilitychange', function (e) { \
               log.push(document.visibilityState+':'+document.hidden+':'+(e.type==='visibilitychange')); \
             });",
        )
        .unwrap();
        assert!(vm.set_document_visibility(ContextId(ctx), true));
        let log = vm.eval("log.join(',')").unwrap();
        assert_eq!(text(log), "hidden:true:true");
        assert!(vm.set_document_visibility(ContextId(ctx), false));
        let log = vm.eval("log.join(',')").unwrap();
        assert_eq!(text(log), "hidden:true:true,visible:false:true");
    }

    #[test]
    fn inline_handler_runs_before_script_listeners() {
        let (mut vm, ctx, _doc) = vm_with_page();
        vm.eval(
            "globalThis.log=[]; \
             document.onvisibilitychange = function () { log.push('inline'); }; \
             document.addEventListener('visibilitychange', function () { log.push('script'); });",
        )
        .unwrap();
        vm.set_document_visibility(ContextId(ctx), true);
        let log = vm.eval("log.join(',')").unwrap();
        assert_eq!(text(log), "inline,script");
    }

    #[test]
    fn event_carries_the_visibility_state() {
        let (mut vm, ctx, _doc) = vm_with_page();
        vm.eval(
            "globalThis.log=[]; \
             document.addEventListener('visibilitychange', function (e) { \
               log.push(e.type+':'+document.hidden+':'+document.visibilityState+':'+e.bubbles); \
             });",
        )
        .unwrap();
        vm.set_document_visibility(ContextId(ctx), true);
        let log = vm.eval("log.join(',')").unwrap();
        assert_eq!(text(log), "visibilitychange:true:hidden:false");
    }

    #[test]
    fn teardown_makes_the_host_unreachable() {
        let (vm, ctx, _doc) = vm_with_page();
        crate::Vm::remove_page_web_apis(&vm, ctx);
        HOSTS.with(|h| assert!(!h.borrow().contains_key(&ctx)));
        remove_visibility_context(ContextId(ctx));
    }
}
