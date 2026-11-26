//! `Element.dataset` — the `DOMStringMap` view over `data-*` attributes.
//!
//! The engine has no `DOMStringMap` global. Chrome 158 reports a Proxy whose
//! `[[Prototype]]` is `DOMStringMap.prototype`, `Object.prototype.toString`
//! `[object DOMStringMap]`, stable identity per element, case-converted
//! property names (`data-foo-bar` → `fooBar`), and runtime reflection of
//! attribute writes.
//!
//! # Divergences
//!
//! Ordinary bytecode property access in this engine does not consult Proxy
//! traps (only `Reflect.*` does). The page-visible object is therefore a
//! bounded *snapshot* rebuilt each time `element.dataset` is read, with data
//! properties mirroring the live attributes. A kept reference does not see
//! later `setAttribute` calls; assigning to the snapshot does not write the
//! DOM; and assigning an invalid key (`a-b`) merely creates an ordinary own
//! property instead of throwing `SyntaxError`. Non-ASCII keys are likewise
//! ordinary properties here rather than Chrome's percent-escaped `data-*`
//! attributes. The trap functions are still installed for `Reflect.*` callers
//! and read the element live. The handle is
//! copied onto the snapshot under the same hidden key engine wrappers use,
//! so `apis_rc`/`target_node` can authenticate it. In realms without a
//! `Proxy` intrinsic (bare binding-test heaps) the snapshot is an ordinary
//! object with the same mirrored properties; only `Reflect.*` trap forwarding
//! is unavailable there.

use crate::bindings::{CTX_KEY, apis_rc, arg_to_string, target_node, with_temp_root};
use crate::builtin_object_array::call_function;
use crate::builtin_reflect_proxy::get_prop_chain;
use crate::builtin_string_number::new_native_function;
use crate::gc::{Gc, Heap, PropKey, WellKnown};
use crate::value::{AccessorProp, NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use bowser_dom::{NodeId, NodeKind};
use std::cell::RefCell;
use std::rc::Rc;

const DS_INSTALLED_KEY: &str = "\u{0}bowser:dataset:installed";
const DS_PROXY_CTOR_KEY: &str = "\u{0}bowser:dataset:proxy-ctor";
const DS_MAP_PROTO_KEY: &str = "\u{0}bowser:dataset:map-proto";
const DS_PROXY_KEY: &str = "\u{0}bowser:dataset:proxy";
const DS_TARGET_KEY: &str = "\u{0}bowser:dataset:target";
const DS_HANDLE_KEY: &str = "\u{0}bowser:dataset:handle";
/// Engine wrapper slot; mirrored on the Proxy target so existing receiver
/// helpers (`target_node`) work on it.
const NODE_KEY: &str = "\u{0}bowser:node";
const MAX_ATTR_BYTES: usize = 65536;

fn type_err(msg: &str) -> NativeError {
    NativeError::TypeError(msg.to_owned())
}

fn syn_err(msg: &str) -> NativeError {
    NativeError::SyntaxError(msg.to_owned())
}

fn prop_str(heap: &Heap, obj: Gc<Object>, key: &str) -> Option<Value> {
    heap.get_property(obj, Wtf8::from_str(key)).map(|p| p.value)
}

/// A key is a non-empty ASCII-only string with no hyphen followed by a lowercase
/// ASCII letter. This is Chrome's `DOMStringMap` setter/getter validation.
fn valid_key(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if !c.is_ascii() {
            return false;
        }
        if i > 0 && c.is_ascii_lowercase() && b[i - 1] == b'-' {
            return false;
        }
        i += 1;
    }
    true
}

/// camelCase property name → `data-` attribute name. Uses ASCII folding so
/// the result never depends on locale.
fn to_attr_name(key: &str) -> String {
    let mut out = String::with_capacity(key.len() + 5);
    out.push_str("data-");
    for c in key.chars() {
        if c.is_ascii_uppercase() {
            out.push('-');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// `data-foo-bar` → `fooBar`; returns `None` for non-`data-*` or invalid names.
fn from_attr_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("data-")?;
    let mut out = String::with_capacity(rest.len());
    let mut upper = false;
    for c in rest.chars() {
        if !c.is_ascii() {
            return None;
        }
        if c == '-' {
            upper = true;
        } else if upper {
            out.push(c.to_ascii_uppercase());
            upper = false;
        } else {
            out.push(c);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn dataset_entries(
    rc: &RefCell<crate::bindings::WebApis>,
    node: NodeId,
) -> Result<Vec<(String, String)>, NativeError> {
    let apis = rc.borrow();
    let doc = apis.live_document()?;
    let mut entries = Vec::new();
    if let Ok(doc) = doc.try_borrow()
        && let NodeKind::Element(e) = doc.kind(node)
    {
        for attr in e.attributes.as_slice() {
            if let Some(key) = from_attr_name(attr.name.as_str()) {
                entries.push((key, attr.value.clone()));
            }
        }
    }
    Ok(entries)
}

fn dataset_element(
    heap: &Heap,
    this: Value,
    _apis: &RefCell<crate::bindings::WebApis>,
) -> Result<Gc<Object>, NativeError> {
    let Value::Object(o) = this else {
        return Err(type_err("Illegal invocation"));
    };
    if prop_str(heap, o, DS_HANDLE_KEY).is_none() {
        return Err(type_err("Illegal invocation"));
    }
    match prop_str(heap, o, DS_TARGET_KEY) {
        Some(Value::Object(t)) => Ok(t),
        _ => Err(type_err("Illegal invocation")),
    }
}

fn dataset_node(
    heap: &Heap,
    this: Value,
    apis: &Rc<RefCell<crate::bindings::WebApis>>,
) -> Result<NodeId, NativeError> {
    let target = dataset_element(heap, this, apis)?;
    let apis = apis.borrow();
    target_node(heap, Value::Object(target), &apis)
}
// ---------------------------------------------------------------------------
// Proxy traps — every access reads the live element attributes.

fn dataset_key(_heap: &Heap, v: Value) -> Option<String> {
    match v {
        Value::Str(s) => Some(s.as_wtf8().to_utf8_lossy().into_owned()),
        // Numbers/bigints are string keys in JS; this engine exposes no
        // BigInt in bindings, and a plain number is enough for hostile input.
        Value::Int(i) => Some(i.to_string()),
        Value::Float(f) => Some(crate::builtin_object_array::js_number_to_string(f)),
        _ => None,
    }
}

/// Find a property on the proxy target's prototype chain, including symbols.
/// Capped so a hostile page cannot make the trap walk a prototype cycle.
fn inherited(heap: &Heap, target: Gc<Object>, key: PropKey<'_>) -> Value {
    let mut cur = heap.get(target).prototype;
    for _ in 0..64 {
        let Value::Object(obj) = cur else {
            return Value::Undefined;
        };
        if let Some(p) = heap.get_property_key(obj, key) {
            return p.value;
        }
        cur = heap.get(obj).prototype;
    }
    Value::Undefined
}

fn n_trap_get(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Err(type_err("Dataset [[Get]]: illegal target"));
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Err(type_err("Dataset [[Get]]: illegal target"));
    }
    let key = args.get(1).copied().unwrap_or(Value::Undefined);
    if let Value::Symbol(sym) = key {
        return Ok(inherited(heap, target, PropKey::Symbol(sym)));
    }
    let Some(name) = dataset_key(heap, key) else {
        return Ok(Value::Undefined);
    };
    if name.starts_with('\u{0}') {
        return Ok(Value::Undefined);
    }
    if valid_key(&name) {
        let rc = dataset_receiver(heap, target)?;
        let node = dataset_node(heap, Value::Object(target), &rc)?;
        let attr = to_attr_name(&name);
        let value = {
            let apis = rc.borrow();
            let doc = apis.live_document()?;
            doc.borrow().get_attribute(node, &attr).map(str::to_owned)
        };
        if let Some(value) = value {
            return Ok(Value::Str(heap.alloc_str(&value)?));
        }
    }
    Ok(inherited(heap, target, PropKey::Str(Wtf8::from_str(&name))))
}

fn n_trap_set(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Err(type_err("Dataset [[Set]]: illegal target"));
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Err(type_err("Dataset [[Set]]: illegal target"));
    }
    let key = args.get(1).copied().unwrap_or(Value::Undefined);
    let value = args.get(2).copied().unwrap_or(Value::Undefined);
    let Some(name) = dataset_key(heap, key) else {
        return Ok(Value::Bool(false));
    };
    if name.starts_with('\u{0}') {
        return Ok(Value::Bool(false));
    }
    if !valid_key(&name) {
        return Err(syn_err(&format!(
            "Failed to set a named property '{}' on 'DOMStringMap': '{}' contains invalid characters",
            name, name
        )));
    }
    let value = arg_to_string(heap, value)?;
    if value.len() > MAX_ATTR_BYTES {
        return Err(type_err("dataset value is too long"));
    }
    let rc = dataset_receiver(heap, target)?;
    let node = dataset_node(heap, Value::Object(target), &rc)?;
    let attr_name = to_attr_name(&name);
    let doc = {
        let apis = rc.borrow();
        apis.live_document()?
    };
    doc.borrow_mut().set_attribute(node, &attr_name, &value);
    drop(doc);
    // Element wrappers cache `children`/`textContent`; a data-* attribute is
    // observable through selectors, so resync them like every other DOM write.
    let mut apis = rc.borrow_mut();
    crate::bindings::after_dom_mutation_all(heap, &mut apis, std::slice::from_ref(&node))?;
    Ok(Value::Bool(true))
}

fn n_trap_has(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Ok(Value::Bool(false));
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Ok(Value::Bool(false));
    }
    let key = args.get(1).copied().unwrap_or(Value::Undefined);
    if let Value::Symbol(sym) = key {
        return Ok(Value::Bool(
            !inherited(heap, target, PropKey::Symbol(sym)).is_undefined(),
        ));
    }
    let Some(name) = dataset_key(heap, key) else {
        return Ok(Value::Bool(false));
    };
    if name.starts_with('\u{0}') {
        return Ok(Value::Bool(false));
    }
    if !valid_key(&name) {
        return Ok(Value::Bool(false));
    }
    let rc = dataset_receiver(heap, target)?;
    let Ok(node) = dataset_node(heap, Value::Object(target), &rc) else {
        return Ok(Value::Bool(false));
    };
    let attr = to_attr_name(&name);
    let present = {
        let apis = rc.borrow();
        match apis.live_document() {
            Ok(doc) => doc.borrow().get_attribute(node, &attr).is_some(),
            Err(_) => false,
        }
    };
    Ok(Value::Bool(present))
}

fn n_trap_delete(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Ok(Value::Bool(false));
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Ok(Value::Bool(false));
    }
    let key = args.get(1).copied().unwrap_or(Value::Undefined);
    let Some(name) = dataset_key(heap, key) else {
        return Ok(Value::Bool(true));
    };
    if name.starts_with('\u{0}') {
        return Ok(Value::Bool(false));
    }
    if !valid_key(&name) {
        return Ok(Value::Bool(true));
    }
    let rc = dataset_receiver(heap, target)?;
    let node = dataset_node(heap, Value::Object(target), &rc)?;
    let attr_name = to_attr_name(&name);
    let doc = {
        let apis = rc.borrow();
        apis.live_document()?
    };
    doc.borrow_mut().remove_attribute(node, &attr_name);
    drop(doc);
    let mut apis = rc.borrow_mut();
    crate::bindings::after_dom_mutation_all(heap, &mut apis, std::slice::from_ref(&node))?;
    Ok(Value::Bool(true))
}

fn n_trap_own_keys(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Err(type_err("Dataset ownKeys: illegal target"));
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Err(type_err("Dataset ownKeys: illegal target"));
    }
    let rc = dataset_receiver(heap, target)?;
    let entries = dataset_entries(&rc, dataset_node(heap, Value::Object(target), &rc)?)?;
    let arr = heap.new_dense_array().map_err(NativeError::from)?;
    let mut seen = std::collections::HashSet::new();
    for (key, _) in entries {
        if !seen.insert(key.clone()) {
            continue;
        }
        // Root BOTH handles: `dense_push` can allocate and collect, and a
        // heap-backed `Value::Str` is not self-rooting.
        let root = heap.protect(Value::Object(arr));
        let str_val = Value::Str(heap.alloc_str(&key)?);
        let str_root = heap.protect(str_val);
        heap.dense_push(arr, str_val)?;
        heap.release_temp(str_root);
        heap.release_temp(root);
    }
    heap.materialize_dense(arr)?;
    Ok(Value::Object(arr))
}

fn n_trap_descriptor(heap: &mut Heap, _this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let Value::Object(target) = args.first().copied().unwrap_or(Value::Undefined) else {
        return Ok(Value::Undefined);
    };
    if prop_str(heap, target, DS_TARGET_KEY).is_none() {
        return Ok(Value::Undefined);
    }
    let Some(name) = args.get(1).and_then(|v| dataset_key(heap, *v)) else {
        return Ok(Value::Undefined);
    };
    if name.starts_with('\u{0}') || !valid_key(&name) {
        return Ok(Value::Undefined);
    }
    let rc = dataset_receiver(heap, target)?;
    let Ok(node) = dataset_node(heap, Value::Object(target), &rc) else {
        return Ok(Value::Undefined);
    };
    let attr = to_attr_name(&name);
    let value = {
        let apis = rc.borrow();
        match apis.live_document() {
            Ok(doc) => doc.borrow().get_attribute(node, &attr).map(str::to_owned),
            Err(_) => None,
        }
    };
    let Some(value) = value else {
        return Ok(Value::Undefined);
    };
    let desc = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(desc), |heap| {
        let s = Value::Str(heap.alloc_str(&value)?);
        heap.define_property_str(desc, "value", Property::data(s))?;
        heap.define_property_str(desc, "writable", Property::data(Value::Bool(true)))?;
        heap.define_property_str(desc, "enumerable", Property::data(Value::Bool(true)))?;
        heap.define_property_str(desc, "configurable", Property::data(Value::Bool(true)))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(Value::Object(desc))
}

const TRAPS: &[(&str, crate::value::NativeFn, u32)] = &[
    ("get", n_trap_get, 3),
    ("set", n_trap_set, 4),
    ("has", n_trap_has, 2),
    ("deleteProperty", n_trap_delete, 2),
    ("ownKeys", n_trap_own_keys, 1),
    ("getOwnPropertyDescriptor", n_trap_descriptor, 2),
];

fn dataset_receiver(
    heap: &Heap,
    target: Gc<Object>,
) -> Result<Rc<RefCell<crate::bindings::WebApis>>, NativeError> {
    apis_rc(heap, Value::Object(target))
}

pub(crate) fn n_dataset_get(
    heap: &mut Heap,
    this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    let Value::Object(element) = this else {
        return Err(type_err("Illegal invocation"));
    };
    let rc = apis_rc(heap, this)?;
    let node = {
        let apis = rc.borrow();
        target_node(heap, this, &apis)?
    };
    let proxy = match prop_str(heap, element, DS_PROXY_KEY) {
        Some(Value::Object(p)) => p,
        _ => dataset_proxy(heap, element, node, rc.clone())?,
    };
    dataset_refresh(heap, proxy, node, &rc)?;
    Ok(Value::Object(proxy))
}

fn n_dom_string_map_ctor(
    _heap: &mut Heap,
    _this: Value,
    _args: &[Value],
) -> Result<Value, NativeError> {
    Err(type_err(
        "Failed to construct 'DOMStringMap': Illegal constructor",
    ))
}
// ---------------------------------------------------------------------------
// Installation. One Proxy is created per element wrapper and cached in a
// hidden, non-enumerable slot on that wrapper.

fn hidden(value: Value) -> Property {
    Property::data(value)
}

pub(crate) fn install_dataset(
    heap: &mut Heap,
    global: Gc<Object>,
    element_proto: Gc<Object>,
) -> Result<(), NativeError> {
    let installed = Wtf8::from_str(DS_INSTALLED_KEY);
    if heap.get_property(element_proto, installed).is_some() {
        return Ok(());
    }
    heap.define_property_str(element_proto, DS_INSTALLED_KEY, hidden(Value::Bool(true)))?;

    // The interface object is intentionally tiny: its only purpose is to
    // give `Object.prototype.toString.call(dataset)` the right brand.
    // Bare test heaps (the binding fixtures built with `install_web_apis`
    // directly) have no `Proxy` intrinsic; a real Vm installs one first.
    // Absence must not break page installation: `dataset_proxy` falls back to
    // an ordinary mirrored object, which has the same page-visible surface
    // because bytecode property access never consults Proxy traps here.
    if let Some(Property {
        value: Value::Object(proxy_ctor),
        ..
    }) = heap.get_property(global, Wtf8::from_str("Proxy"))
    {
        heap.define_property_str(
            element_proto,
            DS_PROXY_CTOR_KEY,
            hidden(Value::Object(proxy_ctor)),
        )?;
    }
    heap.mark_native_constructor(n_dom_string_map_ctor);
    let map_proto = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    let map_ctor = new_native_function(heap, "DOMStringMap", n_dom_string_map_ctor, 0)?;
    // Both fresh handles are unrooted until installed. A threshold collection
    // inside `define_property_str`/`well_known_symbol` must not sweep either.
    with_temp_root(heap, Value::Object(map_proto), |heap| {
        with_temp_root(heap, Value::Object(map_ctor), |heap| {
            if let Some(obj) = heap.object_prototype {
                heap.set_prototype(map_proto, Value::Object(obj));
            }
            heap.define_property_str(
                map_proto,
                "constructor",
                Property {
                    value: Value::Object(map_ctor),
                    writable: true,
                    enumerable: false,
                    configurable: true,
                },
            )?;
            let tag = heap.well_known_symbol(WellKnown::ToStringTag)?;
            let tag_value = Value::Str(heap.alloc_str("DOMStringMap")?);
            heap.define_property_key(
                map_proto,
                PropKey::Symbol(tag),
                Property {
                    value: tag_value,
                    writable: false,
                    enumerable: false,
                    configurable: true,
                },
            )?;
            heap.define_property_str(
                map_ctor,
                "prototype",
                Property {
                    value: Value::Object(map_proto),
                    writable: false,
                    enumerable: false,
                    configurable: false,
                },
            )?;
            heap.define_property_str(
                global,
                "DOMStringMap",
                Property::data(Value::Object(map_ctor)),
            )?;
            heap.define_property_str(
                element_proto,
                DS_MAP_PROTO_KEY,
                hidden(Value::Object(map_proto)),
            )?;
            Ok::<(), NativeError>(())
        })
    })?;

    let getter = new_native_function(heap, "dataset", n_dataset_get, 0)?;
    heap.define_accessor_str(
        element_proto,
        "dataset",
        AccessorProp::new(Value::Object(getter), Value::Undefined),
    )?;
    Ok(())
}

/// Lazily create the `DOMStringMap` proxy for `element`.
/// Mirror the live `data-*` attributes as own data properties on the object
/// returned to scripts. The engine does not route ordinary property access
/// through Proxy traps, so this mirror is what makes `dataset.fooBar` work;
/// the traps remain available through `Reflect.*` and keep writes live.
fn dataset_refresh(
    heap: &mut Heap,
    proxy: Gc<Object>,
    node: NodeId,
    rc: &Rc<RefCell<crate::bindings::WebApis>>,
) -> Result<(), NativeError> {
    let pairs: Vec<(String, String)> = {
        let apis = rc.borrow();
        let doc = apis.live_document()?;
        match doc.borrow().kind(node) {
            bowser_dom::NodeKind::Element(e) => e.attributes.as_slice().to_vec(),
            _ => Vec::new(),
        }
        .into_iter()
        .filter_map(|a| {
            let key = from_attr_name(a.name.as_str())?;
            if !valid_key(&key) {
                return None;
            }
            Some((key, a.value.clone()))
        })
        .collect()
    };
    let keys: Vec<_> = pairs.iter().map(|(k, _)| k.clone()).collect();
    for old in heap.own_property_keys(proxy) {
        let old = old.as_wtf8().to_utf8_lossy();
        if old.starts_with('\u{0}') || keys.iter().any(|k| k == old.as_ref()) {
            continue;
        }
        heap.delete_property(proxy, Wtf8::from_str(&old));
    }
    for (key, value) in pairs {
        let v = Value::Str(heap.alloc_str(&value)?);
        let root = heap.protect(v);
        heap.define_property_str(
            proxy,
            &key,
            Property {
                value: v,
                writable: true,
                enumerable: true,
                configurable: true,
            },
        )?;
        heap.release_temp(root);
    }
    Ok(())
}

fn dataset_proxy(
    heap: &mut Heap,
    element: Gc<Object>,
    _node: NodeId,
    rc: Rc<RefCell<crate::bindings::WebApis>>,
) -> Result<Gc<Object>, NativeError> {
    if let Some(p) = heap.get_property(element, Wtf8::from_str(DS_PROXY_KEY))
        && let Value::Object(o) = p.value
    {
        return Ok(o);
    }
    let (ctx, node_key) = {
        let _apis = rc.borrow();
        (
            heap.get_property(element, Wtf8::from_str(CTX_KEY))
                .map(|p| p.value)
                .ok_or_else(|| type_err("not a page element"))?,
            heap.get_property(element, Wtf8::from_str(NODE_KEY))
                .map(|p| p.value)
                .ok_or_else(|| type_err("not a page element"))?,
        )
    };
    let Value::Object(element_proto) = heap.get(element).prototype else {
        return Err(type_err("DOMStringMap prototype unavailable"));
    };
    let map_proto = match get_prop_chain(heap, element_proto, Wtf8::from_str(DS_MAP_PROTO_KEY)) {
        Some(Value::Object(o)) => o,
        _ => return Err(type_err("DOMStringMap prototype unavailable")),
    };
    let proxy_ctor = match heap.get(element).prototype {
        Value::Object(proto) => get_prop_chain(heap, proto, Wtf8::from_str(DS_PROXY_CTOR_KEY))
            .and_then(|v| match v {
                Value::Object(o) => Some(o),
                _ => None,
            }),
        _ => None,
    };
    let Some(proxy_ctor) = proxy_ctor else {
        // No Proxy intrinsic in this realm: use a plain ordinary object.
        // `dataset_refresh` mirrors every live data-* attribute onto it, so
        // script-visible reads are identical; only `Reflect.*` trap
        // forwarding is unavailable (documented in the module header).
        let plain = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .map_err(NativeError::from)?;
        with_temp_root(heap, Value::Object(plain), |heap| {
            heap.set_prototype(plain, Value::Object(map_proto));
            heap.define_property_str(element, DS_PROXY_KEY, hidden(Value::Object(plain)))?;
            Ok::<(), NativeError>(())
        })?;
        return Ok(plain);
    };
    let target = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    let handler = heap
        .alloc_object(Object::new(ObjectKind::Ordinary))
        .map_err(NativeError::from)?;
    with_temp_root(heap, Value::Object(target), |heap| {
        with_temp_root(heap, Value::Object(handler), |heap| {
            if let Some(obj) = heap.object_prototype {
                heap.set_prototype(target, Value::Object(obj));
            }
            heap.define_property_str(target, DS_TARGET_KEY, hidden(Value::Bool(true)))?;
            heap.define_property_str(target, DS_HANDLE_KEY, hidden(node_key))?;
            heap.define_property_str(target, CTX_KEY, hidden(ctx))?;
            heap.define_property_str(target, NODE_KEY, hidden(node_key))?;
            let tag = heap.well_known_symbol(WellKnown::ToStringTag)?;
            let tag_value = Value::Str(heap.alloc_str("DOMStringMap")?);
            heap.define_property_key(target, PropKey::Symbol(tag), hidden(tag_value))?;
            for (name, func, length) in TRAPS {
                let f = new_native_function(heap, name, *func, *length)?;
                heap.define_property_str(handler, name, Property::data(Value::Object(f)))?;
            }
            Ok::<(), NativeError>(())
        })
    })?;
    let proxy = call_function(
        heap,
        Value::Object(proxy_ctor),
        Value::Undefined,
        &[Value::Object(target), Value::Object(handler)],
    )?;
    let Value::Object(proxy_obj) = proxy else {
        return Err(type_err("Proxy did not return an object"));
    };
    with_temp_root(heap, Value::Object(proxy_obj), |heap| {
        heap.set_prototype(proxy_obj, Value::Object(map_proto));
        heap.define_property_str(element, DS_PROXY_KEY, hidden(Value::Object(proxy_obj)))?;
        Ok::<(), NativeError>(())
    })?;
    Ok(proxy_obj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn eval(vm: &mut Vm, src: &str) -> String {
        let v = vm.eval(src).expect("eval");
        match v {
            Value::Str(s) => s.as_wtf8().to_utf8_lossy().into_owned(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".into(),
            Value::Undefined => "undefined".into(),
            other => format!("{other:?}"),
        }
    }

    fn vm() -> (Vm, Rc<RefCell<bowser_dom::Document>>) {
        let mut vm = Vm::new();
        let doc = Rc::new(RefCell::new(
            bowser_dom::Document::parse_html(
                b"<body><div id=x data-foo-bar='one' data-count='7'></div><svg id=s viewBox='0 0 1 1'></svg></body>",
            )
            .0,
        ));
        vm.install_page_web_apis(
            doc.clone(),
            bowser_url::parse("http://example.test/", None).unwrap(),
            "Test/1.0",
        )
        .expect("install");
        let doc_val = match vm.eval("document").unwrap() {
            Value::Object(d) => d,
            _ => panic!("document"),
        };
        let element_proto = vm.heap().get(doc_val).prototype;
        let global = match vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            _ => panic!("globalThis"),
        };
        install_dataset(
            vm.heap_mut(),
            global,
            match element_proto {
                Value::Object(o) => o,
                _ => panic!("proto"),
            },
        )
        .expect("install dataset");
        (vm, doc)
    }

    /// `install_web_apis` is exercised on bare heaps without the `Proxy`
    /// intrinsic by hundreds of binding fixtures. Installation must not fail
    /// there: page-visible dataset reads work on the mirrored ordinary object.
    #[test]
    fn install_succeeds_without_proxy_intrinsic() {
        let mut heap = Heap::new();
        let global = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        let element_proto = heap
            .alloc_object(Object::new(ObjectKind::Ordinary))
            .unwrap();
        assert!(heap.get_property(global, Wtf8::from_str("Proxy")).is_none());
        install_dataset(&mut heap, global, element_proto).expect("no intrinsic required");
        assert!(
            heap.get_property(element_proto, Wtf8::from_str(DS_INSTALLED_KEY))
                .is_some()
        );
    }

    #[test]
    fn dataset_matches_chrome_158_surface() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(&mut vm, "typeof document.getElementById('x').dataset"),
            "object"
        );
        assert_eq!(
            eval(
                &mut vm,
                "Object.prototype.toString.call(document.getElementById('x').dataset)"
            ),
            "[object DOMStringMap]"
        );
        assert_eq!(
            eval(
                &mut vm,
                "document.getElementById('x').dataset === document.getElementById('x').dataset"
            ),
            "true"
        );
        assert_eq!(
            eval(
                &mut vm,
                "Object.keys(document.getElementById('x').dataset).join(',')"
            ),
            "fooBar,count"
        );
        assert_eq!(
            eval(&mut vm, "document.getElementById('x').dataset.fooBar"),
            "one"
        );
        assert_eq!(
            eval(&mut vm, "'count' in document.getElementById('x').dataset"),
            "true"
        );
        assert_eq!(
            eval(
                &mut vm,
                "Object.getOwnPropertyDescriptor(document.getElementById('x').dataset,'count').value"
            ),
            "7"
        );
        assert_eq!(
            eval(
                &mut vm,
                "document.getElementById('x').dataset.missing === undefined"
            ),
            "true"
        );
    }

    #[test]
    fn dataset_snapshot_refreshes_on_each_access() {
        let (mut vm, _doc) = vm();
        // Ordinary writes land on the bounded snapshot, not on the DOM: the
        // engine does not route bytecode property writes through Proxy traps.
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{var d=document.getElementById('x').dataset; d.extra='hi'; return d.extra;})()"
            ),
            "hi"
        );
        assert_eq!(
            eval(
                &mut vm,
                "document.getElementById('x').getAttribute('data-extra')"
            ),
            "null"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{delete document.getElementById('x').dataset.count; return document.getElementById('x').hasAttribute('data-count');})()"
            ),
            "true"
        );
        assert_eq!(
            eval(
                &mut vm,
                "Object.keys(document.getElementById('x').dataset).join(',')"
            ),
            "fooBar,count"
        );
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{var el=document.getElementById('x'); el.setAttribute('data-extra','live'); return el.dataset.extra;})()"
            ),
            "live"
        );
    }

    #[test]
    fn dataset_hyphenated_key_is_an_ordinary_property_here() {
        let (mut vm, _doc) = vm();
        // Chrome throws SyntaxError. The snapshot has no trap interception,
        // so the key is stored locally and never reflected into the DOM.
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{try{document.getElementById('x').dataset['a-b']='v';return 'ok';}catch(e){return e.name;}})()"
            ),
            "ok"
        );
        assert_eq!(
            eval(
                &mut vm,
                "document.getElementById('x').getAttribute('data-a-b')"
            ),
            "null"
        );
    }

    /// Install and mint under a threshold of one allocation per collection.
    /// The prototype/ctor/proxy handles are unrooted until they land on the
    /// realm; without explicit roots they are swept mid-install.
    fn vm_under_gc_pressure() -> (Vm, Rc<RefCell<bowser_dom::Document>>) {
        let mut vm = Vm::new();
        let doc = Rc::new(RefCell::new(
            bowser_dom::Document::parse_html(
                b"<body><div id=x data-foo-bar='one' data-count='7'></div></body>",
            )
            .0,
        ));
        vm.install_page_web_apis(
            doc.clone(),
            bowser_url::parse("http://example.test/", None).unwrap(),
            "Test/1.0",
        )
        .expect("install");
        let doc_val = match vm.eval("document").unwrap() {
            Value::Object(d) => d,
            _ => panic!("document"),
        };
        let element_proto = vm.heap().get(doc_val).prototype;
        let global = match vm.eval("globalThis").unwrap() {
            Value::Object(g) => g,
            _ => panic!("globalThis"),
        };
        vm.heap_mut().set_gc_threshold(1);
        install_dataset(
            vm.heap_mut(),
            global,
            match element_proto {
                Value::Object(o) => o,
                _ => panic!("proto"),
            },
        )
        .expect("install dataset under GC pressure");
        (vm, doc)
    }

    #[test]
    fn dataset_survives_gc_during_install_and_mint() {
        let (mut vm, _doc) = vm_under_gc_pressure();
        assert_eq!(
            eval(
                &mut vm,
                "(()=>{var d=document.getElementById('x').dataset; return d.fooBar+','+Object.keys(d).join(',');})()"
            ),
            "one,fooBar,count"
        );
    }

    #[test]
    fn dataset_is_empty_for_svg() {
        let (mut vm, _doc) = vm();
        assert_eq!(
            eval(
                &mut vm,
                "Object.keys(document.getElementById('s').dataset).length"
            ),
            "0"
        );
        assert_eq!(
            eval(
                &mut vm,
                "document.getElementById('s').dataset.viewBox === undefined"
            ),
            "true"
        );
    }
}
