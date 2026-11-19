//! User Timing bindings: `performance.mark`, `performance.measure`,
//! `getEntries*`, `clearMarks`, and `clearMeasures`.
//!
//! This is a file-island: it owns only the `performance` methods it
//! installs and never edits the shared `performance` object's existing
//! `now()`/`timeOrigin` members. Timestamps come from the same
//! `WebApis::time_origin` clock that backs `performance.now()` and event
//! `timeStamp`s, so values are directly comparable.
//!
//! # Storage model
//!
//! A per-context [`TimingHost`] holds POD entry records in insertion
//! order, capped at [`MAX_ENTRIES`]. No `Gc` handle is stored in a
//! Rust-side table: JS entry objects are minted fresh on each
//! `getEntries*` call. The host is dropped by
//! `remove_performance_context`.
//!
//! # Wiring
//!
//! Call `install_performance(heap, global, ctx)` from
//! `install_web_apis_inner` after the base `performance` object is
//! installed, and `remove_performance_context(ctx)` from `remove_context`.

use crate::bindings::{
    ApiError, CTX_KEY, ContextId, arg_to_string, def_native, err_type, web_apis_now_ms,
    with_temp_root,
};
use crate::gc::{Gc, Heap};
use crate::value::{NativeError, Object, ObjectKind, Property, Value};
use crate::wtf8::Wtf8;
use std::cell::RefCell;
use std::collections::HashMap;

/// Maximum number of retained marks + measures per context. Bounded so a
/// page calling `mark()` in a loop cannot grow memory without limit.
pub const MAX_ENTRIES: usize = 10_000;

/// A stored mark or measure. `detail` is reserved for the
/// `PerformanceMeasureOptions.detail` form, which this v1 island does not
/// parse; it is `Undefined` for every entry here (documented divergence).
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    kind: EntryKind,
    start: f64,
    duration: Option<f64>,
    detail: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    Mark,
    Measure,
}

impl EntryKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mark => "mark",
            Self::Measure => "measure",
        }
    }
}

/// Heap-free copy of a retained timing entry. The observer module uses
/// this to queue deliveries and mint entry objects without holding a
/// borrow of the timing host across JS allocations.
#[derive(Clone, Debug)]
pub(crate) struct PerformanceEntrySnapshot {
    pub name: String,
    pub entry_type: &'static str,
    pub start_time: f64,
    pub duration: f64,
}

impl From<&Entry> for PerformanceEntrySnapshot {
    fn from(e: &Entry) -> Self {
        Self {
            name: e.name.clone(),
            entry_type: e.kind.as_str(),
            start_time: e.start,
            duration: e.duration.unwrap_or(0.0),
        }
    }
}

/// Snapshot the retained entries in insertion order, optionally
/// restricted to one `entryType`.
pub(crate) fn recorded_entries(
    ctx: ContextId,
    entry_type: Option<&str>,
) -> Vec<PerformanceEntrySnapshot> {
    TIMING_HOSTS.with(|h| {
        h.borrow()
            .get(&ctx.0)
            .map(|host| {
                host.entries
                    .iter()
                    .filter(|e| entry_type.is_none_or(|t| e.kind.as_str() == t))
                    .map(PerformanceEntrySnapshot::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Mint a fresh JS object for a snapshot, using exactly the same field
/// shape as `performance.getEntries*`.
pub(crate) fn mint_entry_snapshot(
    heap: &mut Heap,
    snapshot: &PerformanceEntrySnapshot,
) -> Result<Value, NativeError> {
    let entry = Entry {
        name: snapshot.name.clone(),
        kind: if snapshot.entry_type == "measure" {
            EntryKind::Measure
        } else {
            EntryKind::Mark
        },
        start: snapshot.start_time,
        duration: Some(snapshot.duration),
        detail: Value::Undefined,
    };
    mint_entry(heap, &entry)
}

/// Notify `PerformanceObserver` subscribers of a freshly recorded
/// mark/measure. Called once per entry from `mark()`/`measure()`.
fn notify_entry_added(ctx: u32, entry: &Entry) {
    crate::bindings_performance_observer::user_timing_entry_added(
        ContextId(ctx),
        &PerformanceEntrySnapshot::from(entry),
    );
}

#[derive(Default)]
struct TimingHost {
    entries: Vec<Entry>,
}

thread_local! {
    static TIMING_HOSTS: RefCell<HashMap<u32, TimingHost>> = RefCell::new(HashMap::new());
}

/// Run `f` with this context's host, creating it on first use. The
/// `RefMut` never escapes the closure, so no re-entrant JS call can
/// observe a held borrow.
fn with_host<T>(ctx: u32, f: impl FnOnce(&mut TimingHost) -> T) -> T {
    TIMING_HOSTS.with(|h| {
        let mut map = h.borrow_mut();
        let host = map.entry(ctx).or_default();
        f(host)
    })
}

fn now_ms(_heap: &Heap, this: Value) -> Result<f64, NativeError> {
    let ctx = ctx_of(_heap, this)?;
    Ok(web_apis_now_ms(ctx).unwrap_or(0.0))
}

fn ctx_of(heap: &Heap, this: Value) -> Result<u32, NativeError> {
    let Value::Object(obj) = this else {
        return Err(err_type("performance method called with invalid receiver"));
    };
    match heap
        .get_property(obj, Wtf8::from_str(CTX_KEY))
        .map(|p| p.value)
    {
        Some(Value::Int(id)) => Ok(id as u32),
        _ => Err(err_type("performance method called with invalid receiver")),
    }
}

/// Resolve a `mark`/`measure` name argument (Web IDL `DOMString`).
fn entry_name(heap: &mut Heap, args: &[Value]) -> Result<String, NativeError> {
    match args.first() {
        None => Err(err_type("2 arguments required, but only 0 present")),
        Some(v) => arg_to_string(heap, *v),
    }
}

/// Most recent mark with `name`, or the current clock if none exists.
fn mark_time(heap: &Heap, this: Value, ctx: u32, name: &str) -> Result<f64, NativeError> {
    let found = TIMING_HOSTS.with(|h| {
        h.borrow().get(&ctx).and_then(|host| {
            host.entries
                .iter()
                .rev()
                .find(|e| e.kind == EntryKind::Mark && e.name == name)
                .map(|e| e.start)
        })
    });
    match found {
        Some(t) => Ok(t),
        None => now_ms(heap, this),
    }
}

/// `performance.mark(name, options?)`. The `startTime` option is
/// accepted (a finite number clamped to >= 0); other option keys are
/// ignored. A new mark is appended to the context's entry list.
fn n_mark(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let name = entry_name(heap, args)?;
    let mut start = now_ms(heap, this)?;
    if let Some(Value::Object(opts)) = args.get(1) {
        if let Some(Value::Float(t)) = heap
            .get_property(*opts, Wtf8::from_str("startTime"))
            .map(|p| p.value)
        {
            if t.is_finite() {
                start = t.max(0.0);
            }
        } else if let Some(Value::Int(t)) = heap
            .get_property(*opts, Wtf8::from_str("startTime"))
            .map(|p| p.value)
        {
            start = (t as f64).max(0.0);
        }
    }
    with_host(ctx, |host| {
        if host.entries.len() >= MAX_ENTRIES {
            host.entries.remove(0);
        }
        host.entries.push(Entry {
            name,
            kind: EntryKind::Mark,
            start,
            duration: None,
            detail: Value::Undefined,
        });
        if let Some(entry) = host.entries.last() {
            notify_entry_added(ctx, entry);
        }
    });
    Ok(Value::Undefined)
}

/// `performance.measure(name, startMark?, endMarkOrOptions?, options?)`.
/// Web IDL overloads: the second and third arguments may be mark names
/// or `PerformanceMeasureOptions` dictionaries. This island supports the
/// common shapes: no marks (whole range from time origin), one start
/// mark, and two marks. A named mark missing from the host falls back to
/// the current clock, matching the engine's best-effort behaviour.
fn n_measure(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let name = entry_name(heap, args)?;
    let (start, end, detail) = match args.get(1).copied() {
        None | Some(Value::Undefined) | Some(Value::Null) => {
            let end = now_ms(heap, this)?;
            (0.0, end, Value::Undefined)
        }
        Some(start_arg) => {
            let start_name = arg_to_string(heap, start_arg)?;
            let start = mark_time(heap, this, ctx, &start_name)?;
            let (end, detail) = match args.get(2).copied() {
                None | Some(Value::Undefined) | Some(Value::Null) => {
                    (now_ms(heap, this)?, Value::Undefined)
                }
                Some(end_arg) => {
                    let end_name = arg_to_string(heap, end_arg)?;
                    (mark_time(heap, this, ctx, &end_name)?, Value::Undefined)
                }
            };
            (start, end, detail)
        }
    };
    with_host(ctx, |host| {
        if host.entries.len() >= MAX_ENTRIES {
            host.entries.remove(0);
        }
        host.entries.push(Entry {
            name,
            kind: EntryKind::Measure,
            start,
            duration: Some((end - start).max(0.0)),
            detail,
        });
        if let Some(entry) = host.entries.last() {
            notify_entry_added(ctx, entry);
        }
    });
    Ok(Value::Undefined)
}

/// `performance.getEntriesByType(type)` and the internal entry mint.
fn mint_entry(heap: &mut Heap, e: &Entry) -> Result<Value, NativeError> {
    let obj = heap.alloc_object(Object::new(ObjectKind::Ordinary))?;
    let name = heap.alloc_str(&e.name)?;
    let kind = heap.alloc_str(e.kind.as_str())?;
    let mut p = Property::data(Value::Str(name));
    p.writable = false;
    p.configurable = true;
    heap.define_property_str(obj, "name", p)?;
    let mut p = Property::data(Value::Str(kind));
    p.writable = false;
    p.configurable = true;
    heap.define_property_str(obj, "entryType", p)?;
    // All PerformanceEntry timing fields are read-only per spec.
    let mut p = Property::data(Value::Float(e.start));
    p.writable = false;
    p.configurable = true;
    heap.define_property_str(obj, "startTime", p)?;
    let duration = e.duration.unwrap_or(0.0);
    let mut p = Property::data(Value::Float(duration));
    p.writable = false;
    p.configurable = true;
    heap.define_property_str(obj, "duration", p)?;
    let mut p = Property::data(e.detail);
    p.writable = false;
    p.configurable = true;
    heap.define_property_str(obj, "detail", p)?;
    Ok(Value::Object(obj))
}

/// `performance.getEntriesByType(type)` — returns a fresh array of entry
/// objects of the requested type, in insertion order.
fn n_get_entries_by_type(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let ty = entry_name(heap, args)?;
    // Snapshot the POD records before allocating JS objects: no JS
    // allocation may run while a host borrow is held.
    let entries = TIMING_HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .map(|host| {
                host.entries
                    .iter()
                    .filter(|e| e.kind.as_str() == ty)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    });
    let arr = heap.new_dense_array()?;
    with_temp_root(
        heap,
        Value::Object(arr),
        |heap| -> Result<(), NativeError> {
            for e in &entries {
                let obj = mint_entry(heap, e)?;
                heap.dense_push(arr, obj)?;
            }
            Ok(())
        },
    )?;
    Ok(Value::Object(arr))
}

/// `performance.getEntriesByName(name, type?)`.
fn n_get_entries_by_name(
    heap: &mut Heap,
    this: Value,
    args: &[Value],
) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let name = entry_name(heap, args)?;
    let ty = match args.get(1) {
        None | Some(Value::Undefined) => None,
        Some(v) => Some(arg_to_string(heap, *v)?),
    };
    let entries = TIMING_HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .map(|host| {
                host.entries
                    .iter()
                    .filter(|e| {
                        e.name == name && ty.as_deref().is_none_or(|t| e.kind.as_str() == t)
                    })
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    });
    let arr = heap.new_dense_array()?;
    with_temp_root(
        heap,
        Value::Object(arr),
        |heap| -> Result<(), NativeError> {
            for e in &entries {
                let entry_v = mint_entry(heap, e)?;
                heap.dense_push(arr, entry_v)?;
            }
            Ok(())
        },
    )?;
    Ok(Value::Object(arr))
}

/// `performance.getEntries()` — all marks and measures in insertion order.
fn n_get_entries(heap: &mut Heap, this: Value, _args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let entries = TIMING_HOSTS.with(|h| {
        h.borrow()
            .get(&ctx)
            .map(|host| host.entries.clone())
            .unwrap_or_default()
    });
    let arr = heap.new_dense_array()?;
    with_temp_root(
        heap,
        Value::Object(arr),
        |heap| -> Result<(), NativeError> {
            for e in &entries {
                let entry_v = mint_entry(heap, e)?;
                heap.dense_push(arr, entry_v)?;
            }
            Ok(())
        },
    )?;
    Ok(Value::Object(arr))
}

/// `performance.clearMarks(name?)` — all marks, or just those named.
fn n_clear_marks(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let name = match args.first() {
        None | Some(Value::Undefined) => None,
        Some(v) => Some(arg_to_string(heap, *v)?),
    };
    with_host(ctx, |host| {
        host.entries
            .retain(|e| e.kind != EntryKind::Mark || name.as_deref().is_some_and(|n| e.name != n));
    });
    Ok(Value::Undefined)
}

/// `performance.clearMeasures(name?)` — all measures, or just those named.
fn n_clear_measures(heap: &mut Heap, this: Value, args: &[Value]) -> Result<Value, NativeError> {
    let ctx = ctx_of(heap, this)?;
    let name = match args.first() {
        None | Some(Value::Undefined) => None,
        Some(v) => Some(arg_to_string(heap, *v)?),
    };
    with_host(ctx, |host| {
        host.entries.retain(|e| {
            e.kind != EntryKind::Measure || name.as_deref().is_some_and(|n| e.name != n)
        });
    });
    Ok(Value::Undefined)
}

/// Install User Timing methods on the page's `performance` object.
///
/// The `performance` global already exists by the time this is called;
/// its `now()` and `timeOrigin` members are left untouched.
pub fn install_performance(
    heap: &mut Heap,
    global: Gc<Object>,
    _ctx: ContextId,
) -> Result<(), ApiError> {
    let perf_value = heap
        .get_property(global, Wtf8::from_str("performance"))
        .map(|p| p.value);
    let Value::Object(perf) = perf_value.ok_or(ApiError::MissingGlobal)? else {
        return Err(ApiError::MissingGlobal);
    };
    def_native(heap, perf, "mark", n_mark)?;
    def_native(heap, perf, "measure", n_measure)?;
    def_native(heap, perf, "getEntries", n_get_entries)?;
    def_native(heap, perf, "getEntriesByName", n_get_entries_by_name)?;
    def_native(heap, perf, "getEntriesByType", n_get_entries_by_type)?;
    def_native(heap, perf, "clearMarks", n_clear_marks)?;
    def_native(heap, perf, "clearMeasures", n_clear_measures)?;
    Ok(())
}

/// Drop the per-context entry table. Called by `remove_context`.
pub fn remove_performance_context(ctx: ContextId) {
    TIMING_HOSTS.with(|h| {
        h.borrow_mut().remove(&ctx.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::remove_context;
    use crate::vm::Vm;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Fx {
        vm: Vm,
        // Kept alive on purpose: WebApis holds only a Weak reference to
        // the document, so dropping it would strand every DOM binding.
        #[allow(dead_code)]
        doc: Rc<RefCell<bowser_dom::Document>>,
        ctx: ContextId,
    }

    fn setup() -> Fx {
        let mut vm = Vm::new();
        let (doc, _) = bowser_dom::Document::parse_html(b"<html><body></body></html>");
        let doc = Rc::new(RefCell::new(doc));
        let base = bowser_url::parse("http://example.com/", None).unwrap();
        let ctx = ContextId(
            vm.install_page_web_apis(doc.clone(), base, "Test/1.0")
                .expect("install"),
        );
        let global = vm.eval("globalThis").expect("globalThis");
        let Value::Object(g) = global else {
            panic!("globalThis not an object")
        };
        install_performance(vm.heap_mut(), g, ctx).expect("install performance");
        Fx { vm, doc, ctx }
    }

    fn log(fx: &mut Fx, src: &str) -> String {
        match fx.vm.eval(src).expect("eval") {
            Value::Str(s) => s.as_wtf8().to_string(),
            v => panic!("expected string, got {v:?}"),
        }
    }

    #[test]
    fn marks_are_recorded_in_insertion_order() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('a'); performance.mark('b'); performance.getEntriesByType('mark').map(function(e){return e.name + ':' + e.entryType;}).join(',');",
        );
        assert_eq!(s, "a:mark,b:mark");
        remove_context(fx.ctx);
    }

    #[test]
    fn measures_between_marks_have_duration() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('start'); performance.mark('end'); performance.measure('m','start','end'); var e = performance.getEntriesByName('m')[0]; [e.name, e.entryType, e.duration >= 0].join(',');",
        );
        assert_eq!(s, "m,measure,true");
        remove_context(fx.ctx);
    }

    #[test]
    fn measure_without_marks_spans_from_origin() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.measure('whole'); var e = performance.getEntriesByName('whole')[0]; [e.startTime, e.duration >= 0].join(',');",
        );
        assert!(s.starts_with("0,"), "unexpected {s}");
        remove_context(fx.ctx);
    }

    #[test]
    fn mark_start_time_option_is_honored() {
        let mut fx = setup();
        let v = fx.vm.eval("performance.mark('m', {startTime: 42}); performance.getEntriesByName('m')[0].startTime;").unwrap();
        assert_eq!(v, Value::Float(42.0));
        remove_context(fx.ctx);
    }

    #[test]
    fn get_entries_by_name_filters_type() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('x'); performance.measure('x'); [performance.getEntriesByName('x','mark').length, performance.getEntriesByName('x','measure').length].join(',');",
        );
        assert_eq!(s, "1,1");
        remove_context(fx.ctx);
    }

    #[test]
    fn get_entries_returns_all_in_order() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('a'); performance.measure('b'); performance.getEntries().map(function(e){return e.name;}).join(',');",
        );
        assert_eq!(s, "a,b");
        remove_context(fx.ctx);
    }

    #[test]
    fn clear_marks_named_only_removes_matching() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('a'); performance.mark('b'); performance.clearMarks('a'); performance.getEntriesByType('mark').map(function(e){return e.name;}).join(',');",
        );
        assert_eq!(s, "b");
        remove_context(fx.ctx);
    }

    #[test]
    fn clear_measures_removes_all() {
        let mut fx = setup();
        let v = fx.vm.eval("performance.measure('a'); performance.measure('b'); performance.clearMeasures(); performance.getEntriesByType('measure').length;").unwrap();
        assert_eq!(v, Value::Int(0));
        remove_context(fx.ctx);
    }

    #[test]
    fn entries_are_fresh_objects() {
        let mut fx = setup();
        let v = fx.vm.eval("performance.mark('a'); performance.getEntriesByName('a')[0] === performance.getEntriesByName('a')[0];").unwrap();
        assert_eq!(v, Value::Bool(false));
        remove_context(fx.ctx);
    }

    #[test]
    fn entry_fields_are_read_only() {
        let mut fx = setup();
        let s = log(
            &mut fx,
            "performance.mark('a'); var e = performance.getEntriesByName('a')[0]; e.name = 'z'; e.name;",
        );
        assert_eq!(s, "a");
        remove_context(fx.ctx);
    }

    #[test]
    fn missing_name_argument_throws() {
        let mut fx = setup();
        let v = fx.vm.eval("performance.mark();").unwrap_err();
        let s = format!("{v:?}");
        assert!(s.contains("TypeError") || s.contains("Thrown"), "{s}");
        remove_context(fx.ctx);
    }

    #[test]
    fn per_context_entries_are_isolated_and_teardown_works() {
        let mut fx = setup();
        fx.vm.eval("performance.mark('a');").unwrap();
        assert_eq!(
            TIMING_HOSTS.with(|h| h.borrow().get(&fx.ctx.0).unwrap().entries.len()),
            1
        );
        remove_context(fx.ctx);
        assert!(TIMING_HOSTS.with(|h| !h.borrow().contains_key(&fx.ctx.0)));
    }
}
