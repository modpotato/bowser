//! `AggregateError` + `Promise.any` integration tests (wave 90).
//!
//! Drives the public [`bowser_js::Vm`] API — parse -> compile -> run, with
//! promise reactions drained through [`Vm::drain_microtasks`] — following
//! the `tests/vm.rs` eval conventions (`var` observations stashed on
//! `globalThis`, read back with [`Vm::get_global`]).

use bowser_js::{Value, Vm};

/// Evaluate `src`, drain promise reactions, and return the `globalThis`
/// observation named `result` (stringified: strings, ints, bools, floats —
/// the `arr.join(',')` idiom keeps most observations strings anyway).
fn eval_result(src: &str) -> String {
    let mut vm = Vm::new();
    vm.eval(src)
        .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"));
    vm.drain_microtasks();
    match vm.get_global("result").unwrap_or(Value::Undefined) {
        Value::Str(s) => s.as_wtf8().to_string(),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => if b { "true" } else { "false" }.to_string(),
        Value::Float(f) => format!("{f}"),
        Value::Undefined => panic!("expected a `result` observation, got undefined"),
        Value::Null => panic!("expected a `result` observation, got null"),
        v => panic!("expected a string result, got {v:?}"),
    }
}

/// Assert `src` — an expression evaluated in a fresh VM with microtasks
/// drained — observes `globalThis.result === true`.
fn assert_true(src: &str) {
    assert_eq!(
        eval_result(src),
        "true",
        "expected `true` observing {src:?}"
    );
}

// -- constructor surface ----------------------------------------------------

#[test]
fn global_binding_and_prototype_chain() {
    assert_true("globalThis.result = typeof AggregateError === 'function';");
    assert_true(
        "var e = new AggregateError([]);
         globalThis.result = Object.getPrototypeOf(e) === AggregateError.prototype;",
    );
    assert_true(
        "globalThis.result = \
         Object.getPrototypeOf(AggregateError.prototype) === Error.prototype;",
    );
    assert_true("globalThis.result = Object.getPrototypeOf(AggregateError) === Error;");
    assert_true(
        "var e = new AggregateError([]);
         globalThis.result = e instanceof AggregateError && e instanceof Error;",
    );
}

#[test]
fn prototype_name_message_tostring() {
    assert_eq!(
        eval_result("globalThis.result = AggregateError.prototype.name;"),
        "AggregateError"
    );
    assert_eq!(
        eval_result("globalThis.result = AggregateError.prototype.message;"),
        ""
    );
    assert_eq!(
        eval_result("globalThis.result = String(new AggregateError([]));"),
        "AggregateError"
    );
    // `toString` is inherited from `Error.prototype`.
    assert_true(
        "globalThis.result = \
         AggregateError.prototype.toString === Error.prototype.toString;",
    );
    assert_eq!(
        eval_result("globalThis.result = String(new AggregateError([1], 'x'));"),
        "AggregateError: x"
    );
    assert_eq!(
        eval_result("globalThis.result = new AggregateError([1], 'x').message;"),
        "x"
    );
    // No message argument: no own `message` (the family convention).
    assert_true("globalThis.result = !Object.hasOwn(new AggregateError([]), 'message');");
}

#[test]
fn length_is_two() {
    assert_eq!(
        eval_result("globalThis.result = AggregateError.length;"),
        "2"
    );
    // Family sanity: the standard kinds keep length 1.
    assert_eq!(eval_result("globalThis.result = TypeError.length;"), "1");
    assert_eq!(eval_result("globalThis.result = Error.length;"), "1");
    // SuppressedError's pre-existing divergence is untouched by this work.
    assert_eq!(
        eval_result("globalThis.result = SuppressedError.length;"),
        "1"
    );
}

#[test]
fn errors_snapshot_and_order() {
    assert_eq!(
        eval_result(
            "var src = ['a', 'b', 'c'];
             var e = new AggregateError(src);
             globalThis.result = e.errors.join(',') + ':' + (e.errors === src);"
        ),
        "a,b,c:false"
    );
    // Snapshot: later mutation of the source cannot change `errors`.
    assert_eq!(
        eval_result(
            "var src = ['a'];
             var e = new AggregateError(src);
             src.push('late');
             globalThis.result = e.errors.join(',') + ':' + src.join(',');"
        ),
        "a:a,late"
    );
    assert_eq!(
        eval_result("globalThis.result = new AggregateError([]).errors.length;"),
        "0"
    );
    // Holes iterate as `undefined` (the engine's array iteration).
    assert_eq!(
        eval_result(
            "var e = new AggregateError([ , 'b']);
             globalThis.result = e.errors.length + ':' + (e.errors[0] === undefined);"
        ),
        "2:true"
    );
}

#[test]
fn errors_attribute_shape() {
    assert_eq!(
        eval_result(
            "var d = Object.getOwnPropertyDescriptor(new AggregateError([]), 'errors');
             globalThis.result = d.writable + ':' + d.enumerable + ':' + d.configurable;"
        ),
        "true:false:true"
    );
    assert_true("globalThis.result = Object.hasOwn(new AggregateError([]), 'errors');");
}

#[test]
fn missing_errors_throws_type_error() {
    for src in [
        "new AggregateError();",
        "new AggregateError(null);",
        "new AggregateError(undefined);",
        "new AggregateError(5);",
        "new AggregateError({});",
    ] {
        assert_true(&format!(
            "var caught = null; try {{ {src} }} catch (e) {{ caught = e; }} \
             globalThis.result = caught instanceof TypeError;"
        ));
    }
}

#[test]
fn cause_options() {
    assert_eq!(
        eval_result(
            "var e = new AggregateError([1], 'm', { cause: 'why' });
             globalThis.result = e.cause + '|' + e.message + '|' + e.errors.join();"
        ),
        "why|m|1"
    );
    // No `cause` when the options argument is absent or lacks the key.
    assert_true("globalThis.result = !Object.hasOwn(new AggregateError([1], 'm'), 'cause');");
    assert_true("globalThis.result = !Object.hasOwn(new AggregateError([1], 'm', {}), 'cause');");
    assert_true("globalThis.result = !Object.hasOwn(new AggregateError([1], 'm', null), 'cause');");
    assert_true("globalThis.result = !Object.hasOwn(new AggregateError([1], 'm', 's'), 'cause');");
    // Prototype-inherited `cause` counts (spec `HasProperty`).
    assert_eq!(
        eval_result(
            "var Base = function() {}; Base.prototype.cause = 'proto';
             var e = new AggregateError([1], 'm', new Base());
             globalThis.result = e.cause;"
        ),
        "proto"
    );
}

#[test]
fn iterables_beyond_arrays() {
    assert_eq!(
        eval_result("globalThis.result = new AggregateError('ab').errors.join('+');"),
        "a+b"
    );
    assert_eq!(
        eval_result(
            "var s = new Set(['x', 'y']);
             globalThis.result = new AggregateError(s).errors.join('+');"
        ),
        "x+y"
    );
    assert_eq!(
        eval_result(
            "function* g() { yield 'p'; yield 'q'; }
             globalThis.result = new AggregateError(g()).errors.join('+');"
        ),
        "p+q"
    );
    // A custom `@@iterator` on an array wins over index iteration.
    assert_eq!(
        eval_result(
            "var arr = [1, 2, 3];
             arr[Symbol.iterator] = function() { var n = 0; return { next: function() {
                 return n < 2 ? {value: 'x' + n++, done: false} : {done: true}; } }; };
             globalThis.result = new AggregateError(arr).errors.join(',');"
        ),
        "x0,x1"
    );
}

#[test]
fn subclass_new_target() {
    assert_eq!(
        eval_result(
            "class MyAgg extends AggregateError {}
             var e = new MyAgg([1], 'm');
             globalThis.result = (e instanceof MyAgg) + ':' + \
                                 (e instanceof AggregateError) + ':' + \
                                 (Object.getPrototypeOf(e) === MyAgg.prototype);"
        ),
        "true:true:true"
    );
    assert_eq!(
        eval_result(
            "class MyAgg extends AggregateError {}
             var e = Reflect.construct(AggregateError, [[1], 'm'], MyAgg);
             globalThis.result = (e instanceof MyAgg) + ':' + \
                                 (Object.getPrototypeOf(e) === MyAgg.prototype);"
        ),
        "true:true"
    );
}

// -- Promise.any ------------------------------------------------------------

#[test]
fn promise_any_rejects_with_aggregate_error() {
    assert_eq!(
        eval_result(
            "Promise.any([Promise.reject('a'), Promise.reject('b')])
             .then(function() { globalThis.result = 'fulfilled'; },
                   function(e) { globalThis.result =
                     (e instanceof AggregateError) + '|' + e.name + '|' + e.errors.join(','); });"
        ),
        "true|AggregateError|a,b"
    );
    assert_true(
        "Promise.any([Promise.reject(1)])
         .then(function() {}, function(e) { globalThis.result = e instanceof AggregateError; });",
    );
}

#[test]
fn promise_any_errors_follow_input_order_not_settlement_order() {
    assert_eq!(
        eval_result(
            "var late = Promise.resolve().then(function() { throw 'p0'; });
             var early = Promise.reject('p1');
             Promise.any([late, early])
             .then(function() { globalThis.result = 'fulfilled'; },
                   function(e) { globalThis.result = e.errors.join(','); });"
        ),
        "p0,p1"
    );
}

#[test]
fn promise_any_empty_and_first_fulfilled() {
    assert_eq!(
        eval_result(
            "Promise.any([])
             .then(function() { globalThis.result = 'fulfilled'; },
                   function(e) { globalThis.result =
                     (e instanceof AggregateError) + ':' + e.errors.length; });"
        ),
        "true:0"
    );
    // The pre-existing behavior (first fulfillment wins) is unchanged.
    assert_eq!(
        eval_result(
            "Promise.any([Promise.reject('e'), Promise.resolve('win')])
             .then(function(v) { globalThis.result = v; });"
        ),
        "win"
    );
}

#[test]
fn promise_any_keeps_historical_message() {
    assert_eq!(
        eval_result(
            "Promise.any([])
             .then(function() { globalThis.result = 'fulfilled'; },
                   function(e) { globalThis.result = e.message + ':' + e.errors.length; });"
        ),
        "All promises were rejected:0"
    );
    // `String(e)` renders through the inherited `Error.prototype.toString`.
    assert_eq!(
        eval_result(
            "Promise.any([])
             .then(function() { globalThis.result = 'fulfilled'; },
                   function(e) { globalThis.result = String(e); });"
        ),
        "AggregateError: All promises were rejected"
    );
}

/// GC-safety of the build: the `errors` array and every element must
/// survive collections triggered *during* the iteration (a generator's
/// `next()` runs user JS that allocates heavily). Arms a tiny collection
/// threshold for the whole eval so any unrooted intermediate is swept.
#[test]
fn aggregate_build_survives_gc_during_iteration() {
    let mut vm = Vm::new();
    vm.heap_mut().set_gc_threshold(16);
    let src = "function* g() { \
                 yield 'p'; var junk = []; \
                 for (var i = 0; i < 200; i++) { junk.push('garbage-string-' + i); } \
                 yield junk.length > 0 ? 'q' : 'never'; \
               } \
               var e = new AggregateError(g(), 'm'); \
               globalThis.result = e.errors.join(',') + ':' + e.message;";
    vm.eval(src)
        .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"));
    vm.drain_microtasks();
    let observed = match vm.get_global("result") {
        Some(Value::Str(s)) => s.as_wtf8().to_string(),
        other => panic!("expected a string observation, got {other:?}"),
    };
    assert_eq!(observed, "p,q:m");
}
