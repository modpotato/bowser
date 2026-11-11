//! Wave-89 regression tests: task vs. microtask ordering.
//!
//! These pin the *observable* interleaving contract the HTML event loop and
//! ECMA-262 job queues impose:
//!
//! * **ECMA-262 §9.5 / HTML "perform a microtask checkpoint"**: the
//!   microtask queue is FIFO, and a checkpoint drains it *until empty* —
//!   jobs queued by running jobs run in the same checkpoint, before the
//!   next task.
//! * **HTML event loop processing model**: after each task the agent runs a
//!   microtask checkpoint, so promise/`queueMicrotask` jobs always run
//!   between two macrotasks (timers included).
//! * **HTML timer initialisation**: timers are ordered by their *due* time
//!   (task insertion order breaks exact ties), so a 0 ms timer fires before
//!   a 5 ms timer regardless of registration order.
//!
//! Every test drives one classic script through [`bowser_js::Vm`], drains
//! the event loop to quiescence, and asserts on the exact recorded order
//! string. Expected orders are derived from the specs, never from observed
//! output.

use std::time::{Duration, Instant};

use bowser_js::{Value, Vm};

/// Upper bound on how long a script may take to reach quiescence. Timers in
/// these tests are 0 ms and 5 ms, so anything near this is a hang, not
/// slowness.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

/// What one script observed, plus any errors the loop stashed.
struct Outcome {
    /// `globalThis.__log.join(',')` after the loop quiesced.
    log: String,
    /// Uncaught task errors, stringified (timer callbacks that threw).
    uncaught: Vec<String>,
}

fn eval_ok(vm: &mut Vm, src: &str) -> Value {
    vm.eval(src)
        .unwrap_or_else(|e| panic!("eval failed for {src:?}: {e:?}"))
}

/// Read `globalThis.__log` back as a string. `__log` is a real array, so
/// `join` exercises the engine's own Array builtins.
fn read_log(vm: &mut Vm) -> String {
    match eval_ok(vm, "globalThis.__log.join(',')") {
        Value::Str(s) => s.as_wtf8().to_string(),
        v => panic!("expected string log, got {v:?}"),
    }
}

/// Run the loop until no task, microtask, or timer remains. The VM never
/// blocks on a future deadline (by design), so wall-clock timers need a
/// short sleep between pumps; this mirrors the async `$DONE` drain in
/// `tests/test262.rs`.
fn drain(vm: &mut Vm) {
    let start = Instant::now();
    loop {
        vm.run_until_idle();
        if !vm.event_loop().has_pending_work() {
            return;
        }
        assert!(
            start.elapsed() < DRAIN_TIMEOUT,
            "event loop did not quiesce within {DRAIN_TIMEOUT:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Evaluate `src`, drain the loop to quiescence, then read `__log` back.
/// `src` must install `globalThis.__log = []` before scheduling work.
fn run_logged(src: &str) -> Outcome {
    let mut vm = Vm::new();
    eval_ok(&mut vm, src);
    drain(&mut vm);
    let log = read_log(&mut vm);
    let uncaught = vm
        .take_uncaught_task_errors()
        .iter()
        .map(|e| format!("{e:?}"))
        .collect();
    Outcome { log, uncaught }
}

fn assert_order(outcome: &Outcome, expected: &str) {
    assert_eq!(outcome.log, expected);
}

// ---------------------------------------------------------------------------
// Test 1: microtasks drain at the checkpoint, before any timer.
// ---------------------------------------------------------------------------

#[test]
fn microtasks_run_before_timers_and_keep_fifo_order() {
    // Registration order inside the synchronous script:
    //   reaction(p1), timer(t0), queueMicrotask(q1), timer(t1),
    //   queueMicrotask(q2), reaction(p2)
    //
    // ECMA-262 §9.5: the job queue is FIFO, so the microtask order is
    // p1, q1, q2, p2 — *not* grouped by source. HTML "perform a microtask
    // checkpoint" drains the queue completely after the script task, so
    // every one of those runs before the first timer task, and the two
    // timers then fire in insertion order (same 0 ms deadline).
    let out = run_logged(
        "globalThis.__log = [];
         Promise.resolve().then(function(){ __log.push('p1'); });
         setTimeout(function(){ __log.push('t0'); }, 0);
         queueMicrotask(function(){ __log.push('q1'); });
         setTimeout(function(){ __log.push('t1'); }, 0);
         queueMicrotask(function(){ __log.push('q2'); });
         Promise.resolve().then(function(){ __log.push('p2'); });",
    );
    assert_order(&out, "p1,q1,q2,p2,t0,t1");
}

// ---------------------------------------------------------------------------
// Test 2: a microtask that queues microtasks keeps the checkpoint going.
// ---------------------------------------------------------------------------

#[test]
fn microtasks_queued_during_the_checkpoint_run_in_the_same_checkpoint() {
    // HTML "perform a microtask checkpoint" loops until the queue is empty
    // (the *microtask queue is not empty* condition), so `b` and `c` —
    // queued by `a` while the checkpoint is draining — still run before the
    // 0 ms timer task. `b` was queued before `c` (FIFO within `a`), and both
    // are behind nothing else because `a` is the only job ahead of them.
    let out = run_logged(
        "globalThis.__log = [];
         var p = Promise.resolve();
         p.then(function(){
             __log.push('a');
             queueMicrotask(function(){ __log.push('b'); });
             Promise.resolve().then(function(){ __log.push('c'); });
         });
         setTimeout(function(){ __log.push('t'); }, 0);",
    );
    assert_order(&out, "a,b,c,t");
}

// ---------------------------------------------------------------------------
// Test 3: timers order by due time, and each timer gets a checkpoint.
// ---------------------------------------------------------------------------

#[test]
fn zero_delay_timer_fires_before_later_timer_and_checkpoint_between_them() {
    // The 5 ms timer was registered first, but HTML orders timer tasks by
    // their due time: `U` (0 ms) is due first. After `T` runs, the HTML
    // event loop runs another microtask checkpoint before the next task, so
    // `M` — queued from inside `T` — runs before the loop quiesces.
    //
    // Real wall clock: `drain` pumps and sleeps until both deadlines pass.
    let out = run_logged(
        "globalThis.__log = [];
         setTimeout(function(){
             __log.push('T');
             Promise.resolve().then(function(){ __log.push('M'); });
         }, 5);
         setTimeout(function(){ __log.push('U'); }, 0);",
    );
    assert_order(&out, "U,T,M");
}

// ---------------------------------------------------------------------------
// Test 4: a throwing task does not stop later tasks.
// ---------------------------------------------------------------------------

#[test]
fn throwing_microtask_does_not_prevent_later_microtasks_or_timers() {
    // HTML "report the exception" ends the offending job; the checkpoint
    // carries on with the rest of the FIFO queue, and the event loop then
    // runs pending tasks normally.
    let out = run_logged(
        "globalThis.__log = [];
         queueMicrotask(function(){ __log.push('m1'); throw new Error('boom'); });
         queueMicrotask(function(){ __log.push('m2'); });
         Promise.resolve().then(function(){
             __log.push('p');
             throw new Error('also-boom');
         });
         Promise.resolve().then(function(){ __log.push('p2'); });
         setTimeout(function(){ __log.push('t'); }, 0);",
    );
    assert_order(&out, "m1,m2,p,p2,t");
}

#[test]
fn throwing_timer_callback_does_not_prevent_later_timers() {
    // A timer callback throw is stashed for the embedder
    // (`Vm::take_uncaught_task_errors`) and the loop moves on: the second
    // timer still fires.
    let out = run_logged(
        "globalThis.__log = [];
         setTimeout(function(){ __log.push('T1'); throw new Error('timer-boom'); }, 0);
         setTimeout(function(){ __log.push('T2'); }, 0);",
    );
    assert_order(&out, "T1,T2");
    assert_eq!(
        out.uncaught.len(),
        1,
        "expected exactly one uncaught timer error, got {:?}",
        out.uncaught
    );
    assert!(
        out.uncaught[0].contains("timer-boom"),
        "uncaught error should carry the thrown message, got {:?}",
        out.uncaught
    );
}

// ---------------------------------------------------------------------------
// Test 5: `await` of a non-promise resumes in the next microtask tick.
// ---------------------------------------------------------------------------

#[test]
fn async_await_resumes_before_a_later_queue_microtask() {
    // `await null` is `Await(PromiseResolve(null))`: the spec's
    // `Await` → `PerformPromiseThen` enqueues the resume job *during* the
    // synchronous call, before `queueMicrotask(q)` runs. So `a-resume`
    // comes before `q`, and both come before the timer.
    let out = run_logged(
        "globalThis.__log = [];
         async function f(){ __log.push('a-start'); await null; __log.push('a-resume'); }
         f();
         queueMicrotask(function(){ __log.push('q'); });
         setTimeout(function(){ __log.push('t'); }, 0);",
    );
    assert_order(&out, "a-start,a-resume,q,t");
}
