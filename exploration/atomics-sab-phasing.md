# Atomics + SharedArrayBuffer: phased landing plan

Status: scoping document, no source edits. Snapshot: committed HEAD of this
worktree (develop line). All `file:line` citations were read in this snapshot.

Headline correction to the tasking premise: **SharedArrayBuffer is not
wholesale absent** — it ships today as a *v1 aliasing stub* of ArrayBuffer
with a shared-brand flag, correct never-detach/never-resize guardrails, and
structuredClone un-sharing. What is genuinely absent: the
`%SharedArrayBuffer.prototype%` surface (`prototype`, `byteLength`,
`growable`, `grow`, spec-legal `slice`), the shared-brand *identity* visible
to script, and the entire **`Atomics`** object (zero hits in
`crates/bowser_js/src`, verified by grep this session: `Atomics`, `isLockFree`
appear nowhere in `src/`; the only test262-side mention is `KNOWN_GLOBALS`
at `tests/test262.rs:361`). The prior test262-triage work recorded
Atomics/SAB as the largest *certain* failing cluster; in this snapshot that
report lives in another worktree (`exploration/test262-triage-snapshot.md`
was authored there, not committed here), but the claim re-verifies from
source: every `test/built-ins/Atomics/**` file throws `ReferenceError:
Atomics is not defined` today, and `tests/test262.rs:219-222` skips only
`tail-call-optimization`, so the cluster runs and fails red.

## 0. What exists on disk today (do not re-land)

Evidence inventory, so no phase re-does shipped behavior:

- **Brand flag, not identity.** `value.rs:596-603` —
  `ObjectCold::ab_shared: bool`, "true when the buffer was created by the
  `SharedArrayBuffer` constructor. `SharedArrayBuffer` aliases the
  `ArrayBuffer` implementation (same `ObjectKind::ArrayBuffer` tag, same
  byte storage — no shared-memory semantics yet)". Brand check:
  `builtin_reflect_proxy.rs:2969-2978` (`is_shared_array_buffer`).
- **Constructor.** `builtin_reflect_proxy.rs:3237-3254`:
  `sharedarraybuffer_constructor` delegates to `arraybuffer_constructor`,
  then `heap.mark_shared_array_buffer(buf)`. Doc comment: "SharedArrayBuffer
  v1: aliases the ArrayBuffer implementation. Documented gap: no actual
  shared-memory semantics."
- **Install.** `builtin_reflect_proxy.rs:6626-6633`: the SAB constructor is
  installed on `global` — and **nothing else is**: no `prototype` property
  is defined on the constructor (contrast the explicit
  `define_property_str(ab_ctor, "prototype", …)` at `:6573-6580` for
  ArrayBuffer). So today `SharedArrayBuffer.prototype` is `undefined`,
  and instances connect to `%ArrayBuffer.prototype%` via
  `new_array_buffer`'s intrinsic link (`:3138-3140`). Observable today:
  `new SharedArrayBuffer(8) instanceof SharedArrayBuffer` **throws
  TypeError** — the instance-prototype walk
  (`vm.rs:11739-11746`, `instanceof_val`) reads `ctor.prototype`, finds
  none (the property never exists on the SAB constructor; native
  functions only get `length`/`name`, `builtin_string_number.rs:451-505`,
  and the post-install `%Function.prototype%` fixup at
  `gc.rs:2823-2845` repairs the *function's own* proto, not a
  `prototype` property), and rejects the non-object. Also observable:
  `Object.prototype.toString` tags such an instance `"ArrayBuffer"`
  (the `@@toStringTag` is on `%ArrayBuffer.prototype%`, `:6607-6624`,
  which shared instances inherit).
- **Guardrails already spec-correct** (all throw TypeError with the
  brand-check idiom this plan reuses): `slice` `:3277-3281`, `transfer` /
  `transferToFixedLength` `:3380-3384`, `resize` `:3478`, `get
  maxByteLength` `:3542`, `get resizable` `:3572`, `get detached` `:3594`;
  `$262.detachArrayBuffer` is a deliberate no-op on shared buffers
  (`:3050-3055`, with the pinned test at `:9972-10051`).
- **structuredClone un-sharing is already done and spec-correct** (HTML
  StructuredSerialize records data only; deserialize yields a fresh
  non-shared ArrayBuffer): `bindings_url.rs:951-981`, bytes copied not
  aliased, test `shared_buffer_clone…` at `:2262-2336`.
- **test262 scoring surface**: `Atomics` and `SharedArrayBuffer` are both
  already in `KNOWN_GLOBALS` (`tests/test262.rs:361,388`) — the key-set
  scrub treats both as builtin names whose absence is fine but whose
  *addition* will be validated. Adding the real `Atomics` global later
  needs no harness change.

## 1. The data model, and the single biggest engine obstacle

Storage today is inline object storage, owned by the one GC wrapper object:

- `value.rs:585` — `ObjectCold::bytes: Option<Box<[u8]>>`; doc: bytes
  "Live in the cold box so the collector frees it with the object; it holds
  no GC handles, so tracing skips it" (`:576-578`).
- Views alias the *wrapper*, not the store: `ObjectKind::TypedArrayView {
  buffer: Gc<Object>, … }` (`value.rs:426-431`); the tracer follows the
  buffer edge (`gc.rs:747-755`, `drain`: `TypedArrayView { buffer, .. } |
  DataView { buffer, .. } => push_value(buffer)`).
- Element ops resolve to that box one byte at a time:
  `buffer_get_byte`/`buffer_set_byte`
  (`builtin_reflect_proxy.rs:2984-2998`) via `Heap::object_bytes` /
  `object_bytes_mut` (`gc.rs:2960-2977`).

So: two views over one buffer already alias correctly (writes through one
view are visible through the other — the phase-1 "aliasing" acceptance
criterion is *already true* for the view/wrapper topology). The genuine
"shared backing store" question is: **can one backing store outlive its
ArrayBuffer wrapper and be shared between wrappers (or heaps)?** Today, no,
structurally:

- **The store's lifetime is the wrapper's.** The slot reclaimer drops the
  dead `Object` in place — `gc.rs:996-1001` `reclaim_object_slot` — which
  is what frees the boxed bytes. There is no pinning, no external-store
  registry, no finalization protocol for outliving data.
- **Handles cannot cross heaps.** `gc.rs:61-62` (module doc, "Safety
  contract"): "Handles never escape the single-threaded evaluation that
  owns the heap, so this is upheld by construction today." Cross-heap use
  panics: `check_gc` → `check_heap` (`gc.rs:2028-2031`); `Heap` identity is
  a process-unique id (`gc.rs:2010`, `Heap::id`).
- The one sanctioned weak-observation hook is `PostSweepHook`
  (`gc.rs:1357-1365`): runs post-sweep with a liveness predicate over raw
  addresses; the web-API wrapper-identity cache already uses it to evict
  entries whose wrappers died.

**Decision for this plan:** phases 1–3 need *none* of that machinery. In a
single-threaded engine, spec-conformant SharedArrayBuffer does not require
a store that survives its wrapper or crosses threads: every observable
requirement (`IsSharedArrayBuffer` brand, never detach, `grow`, Atomics
validation, waiters keyed by buffer identity) is expressible with the
existing inline store. The collector-visible obstacle is real but is only
*load-bearing for actual agents* (thread-per-agent, one `Heap` per agent)
— the same `gc.rs:61-62` single-heap contract that would need to change is
the one that already blocks `WeakRef`-style cross-heap tricks. When agent
support someday lands, the bridge is already sketched by existing
precedent: a Rust-side store table (`Mutex<HashMap<StoreId, Arc<…>>>`),
hidden store-id ints on the JS wrapper (the bindings_idb hidden-key
pattern), `Arc` handles never stored as raw `Gc`, and a `PostSweepHook`
evicting stores whose wrappers died — as `gc.rs:1365` notes, hooks already
exist "to evict weak references (the web-API wrapper-identity cache in
`bindings.rs` holds weak values and drops entries whose wrappers did not
survive)". That bridge is **out of scope** for this plan and is recorded
here only to keep phase 1 from building speculative machinery.

## 2. Element access today, and what Atomics actually requires

Resolution path (the path Atomics must reuse and harden):

- VM indexed access compiles to `Op::GetElem`/`SetElem`
  (`opcode.rs:35-38, 107`) and lands in `get_prop_val` /
  `set_prop_val`; the typed-array exotic branch is a kind-tag compare plus
  delegation: `vm.rs:10094-10098` (get), `:10374-10382` (set:
  `typed_index_set(heap, o, i, value)`), plus the `super` variants
  `:11092`, `:11148`.
- `typed_index_get` (`builtin_reflect_proxy.rs:4059-4079`) /
  `typed_index_set` (`:4087-4109`): `typed_array_parts` →
  `typed_array_resolve` → `elem_get`/`elem_set`.
- `typed_array_resolve` (`:3676-3703`) recomputes the addressable element
  count: detached ⇒ `None`; length-tracking views recompute from the
  buffer's *current* length; fixed-length views go OOB when the buffer
  shrank. This is exactly the machinery Atomics must consult — with the
  opposite failure policy (throw `RangeError`, see risks).
- `elem_get` (`:3931-3961`) assembles little-endian bytes one
  `buffer_get_byte` at a time; `elem_set` (`:4038-4051`) converts via
  `elem_bytes` — full `ToNumber`/`ToBigInt` (`:3963-4034`) — *then* writes
  the byte loop, silently ignoring out-of-range targets
  (`buffer_set_byte`, `:2991-2998`).

**Reentrancy analysis (the honest "atomicity" question).** With one thread
there are no data races; the real hazard is op-level interleaving via
user code. Current order in `typed_index_set`: *bounds resolve → ToNumber
hooks → byte write*, and the write re-reads nothing — after a `valueOf`
hook re-enters the engine (and, on a resizable buffer, resizes it), the
pending write lands via the silently-clamping `buffer_set_byte`. Memory
safety holds (no unwrap, byte-index clamped), but spec-exactness does not:
the store is *split* conversion/write and the addressable-set snapshot is
stale by the time bytes move. For plain element writes the divergence is
unobservable-in-practice (OOB writes are ignored either way); for
Atomics it is **observable and must be fixed in phase 2**: `Atomics.*`
specs validate the index, run value conversion hooks, then perform the
access — so the access itself must re-resolve after the conversion (or the
conversion before the validation, per the current spec order for each op —
pin the order per op from the spec, don't assume). The fix is cheap
because SAB can never detach, and in phase 1 cannot `grow` mid-hook
either (grow is a single Rust-side `Vec` swap — `set_array_buffer_bytes`,
`gc.rs:3012-3016` — with no allocation between conversion and write once
phase 2 sequences it). Single-threaded execution additionally gives the
memory-ordering claim for free: all Atomics ops occur in one total order
(the bytecode stream), so seq-cst is vacuously satisfied — the doc user
should not promise hardware semantics that a single thread cannot falsify
and cannot exploit.

## 3. Atomics surface inventory

Namespace object (`Atomics` is a namespace exotic object — non-extensible,
null prototype, non-configurable members, `@@toStringTag "Atomics"`;
`ObjectKind::Ordinary` + `extensible=false` + `set_prototype(Null)`
suffices, no new kind tag needed):

| Member | Notes / reuse |
|---|---|
| `Atomics.load(ta, i)` | `typed_array_parts` + resolve → `elem_get`; shared-brand required |
| `Atomics.store(ta, i, v)` | `elem_bytes`-style conversion + byte write; returns `v` **as converted** |
| `Atomics.add/sub/and/or/xor/exchange` | read-modify-write; all four conversions already exist in `elem_bytes` per kind |
| `Atomics.compareExchange(ta, i, expected, replacement)` | returns *old* value; both values converted first |
| `Atomics.isLockFree(n)` | honest: `true` for 1, 2, 4, 8 (element widths the engine minds); no lock exists, so lock-free is literally true |
| int types | `Int8/Uint8/Int16/Uint16/Int32/Uint32` **+ `BigInt64/BigUint64`** — `TypedArrayKind` already carries both (`value.rs:463-465`), `ToBigInt` already exists (`to_bigint`, `builtin_reflect_proxy.rs:3813-3858`) |
| `Atomics.wait(ta, i, v, timeout)` | see §4; validation errors (non-shared ⇒ TypeError) land here |
| `Atomics.notify(ta, i, count)` | waiters-table wake; count-of-woken return |
| `Atomics.waitAsync` | same args as wait; returns `{ async: true, value: promise }` — the one genuinely functional piece single-threaded (§4) |
| timeout semantics | `ToNumber` (NaN → 0⇒immediate timeout check; −∞ → 0, +∞ ⇒ unbounded); never spins the host thread beyond the harness budget |

Validation rules that must be encoded once and shared by all members
(this is where test262 earns its keep):

1. receiver must be a `TypedArrayView` (a DataView is *not* accepted —
   brand on the kind tag, not `isView`);
2. `ab_shared()` must be true — a non-shared buffer is a TypeError,
   never silently accepted (today nothing consults the brand on the
   element path, so this check is new);
3. element type must be integer or bigint — `Float32Array` ⇒ TypeError;
4. index validation via the *post-conversion* `typed_array_resolve`
   count — out-of-bounds ⇒ **RangeError**, unlike element access whose
   OOB reads/writes are `undefined`/no-op (the trap most likely to be
   missed; see risks).

## 4. The primitives already in place for wait/notify

The park primitive belongs in a thread-local per-`ContextId` host — the
established pattern (`bindings_idle.rs:141-160`: `IdleHost` keyed by
ContextId in a `thread_local!` `TimerIdMap`, JS callback objects held on a
global-attached holder object, never as Rust-side `Gc` roots; the module's
GC-discipline rationale is the precedent to cite in the new module's docs).
Everything wait/notify needs already exists in the engine:

- **Timers with cancelation:** `EventLoop::set_timeout` returns a
  `TimerId`; `clear_timeout` cancels (`event_loop.rs:294-302`); the
  one-shot-rescheduled-as-macrotask budget behavior
  (`event_loop.rs:443-455`) is the precedent for "due but deferred" work.
- **Pump control:** `run_until_idle`
  (`event_loop.rs:418`: "Timers whose deadlines are in the future are
  left pending; the loop never blocks") and `run_with_task_budget`
  (`:425-435`, "can never spin this forever") — the anti-livelock tool.
  A *blocking* `Atomics.wait` must go through the embedder's pump
  (`bowser_app`), never the bare loop; scope decision below.
- **Deterministic clocks:** `EventLoop::with_clock(Rc<dyn Clock>)`
  (`:244-246`) with `FakeClock` — waiter timeout and ordering tests can be
  exact, no sleeps.
- **Re-entrant callbacks:** `JsInvoker::call` takes `&self` and is
  documented re-entrant (`bindings.rs:290-296`).

### Waiter-cell design (phase 3)

- **Waiters table, single-threaded:** a `thread_local!`
  `TimerIdMap<WaitCell>` per ContextId host (the `IdleHost` shape). No
  locks: in phases ≤3 there is one thread of execution, so **nothing can
  concurrently notify** — the table is only mutation-safety bookkeeping,
  not synchronization.
- **Key:** `(heap_id, buffer slot address, byte index)`. Buffer identity
  is the stable slot address (`gc.rs:5`: "Individual allocations are
  never moved"); pairing with the heap id keeps the key honest under
  address reuse across heaps (`gc.rs:2010 Heap::id`, `:2028 check_gc`).
  Index in the key enforces the spec rule that wait cells are per
  location, not per buffer.
- **Timeout budget:** `Atomics.wait`'s `timeout` (ms) maps to one
  `set_timeout` deadline; on fire, the cell resolves `"timed-out"`.
  `notify` scans cells keyed by `(buffer, index)` — `count` caps wakeups,
  returns the woken count (0 when none waited, which per spec is *not*
  an error).
- **Scope decision — the division the phases hinge on:**
  - `Atomics.notify` + a waiters-table *grammar* (cells exist, notify
    returns real counts, timeout cells resolve) ship in phase 3 with
    **`Atomics.wait` limited to `timeout: 0`-style polls plus the
    `"timed-out"` Fast path** and a *documented divergence* for the
    blocking case: with no concurrent thread there is nobody to notify,
    so a real block would deadlock the page by construction. The honest
    phase-3 surface: `wait` with `timeout >= 0` returns `"timed-out"`
    deterministically (after checking the location value — the spec
    still requires reading the current value and comparing before
    any block; this must be preserved), and `wait` with no timeout
    (unbounded) throws a `TypeError` explaining the engine has a single
    agent. (Chrome parity note: blocking `wait` is disallowed on the
    main thread in browsers — `TypeError` there too — so for the *page*
    the divergence is only ever exercised by dedicated workers with
    cross-thread agents, which the engine does not have.)
  - `Atomics.waitAsync` is where single-threaded *semantics* can be
    fully real: resolve the returned promise via the microtask queue
    (which exists; `event_loop.rs:283` `queue_microtask`, `Task::PromiseJob`
    at `:88`). A phase-3.5
    stretch: `waitAsync` + `notify` can pass genuine test262 loops that
    co-host both parties on one thread as long as neither actually
    blocks. Cost is a resolution-token object; treat as optional.
- **Teardown:** a `remove_*_context` mirroring `remove_idle_context`
  (`bindings_idle.rs:266`) clears cells when the ContextId dies, and the
  same one-line deregistration in `bindings.rs remove_context`. New
  module must NOT store `Gc` handles in Rust tables (scratchpad GC
  discipline: the idb island proved the holder-object pattern).

## 5. File layout and install points

Per AGENTS.md conventions and the wave-88 island pattern (new files own
themselves; `bindings.rs` gains only call sites; whole-file owners never
edit `builtin_reflect_proxy.rs` non-additively):

| Piece | File | Kind |
|---|---|---|
| SAB constructor split from AB (own `new_shared_array_buffer`, `%SAB.prototype%`, `byteLength`/`growable`/`grow`/`slice`/`@@species`/`@@toStringTag`) | `crates/bowser_js/src/builtin_sharedarraybuffer.rs` **NEW** (~700 LOC + tests) | builtin; installed from `builtin_reflect_proxy::install_inner` (one additive block beside the existing `:6626-6633` SAB install; alternatively installed from `vm.rs install_builtins` — prefer the former: one intrinsic family, one module) |
| `Atomics` namespace + all members | `crates/bowser_js/src/builtin_atomics.rs` **NEW** (~1400 LOC + tests) | builtin, no DOM deps; installed from `install_builtins` right after `builtin_reflect_proxy` (it needs `heap.arraybuffer_prototype`-era intrinsics? no — only the brand helpers, which live in `builtin_reflect_proxy` and must be exported `pub(crate)`) |
| waiter host (phase 3) | inside `builtin_atomics.rs` | thread-local host, same file — it is the only consumer |
| test262 `$262.agent` | `builtin_reflect_proxy.rs::install_test262_helpers` extension (**additive**, ~80 LOC) + harness `UNSUPPORTED_FEATURES`/skip logic if needed | harness-only, gated like `$262` today |
| tests | `crates/bowser_js/tests/w??_atomics.rs` new integration test file(s) + in-module `#[cfg(test)]` units | `--lib` filterable, per the ARG_ORDER lesson |

Wiring delta (the only edits to existing files, all additive):

- `lib.rs`: two `mod` lines (alphabetical: `builtin_atomics` before
  `builtin_collections`; `builtin_sharedarraybuffer` after
  `builtin_regexp`).
- `builtin_reflect_proxy.rs`: export the three brand helpers
  `is_shared_array_buffer`, `is_array_buffer`, `array_buffer_length`
  `pub(crate)` (currently private, `:2962-2982`); *replace* the SAB
  install block `:6626-6633` with a call into the new module. This is a
  whole-file-owner-style edit to a 10k-line file — do it as the LAST
  step of phase 1 with a dedicated commit, so any breakage bisects.
- `vm.rs::install_builtins`: add `crate::builtin_atomics::install(heap,
  global)?;` after `builtin_reflect_proxy::install`
  (`vm.rs:15836-15845`).
- No value.rs/gc.rs changes in phases 1–2. Phase 3 adds zero gc.rs
  surface; the host is self-contained.
- test262 `KNOWN_GLOBALS` already lists both names
  (`tests/test262.rs:361,388`) — nothing to do.

## 6. Phases (each lands green; gates: fmt, clippy -D warnings, filtered `--lib` tests)

### Phase 1 — real SAB data model (no threads): ~750 LOC

Deliverable: a `SharedArrayBuffer` that is a *genuine brand*, not an
ArrayBuffer subclass in observable identity, sharing zero spec surface
with ArrayBuffer beyond internal storage mechanics.

- `new SharedArrayBuffer(len, {maxByteLength})`: growable iff options
  present (mirror `parse_max_byte_length` shape, but the flag becomes
  `ab_shared + ab_max_byte_length` semantics — growable, never
  "resizable").
- `%SharedArrayBuffer.prototype%`: own object, `@@toStringTag
  "SharedArrayBuffer"`, `byteLength` getter, `growable` getter, `grow(n)`
  (validates `n <= maxByteLength`, zero-fills the extension — same
  `Vec` swap path `set_array_buffer_bytes`, `gc.rs:3012-3016`),
  `slice` (SAB-legal; species via `SharedArrayBuffer[Symbol.species]`),
  `maxByteLength` getter. Prototype's proto = `%Object.prototype%`
  (spec) — NOT `%ArrayBuffer.prototype%`; this is the observable
  identity fix.
- Detach rules documented + tested: `ab_shared ⇒ detach is no-op`
  (already true), `transfer`/`resize`/`resizable`/`detached` getters
  unchanged (already TypeError on shared).
- Species: `SharedArrayBuffer[Symbol.species]` + subclass prototype
  via `active_new_target()` — the machinery already exists
  (`arraybuffer_constructor` `:3226-3233`).
- **Acceptance:** cross-view aliasing tests (write via `Uint8Array`,
  read via `Int32Array` over same SAB — reuses the already-true
  wrapper-aliasing, now pinned); `x instanceof SharedArrayBuffer`;
  `Object.prototype.toString` → `"SharedArrayBuffer"`; grow visible to
  length-tracking views through existing `typed_array_resolve` (no
  change needed — length-tracking already recomputes); grow past max
  ⇒ RangeError; grow invalidates fixed-length views per resolve rules.
- Risks: (r1) anything reading `heap.arraybuffer_prototype` on SAB
  instances — audit `new_array_buffer:3138` gets a *shared* variant
  taking the SAB proto; (r2) `%SAB.prototype%` absent from
  `heap`-intrinsics list is fine (no other module needs it yet).

### Phase 2 — Atomics ops, honest ordering claim: ~1500 LOC

- The whole non-wait surface (§3) except `wait`/`waitAsync`/`notify`/
  `isLockFree`? No: `isLockFree` ships here (pure), `notify` ships here
  returning 0 (legal — nobody waits), `wait` throws the phase-3
  documented divergence. This maximizes green test262 surface while
  keeping each commit compile-clean.
- All ops through a single `fn atomics_access` skeleton: brand-check →
  type-check → `ToIndex`/`ToBigInt`-conversion (`elem_bytes` reuse) →
  **re-resolve** addressable count → RangeError if OOB → RMW/ store.
  The re-resolve-after-conversion is the reentrancy fix from §2; for
  non-growable SAB it is also the *only* sound order, because a
  `valueOf` could grow a growable SAB mid-op.
- Documented memory-ordering claim (module docs, verbatim intent):
  single-threaded ⇒ the global order of all Atomics operations is the
  bytecode execution order, a total order; seq-cst is vacuously
  satisfied; no fences emitted. Do NOT claim hardware semantics.
- Tests: conversion-hook interleavings (grow mid-`add` via `valueOf`),
  OOB ⇒ RangeError table, float-acceptance ⇒ TypeError,
  non-shared ⇒ TypeError, bigint ops, `store` returns converted value.
- Risk: (r3) spec order pitfalls — e.g. `compareExchange` converts
  `expected` *before* `replacement`; `validate` order (`ToInt32` on
  index) happens after the brand checks. Take the order from
  ECMA-262 §25, not from intuition; pin each with a test.

### Phase 3 — wait/notify event-loop integration: ~500 LOC

- Waiter host per §4; `wait` semantics: validate → compare current
  value → if different return `"not-equal"` (this part is fully real) →
  else if timeout > 0 map to FakeClock-able timer + return
  `"timed-out"` → else throw the single-agent TypeError. `notify`
  wakes cells, returns count (0 until agents exist: still correct).
- `waitAsync`: stretch goal; microtask-resolved promise satisfies
  `waitAsync` without agents for the non-blocked cases.
- Acceptance: `"not-equal"` paths exact; notify-count 0; teardown
  hygiene (no hang at `run_until_idle` with a pending cell — cell
  timers must be real timers so the loop sees them, or dropped on
  context removal); FakeClock tests for timeout edge (0, NaN, −∞,
  huge).
- Risk: (r4) a wait cell holding the *callback* as a Rust `Gc` —
  forbidden (idb lesson); keep JS-side holder object only.

### Phase 4 — test262 agent dedup harness: ~600 LOC + harness policy

- What the runner requires for the Atomics suite: `$262.agent` —
  `start(script-code)` (spawn worker realm), `broadcast(sab, name)`,
  `broadcastHelper?`, `getReport`, `sleep`, `leaving`, plus
  `$262.agent.safeBroadcast` etc. per current harness (`harness/
  atomics.js` + `test/built-ins/Atomics/**` helpers). Today
  `install_test262_helpers` installs ONLY `$262.detachArrayBuffer`
  (`builtin_reflect_proxy.rs:3060-3099`, grep confirms no other
  member), so this is the bulk of phase 4.
- Two honest options: (a) skip-with-reason `"agents unimplemented"` via
  `UNSUPPORTED_FEATURES += ["SharedArrayBuffer"?, "Atomics.wait"…]` —
  too blunt: it would skip the ~70% of Atomics tests that need no
  agents. (b) implement single-agent semantics: `agent.start` queues
  the script as a *real EventLoop macrotask with its own realm* —
  realms exist (`vm.rs` realm machinery, `createRealm` gap noted in
  the triage snapshot), `getReport` drains a report queue, and
  broadcast/waitAsync make two-party tests work whenever the test is
  morally single-threaded. Estimate: (b) is a ~600-LOC harness island;
  score gain: turns the cluster from ~0% to passing the no-agent
  subset (~40% of the cluster by file-count triage in the snapshot's
  spirit) — recommend (b) only for the non-wait member tests, and
  keep agent-dependent `wait` tests on the skip list with a precise
  reason until a threaded agent story exists.
- The `UNSUPPORTED_FEATURES` mechanism is feature-name-keyed off
  frontmatter (`tests/test262.rs:2756-2764`); Atomics test files
  carry `features: [Atomics, SharedArrayBuffer]` — a *skip* would
  take whole files, so prefer no new skip entries; let tests fail
  and triage with `TEST262_FILTER` until phase 4 lands.

## 7. Risks & spec traps (consolidated)

1. **Non-shared view rejection banality** — easiest to get wrong in
   the *other* direction: today the brand is never consulted on element
   paths, so a plain `Uint8Array` over an ArrayBuffer must throw at
   Atomics even though every internal type test would accept it.
   The single brand-check op skeleton (§6 phase 2) plus one test.
2. **OOB ⇒ RangeError, not undefined** (element semantics differ from
   Atomics semantics across the board: validate-then-throw vs
   read-then-ignore).
3. **Length tracking after grow** — fixed-length views created pre-grow
   must show `undefined` at new indices (typed_array_resolve already
   handles past-end as OOB; grow preserves length-tracked views.
   Both behaviors already exist; the trap is writing new logic).
4. **`store` returns converted**, `compareExchange` returns old;
   `add`-family return old-after-op or new? (old value read-modify —
   spec: returns the *old*) — pin all return values by test.
5. **Species on grow/slice:** grow returns the *delta-boolean*;
   slice honors SAB species. Subclassing rules are the test262
   favorite.
6. **Index conversion `ToIndex`** (not ToInteger) for `i`, and
   `validateIntegerTypedArray` rejects `length-tracking` views? No —
   they are accepted unless OOB; re-check the spec line for the
   "length-tracking view of growable" edge before coding; the harness
   has tests for exactly this.
7. **Reentrancy via `valueOf` on growable SAB mid-op** (§2) — the only
   phase-2 correctness bug the *engine* (not the bindings) must own.
8. **GC:** zero new GC surface in phases 1–3 by design. The only GC-
   adjacent rule: never hold `Gc` in Rust tables (holder-object
   discipline), and the SAB proto must be a traced intrinsic if any
   other module later needs it.
9. **test262 `KNOWN_GLOBALS`** already contains both names — adding
   them changes the baseline key set, which the epoch machinery
   treats as "rebuild", not failure — but note it in the commit
   message to avoid confusion in triage logs.

## 8. Open questions for the maintainer (no action in this doc)

- Should blocking `wait` ever be exported to the *page* global? Chrome
  says no on main thread; recommend matching ChromeTypeError until
  workers exist.
- A future thread-per-agent story changes §1's decision (outlive-wrapper
  stores, `Arc` stores, `PostSweepHook` eviction). The design here is
  deliberately shaped so phase 1–3 code needs zero rework in that
  future: the JS-visible surface is identical; only the Rust-side
  storage indirection swaps.
- `Atomics.pause`/`Atomics.thaw`? Rust TC39 — not stage-4-relevant
  today; skip unless the test262 snapshot demands it.
