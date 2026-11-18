# Temporal: gap audit, minimum viable surface, and landing sequence

Status: scoping document, docs-only. No source edits, no commits. All
`file:line` citations were read in this worktree snapshot (branch
`develop`, HEAD `a907eaf` "dom/js: wire real DOM mutations into
MutationObserver records"). Two untracked paths pre-exist and are not mine:
`.playwright-mcp/` and `crates/bowser_js/src/bindings_dataview.rs`.

Scope: what the engine would have to grow to ship the **Temporal** proposal
(ECMA-262 Stage 3), the smallest slice that is worth building first
(`Temporal.Now` + `PlainDate` + `PlainDateTime` + `Duration` arithmetic),
and an ordered implementation plan with the concrete edit sites each phase
touches.

---

## 0. Headline

**Temporal is completely absent — not stubbed, not aliased, not partially
present.** Verified by fixed-string grep across `crates/`:

```
Temporal        : 0      PlainDate    : 0      PlainDateTime : 0
PlainTime       : 0      Duration     : 0 *    Instant       : 0
ZonedDateTime   : 0      Calendar     : 0      TimeZone      : 0
toTemporalInstant: 0     epochNanoseconds: 0   getISOFields  : 0
```

\* `Duration` matches 533 lines but every one is `std::time::Duration`
(`crates/bowser_js/src/animation.rs:155`,
`crates/bowser_js/src/event_loop.rs:39`); `Instant`'s 119 hits are all
`std::time::Instant`, not `Temporal.Instant`. The two `Temporal` substring
hits in `vm.rs` (`:6492`, `:6747`) are the words "temporal dead zone" in
doc comments about `let`/`const` TDZ — unrelated.

There is also **no `Intl`** to lean on, and the engine says so itself:
`crates/bowser_js/src/builtin_date.rs:32` ("fixed en-US format; there is no
`Intl`"). `Intl` has zero implementation hits anywhere in `crates/`.

So this is a from-scratch builtin family, not a gap-fill. That is good news
for planning: nothing to un-break, nothing to stay compatible with.

---

## 1. What exists that a Temporal layer can reuse

The engine already contains most of the *arithmetic* Temporal needs. What
it lacks is the *API*, the *nanosecond time model*, and the *duration
type*. Concretely:

### 1.1 Civil-calendar math (present, private)

`crates/bowser_js/src/builtin_date.rs` holds Howard Hinnant's
days↔civil conversions in exact integer arithmetic:

- `days_from_civil(year, month, day) -> i128` — `:104`. Doc at `:102-103`
  states "`i128` internally so no year overflows". Exactly the range
  Temporal's ISO calendar needs (±271821 years).
- `civil_from_days(z) -> (year, month, day)` — `:115`, the inverse.
- `is_leap_year` — `:128`; `days_in_month(y, m)` — `:132`.
- `make_day(year, month, date) -> i128` — `:149` (spec `MakeDay`, rolls
  out-of-range months into the year).
- `split_fields(t) -> DateFields` — `:176` (year/month/day/weekday +
  hour/minute/second/ms, exact for `|t| <= 8.64e15`).
- `time_clip(t) -> f64` — `:82`, the spec `TimeClip` (NaN/out-of-range →
  NaN).
- `MS_PER_DAY: f64 = 86_400_000.0` — `:55`.

These are all **private to the module** (no `pub`, no `pub(crate)`). A
Temporal module needs four of them promoted (`days_from_civil`,
`civil_from_days`, `is_leap_year`, `days_in_month`) — a mechanical,
zero-risk change, no logic movement.

### 1.2 BigInt (present, first-class, and already has arithmetic)

Temporal's `Instant` is defined on **nanoseconds since the epoch**, range
±8.64e21. That exceeds `Number`'s exact-integer range (2^53 ≈ 9.007e15) by
six orders of magnitude, so `epochNanoseconds` must be a `BigInt`. The
engine has that:

- `Value::BigInt(Gc<BigInt>)` — `crates/bowser_js/src/value.rs:124`,
  the `BigInt { negative: bool, digits: Vec<u32> }` struct at `:390`
  (sign + base-2^32 magnitude, LSW first).
- Full `pub(crate)` arithmetic in
  `crates/bowser_js/src/builtin_string_number.rs`: `bn_cmp` `:1190`,
  `bn_neg` `:1206`, `bn_add` `:1218`, `bn_sub` `:1231`, `bn_mul` `:1236`,
  `bn_divmod` `:1243`, `bn_shl` `:1279`, `bn_shr` `:1285`; conversions
  `bn_to_f64` `:935`, `bn_parse` `:948`.
- Heap allocation `Heap::alloc_bigint(negative, digits)` —
  `crates/bowser_js/src/gc.rs:2861`.

**One wrinkle worth knowing before Phase 5.** Decimal *rendering* of a
`BigInt` exists three times in the crate, all private: `bigint_to_decimal`
at `crates/bowser_js/src/builtin_object_array.rs:579` (digits form),
`crates/bowser_js/src/builtin_reflect_proxy.rs:3893` (`Gc<BigInt>` form),
and `crates/bowser_js/src/bindings_storage.rs:1159` (digits form). None is
`pub(crate)` — grep for `pub(crate) fn bigint_to_decimal` returns 0 hits.
`Temporal.Instant`'s `epochNanoseconds` getter needs exactly this, so
Phase 5 should **promote** the `Gc<BigInt>` version at
`builtin_reflect_proxy.rs:3893` (it takes the handle the getter already
holds, so no conversion is needed) rather than writing a fourth copy.

**Design consequence:** internal Temporal arithmetic should be `i128`
nanoseconds (range ±1.7e38, comfortably covers ±8.64e21) and only convert
to `BigInt` at the JS boundary. That keeps every hot path branch-free of
heap allocation and confines `BigInt` to `epochNanoseconds` /
`fromEpochNanoseconds`. `i128` is already the house style here
(`builtin_date.rs:104-126`).

### 1.3 The object/branding toolkit

Every one of the ~20 binding islands in this crate uses the same recipe,
and Temporal is just another customer of it:

| Need | Facility | Evidence |
|---|---|---|
| Unforgeable-ish per-instance state | hidden `"\u{0}bowser:…"` data properties | pattern: `bindings_blob.rs:160-164`, defined by `def_hidden` `:744` |
| Brand check | probe the hidden key | `bindings_blob.rs:916-917` |
| Install a method | `def_native` / `define_native` | `bindings.rs:6174`, `builtin_string_number.rs:499` |
| Install a getter | `def_accessor` | `bindings.rs:6246` |
| Install a constant | `define_const` (non-writable/-enum/-config) | `builtin_string_number.rs:584` |
| Native function object | `new_native_function` | `builtin_string_number.rs:451` |
| Symbol-keyed method (`@@toStringTag`) | `define_native_key` / `define_property` + `well_known_symbol` | `builtin_string_number.rs:530`, `gc.rs:1978` |
| Root across an allocating window | `with_temp_root` / `Heap::protect` | `bindings.rs:6267`, `gc.rs:2474` |
| Mark a native as a constructor | `Heap::mark_native_constructor` | `gc.rs:2062` |
| Read `new.target` | `vm::active_new_target()` | `vm.rs:367` |
| Receiver → context | `apis_rc(this)` reading `CTX_KEY` | `CTX_KEY` `bindings.rs:164`, `web_apis` `:525` |
| Throw a TypeError | `err_type(msg)` | `bindings.rs:6979` |
| WebIDL `DOMString` coercion | `arg_to_string` | `bindings.rs:7038` |
| `ToPrimitive` with a hint | `to_primitive_with_hint` | `builtin_object_array.rs:635` |
| `Object.prototype.toString` tag | `@@toStringTag` read as a **data** property | `builtin_object_array.rs:4643-4657`, tag match `:4662` |

The last row matters: the tag hook is consulted as a data property (accessor
tags are a documented v1 gap, `:4645-4648`), so
`[object Temporal.PlainDate]` works by defining an ordinary
`@@toStringTag` **data** property on each prototype — no engine edit.

### 1.4 A clock

- `Date.now()` wall clock: `now_ms()` `builtin_date.rs:200` via
  `SystemTime::now().duration_since(UNIX_EPOCH)`. `Duration::subsec_nanos()`
  is available, so **nanosecond wall-clock reading needs no new dependency**.
- Monotonic per-context clock: `WebApis::time_origin: Instant`
  (`bindings.rs:2351`), exposed as `web_apis_now_ms(ctx)`
  (`bindings.rs:4492`) and `wall_clock_ms()` (`:9499`).

`Temporal.Now.instant()` wants wall-clock ns (the former); `Now.plainTimeISO()`
is also wall-clock. The monotonic origin is *not* what Temporal wants — it
is a `performance.now()`-style origin, not an epoch. Do not conflate them.

### 1.5 Test templates

- In-module unit tests: `builtin_date.rs` has 10 `#[test]`s driven purely
  through `Vm::new().eval(...)` in a `mod tests` at `:1284` (helpers
  `eval` `:1288`, `str_val` `:1296`, `num` `:1304`, `throws_instance`
  `:1319`). This is the right home for calendar-arithmetic tables.
- Cross-crate integration tests: `crates/bowser_js/tests/w90_aggregate_error.rs:1-40`
  is the current template — `Vm::new()`, `eval`, `drain_microtasks`,
  observations stashed on `globalThis` and read back with `get_global`.
  `crates/bowser_js/tests/w36_..`–`w90_..` are the naming convention; a
  Temporal wave would add `tests/w94_temporal.rs`.

---

## 2. What is genuinely missing (the gap list)

Ordered by how much of the surface it blocks. Each row is a real
impediment, not a "nice to have".

### 2.1 A nanosecond time model

`Date` carries **milliseconds in an `f64` inside the object tag**:
`ObjectKind::Date { value_bits: u64 }` — `crates/bowser_js/src/value.rs:417`,
read/written by `date_slot` `builtin_date.rs:382` and `set_time_value`
`:390`. Resolution is 1 ms, range is TimeClip's ±8.64e15 ms.

`Temporal.Instant` needs 1 ns resolution and ±8.64e21 ns. That is
**three decimal digits finer and six orders wider**. There is no way to
ride on `ObjectKind::Date`; Temporal needs its own storage. Nowhere in the
crate is there any nanosecond quantity — grep for `nanosecond` across
`crates/` returns only `wpt_driver.rs:549` (a comment about pixel compare
tolerance), `test262.rs:316` (a timing bucket), and `pool.rs:692` (a race
comment).

### 2.2 No duration type, and no ISO 8601 duration parser

Grep for `P1D` / `PT` / `iso_duration` / `'P' =>` across `crates/` = 0
hits. The only duration-ish parser in the tree is
`transition::parse_time` (`crates/bowser_js/src/transition.rs:124`), which
handles exactly `<number>ms` and `<number>s` (plus `"0"`) and nothing else —
CSS `<time>`, not ISO 8601.

`Temporal.Duration.from("P1Y2M3DT4H5M6.789S")` needs a real
`P[nY][nM][nW][nD][T[nH][nM][nS]]` parser with fractional seconds extended
to 9 digits (milli/micro/nano). Nothing to reuse.

### 2.3 No rounding-mode machinery

Grep `halfExpand`, `halfEven`, `RoundingMode` across `crates/` = 0 hits.
Temporal's `until`/`since`/`round`/`total` are all defined in terms of a
`roundingMode` (`ceil`, `floor`, `trunc`, `halfExpand`, `halfEven`,
`halfTrunc`, `halfCeil`, `halfFloor`, `expand`) plus a `roundingIncrement`
and a `smallestUnit`. Every one of those results must be spec-exact, and
several prose algorithms (`RoundNumberToIncrement`,
`RoundDuration` step 8 onward) differ only in a sign-conditional. This is
new code, small but fiddly, and it is a hard dependency of the
"duration arithmetic" half of the MVP.

### 2.4 `PlainDate.add`/`until` need constrain-vs-overflow and the spec's month-balancing walk

Two spec operations have no analogue in `Date`:

- `RegulateISODate` with `overflow: "constrain" | "reject"` — clamp day 31
  in a 30-day month to 30, or throw.
- `BalanceDurationDate` / `AddISODate` — add `{years, months}` then clamp
  the day to the target month's length, one unit at a time (adding
  "1 month" to Jan 31 is Feb 28/29, not March 3).

The primitive is `days_in_month` (`builtin_date.rs:132`) plus
`days_from_civil`/`civil_from_days`; the *logic* is ~80 lines of new code
with a lot of edge cases (leap-day + 1 year, month-end + 1 month,
negative durations). `Date.prototype.setMonth`'s existing roll-over
(`set_month` `:815` → `make_day` `:149`) is the *opposite* policy — it
overflows instead of constraining — so it cannot be reused, only the
underlying day arithmetic can.

### 2.5 No time-zone database, and no sanctioned way to get one

`builtin_date.rs:62`: `const LOCAL_OFFSET_MS: f64 = 0.0;` with the module
docs at `:14-22` stating the environment is treated as UTC and "DST rules
and IANA zones are not implemented". Grep for `tzdata`, `TZif`, `localtime`,
`offset_seconds` across `crates/` = 0 hits.

`AGENTS.md` rule 1 permits **vendoring data** ("Vendoring *data* is
preferred over depending on crates"), so a real tzdata blob is *not*
forbidden — but it is a large, frequently-updated artifact and it is not
part of an MVP. This is the single biggest reason `ZonedDateTime` and
`TimeZone` are out of the recommended first slice.

### 2.6 No non-ISO calendar

Grep `Calendar`, `monthCode` (`"M01"`-`"M13"`) = 0 hits. Temporal's default
`iso8601` calendar is the only one the MVP needs; `withCalendar` and the
other ~17 calendars are additive later (they layer on the same internal
record, which is why §4 keeps the internal type calendar-tagged from day
one — see `IsoDate.calendar` in §4.1).

### 2.7 Test-harness consequences (easy to miss, cheap to get right)

Two non-obvious engine touch-points, both required or the suite pollutes
itself across tests:

1. **`KNOWN_GLOBALS`** — `crates/bowser_js/tests/test262.rs:354` is the
   baseline global-name list; `native_reset::build_proto_scrub`
   (`crates/bowser_js/tests/native_reset/mod.rs:148-150`) iterates it to
   snapshot each builtin prototype/namespace for post-test repair. A new
   `Temporal` global that is **not** in that list is never scrubbed, so a
   test that does `Temporal.PlainDate.prototype.toString = ...` corrupts
   every later test in the reused `Vm`. `Temporal` must be added there
   (and, because `Temporal.Now` is a namespace object rather than a
   constructor, the classifier at `native_reset/mod.rs:157-163` handles it
   correctly already: no own `prototype` property → namespace target).
2. **`UNSUPPORTED_FEATURES`** — `crates/bowser_js/tests/test262.rs:222`
   currently lists only `"tail-call-optimization"`, and
   `unsupported_feature` (`:2758`) skips any test whose frontmatter names
   one of them. test262's Temporal suites gate on a `Temporal` feature
   name, so until the surface lands, `Temporal` (and its per-type variants
   in newer trees) should be added, or the whole cluster runs and fails
   red for the sole reason that the global is missing. **Caveat:** this
   checkout does not vendor test262 — `.gitignore:3` excludes
   `vendor-sources/test262/`, and `ls vendor-sources/` shows only
   `fingerprint-gen` and `wreq-util`. The exact feature-name spellings
   therefore cannot be verified locally; read them off the upstream tree
   when it is cloned (see `exploration/test262-triage-snapshot.md` for the
   clone recipe and the "fixture absent machine-wide" finding).

### 2.8 An `ObjectKind` question the MVP should decline to answer

`ObjectKind` (`crates/bowser_js/src/value.rs:401`) is `pub(crate)` with 9
variants and `#[derive(Clone, Copy, Debug, PartialEq, Eq)]`. Adding a
`Temporal`-family variant (`ObjectKind::PlainDate { … }`) would be the
"unforgeable brand" route that `Date` took — and it costs exactly **two**
exhaustive-match edits: `crates/bowser_js/src/bindings_storage.rs:1015`
(4 arms covering all 8 variants) and
`crates/bowser_js/src/builtin_object_array.rs:4662` (8 arms covering those
9 variants). Every other `ObjectKind` match in the crate already has a
catch-all (verified by script over all 55 files in
`crates/bowser_js/src/`: 74 scrutinee matches, 2 exhaustive, 72 with a
wildcard or binding catch-all).

**Recommendation: do not add a variant.** `Date`'s tag exists because its
time value was previously a *writable hidden property* that script could
forge into a security-relevant lie (`value.rs:414-417` documents exactly
this). Temporal instances hold only civil-date fields; a page that forges
`"\u{0}bowser:temporal:iso"` on an object harms nobody but itself — the
worst outcome is a nonsense date, not an escape. `Ordinary` + hidden slots
is the pattern 20 existing islands use, costs zero engine risk, and keeps
`structuredClone`/`MessageChannel` handling a one-line addition rather than
a new tag case in 75 match sites.

---

## 3. The minimum viable surface

Deliberately excluding `ZonedDateTime`, `TimeZone`, `Calendar` (non-ISO),
`PlainYearMonth`, `PlainMonthDay`, and all `Intl` integration. Target:
**everything you can test without a time-zone database.**

### 3.1 `Temporal.Now` (namespace object, 4 functions)

```
Temporal.Now.instant()                  -> Temporal.Instant
Temporal.Now.plainDateTimeISO(tz?)      -> Temporal.PlainDateTime   (UTC)
Temporal.Now.plainDateISO(tz?)          -> Temporal.PlainDate       (UTC)
Temporal.Now.timeZoneId()               -> "UTC"
```

`instant()` is `SystemTime::now()` → `i128` ns (no `std::time::Instant`,
which has no epoch). The `ISO` variants read the same ns and split with the
existing civil helpers. A non-`"UTC"` `tz` argument throws `RangeError` in
v1, documented — silently pretending we honour a zone would be worse.

### 3.2 `Temporal.Duration`

Full data model, restricted arithmetic:

- ctor `(years, months, weeks, days, hours, minutes, seconds,
  milliseconds, microseconds, nanoseconds)` — 10 integer args, all
  defaulting to 0, all required to be same-sign (spec
  `IsValidDuration`: mixing signs throws `RangeError`).
- `from(string | propertyBag)`, `with(bag)`, `negated()`, `abs()`,
  `sign`, ten field getters, `blank`.
- `add`/`subtract` **time units only** (`hours`…`nanoseconds`), i.e. exact
  `i128` ns arithmetic → `BalanceTimeDuration`. Calendar units in `add`
  throw `RangeError` with a message naming the limitation; `PlainDate.add`
  is how you add calendar units.
- `total(unit)`, `round({smallestUnit, roundingIncrement,
  roundingMode, largestUnit})` for the time-unit subset.
- `compare(a, b)`, `toString()`, `toJSON()` (= `toString`).

Rationale for the split: `duration.add` with calendar units is only
well-defined *relative to a date* (a "month" is not a fixed length), so
the spec makes it take a `relativeTo`. Deferring `relativeTo` is the single
biggest scope reduction available and it costs no user-visible lie as long
as it throws loudly.

### 3.3 `Temporal.PlainDate`

- ctor `(isoYear, isoMonth, isoDay[, calendar])`.
- `from(string | bag)`, `from` with an ISO string is the common path.
- `with(bag)`, `add(duration)`, `subtract(duration)` — the
  calendar-arithmetic core (§2.4).
- `until(other[, opts])`, `since(other[, opts])` — `largestUnit` down to
  `"days"`; a `largestUnit` of `"months"`/`"years"` needs the spec's
  `UnbalanceDateDurationRelative` walk and should be Phase-3-plus.
- `equals(other)`, static `Temporal.PlainDate.compare(a, b)`,
  `toString()`, `toJSON()`.
- Getters: `year`, `month`, `monthCode`, `day`, `dayOfWeek`, `dayOfYear`,
  `weekOfYear` (ISO-8601 week — new math, see below), `daysInMonth`,
  `daysInYear`, `monthsInYear`, `inLeapYear`, `calendarId`, `era`/`eraYear`
  (`undefined` for ISO).
- `toPlainDateTime([time])`, `toZonedDateTime(tz)` (UTC-only).

`weekOfYear` is the one genuinely new algorithm here (ISO 8601 week
numbering: week 1 is the week containing Jan 4, weeks start Monday). It is
~25 lines over `days_from_civil` and a `weekday` computation — note
`split_fields` `builtin_date.rs:176-197` already computes
`weekday = (d.rem_euclid(7) + 4).rem_euclid(7)` with Sunday = 0, so the
Monday-based rotation is a one-line change of that expression.

### 3.4 `Temporal.PlainTime`

Cheap once `PlainDateTime` exists, and `PlainDateTime` needs it anyway
(`toPlainTime`, `toString`'s time half): ctor `(hour, minute, second,
millisecond, microsecond, nanosecond)`, `from`, `with`, `add`/`subtract`
(time units, wrapping a 24-hour day), `until`/`since`, `round`, `equals`,
`compare`, getters, `toString`.

### 3.5 `Temporal.PlainDateTime`

- ctor `(isoYear, isoMonth, isoDay, hour, minute, second, ms, µs, ns)`.
- `from(string | bag)`, `with`, `add`, `subtract` (date part delegates to
  `PlainDate`'s algorithm, time part to `PlainTime`'s, then re-carry).
- `until`/`since`, `round`, `equals`, `compare`, `toString`/`toJSON`.
- `toPlainDate()`, `toPlainTime()`, `toZonedDateTime(tz)` (UTC).
- Union of the two getter sets.

### 3.6 `Temporal.Instant`

- `fromEpochMilliseconds(n)`, `fromEpochNanoseconds(bigint)`,
  `epochMilliseconds` (Number), `epochNanoseconds` (BigInt).
- `add`/`subtract` (time-unit durations), `until`/`since`, `equals`,
  `compare`, `toString()` (ISO instant, always `Z`), `toJSON`,
  `toZonedDateTimeISO(tz)` (UTC).
- **No `toLocaleString`** — no `Intl`. Throw or delegate to
  `toZonedDateTimeISO`.

### 3.7 Cross-cutting rules that must be got right or the surface is a lie

1. **`valueOf` throws `TypeError`.** Temporal deliberately forbids implicit
   coercion (`a < b`, `a + ""`). Every prototype gets
   `valueOf() { throw }`. `Date` does the opposite
   (`builtin_date.rs:1139` `date_to_primitive`), so this is a conscious
   divergence, and it is the thing test262 checks most insistently.
2. **`@@toStringTag`** as a *data* property on each prototype
   (`"Temporal.PlainDate"`, …) so `Object.prototype.toString` yields
   `[object Temporal.PlainDate]` through the existing hook
   (`builtin_object_array.rs:4643`).
3. **`from`/`with` accept a property bag** with a *named* field set, and
   unknown keys are ignored while a `calendar`/`timeZone` key is
   validated. Bag reading is `get_property` over each name in turn (see
   `builtin_string_number.rs:400` `prop_get`), and it must tolerate
   missing keys as `undefined`, not as an error.
4. **`toString()` must round-trip.** `PlainDate.from(d.toString()).equals(d)`
   for every reachable date. This is the single best self-check and
   belongs in the test file as a property-style loop over a date range.

---

## 4. Internal representation

One module, `crates/bowser_js/src/builtin_temporal.rs`, mirroring
`builtin_date.rs`'s shape (a `README`-style module doc, plain `struct`
records, `NativeFn` methods, `mod tests` at the bottom). Registered as
`mod builtin_temporal;` in `crates/bowser_js/src/lib.rs` next to
`mod builtin_date;` (currently `:28`).

### 4.1 Records (plain Rust, no heap)

```rust
struct IsoDate  { year: i32, month: u8, day: u8, calendar: CalendarSlot }
struct IsoTime  { hour: u8, minute: u8, second: u8,
                  milli: u16, micro: u16, nano: u16 }
struct IsoDateTime { date: IsoDate, time: IsoTime }
struct Duration { years: i64, months: i64, weeks: i64, days: i64,
                  hours: i64, minutes: i64,
                  seconds: i64, milli: i64, micro: i64, nano: i64 }
```

`calendar: CalendarSlot` is `Iso8601` in v1 — an enum with one variant plus
`#[non_exhaustive]`-style comments, so supporting more calendars later is
additive and the *record shape never changes*.

Invariants, asserted in one `debug_assert`-carrying constructor each:
`1 <= month <= 12`, `1 <= day <= 31` **as stored** (the month-length check
is `RegulateISODate`'s job, not the record's — storing an invalid
day-of-month is how "constrain" is expressed), `0 <= hour <= 23`, …,
`0 <= nano <= 999`, and `Duration` fields all same sign.

### 4.2 Storage on the JS object

`Ordinary` object, prototype chained per-constructor, plus hidden slots
following the `bindings_blob.rs:160-164` / `def_hidden` `:744` convention:

```
"\u{0}bowser:temporal:kind"   Int  — 0=PlainDate 1=PlainTime 2=PlainDateTime
                                     3=Duration 4=Instant
"\u{0}bowser:temporal:iso"    Int  — packed (year<<16 | month<<8 | day) OR ns
"\u{0}bowser:temporal:time"   Int  — packed (h<<24 | m<<16 | s<<8 | ms) for ms
"\u{0}bowser:temporal:sub"    Int  — packed (micro<<10 | nano) — the sub-ms digits
"\u{0}bowser:temporal:dur"    Object — dense 10-element numeric array
"\u{0}bowser:temporal:ctx"    Int  — realm id for error/`apis_rc` parity
```

Two points worth defending:

- **`Instant` stores nanoseconds as `BigInt`, not as packed ints.** A single
  slot holding `Value::BigInt` is simpler than three packed slots and
  matches what `epochNanoseconds` must return anyway. `Gc<BigInt>` in a
  *hidden property* is traced by `Tracer::drain`
  (`crates/bowser_js/src/gc.rs:748` area walks every property), so it needs
  no extra rooting discipline.
- **No `Gc` handle ever lives in a Rust-side table.** Temporal is a pure
  value type — nothing outlives a call except the object itself — so the
  thread-local host tables that ~15 islands maintain
  (`bindings_performance.rs:70-83` `TIMING_HOSTS` is the cleanest example)
  are not needed at all. That removes the entire class of GC bugs that has
  cost this project the most (see the `unrooted handle in a Vec` incidents
  recorded against `bindings_messagechannel` and `bindings_readablestream`).
  `remove_temporal_context` is therefore a **no-op** and should not be
  added to `remove_context` (`bindings.rs:532`).

### 4.3 Nanosecond arithmetic in `i128`

`epoch_ns()` / `from_epoch_ns(i128)` are the only two functions that touch
the `i128`↔`BigInt` boundary. Everything internal — `duration.add`,
`instant.until`, `PlainDateTime` comparison — is `i128`:

- `1 day  = 86_400_000_000_000`
- `1 hour =  3_600_000_000_000`
- `…`
- `1 ms   =       1_000_000`

These constants should be `const` and cross-checked against
`MS_PER_DAY` (`builtin_date.rs:55`) by a unit test, so the two modules can
never drift.

---

## 5. Implementation sequence

Seven phases, each independently landable and independently testable. The
ordering is chosen so that **every phase after the first has a working
widget to exercise**, which is what makes the spec's prose algorithms
debuggable.

### Phase 0 — scaffold + promoted calendar helpers (small)

- `crates/bowser_js/src/lib.rs`: add `mod builtin_temporal;` beside
  `mod builtin_date;` (`:28`), with a doc comment in the local style.
- `crates/bowser_js/src/builtin_date.rs`: add `pub(crate)` to
  `days_from_civil` (`:104`), `civil_from_days` (`:115`),
  `is_leap_year` (`:128`), `days_in_month` (`:132`), `MS_PER_DAY` (`:55`).
  No bodies change.
- `crates/bowser_js/src/builtin_temporal.rs`: module doc + the `IsoDate`,
  `IsoTime`, `Duration` records + `IsoDate::new_regulated`,
  `RegulateISODate(constrain|reject)`, `BalanceISODate`,
  `add_iso_date(date, dur)` — **pure functions, no heap**, tested directly
  in `mod tests`. This is where the leap-day / month-end / negative-duration
  edge cases get pinned, before any JS is involved.
- Gate: `cargo test -p bowser_js --lib builtin_temporal`.

### Phase 1 — string parse/format (medium, high value)

- `PlainDate`-style `YYYY-MM-DD`, `PlainTime` `HH:MM[:SS[.fffffffff]]`,
  `PlainDateTime` `date T time`, `Instant` `…Z` with optional fraction,
  `Duration` `P…/PT…`.
- Offset forms (`+01:00`, `[America/New_York]`) are **parsed and rejected**
  in Phase 1 (they imply a zone); the error message must say so.
- `toString` for each, with the spec's optional-unit rules
  (`PlainTime` omits trailing zero groups; `Duration` omits zero units,
  always emits `PT0S` for zero).
- Test: round-trip property over a date range, plus an explicit reject
  table. This phase is where most of the byte-level bugs will be, so give
  it the most tests.

### Phase 2 — `Temporal.Duration`

Prototype, ctor, `from`, `with`, `negated`/`abs`, `sign`, getters,
`toString`, `toJSON`, `valueOf`(throw), `@@toStringTag`, `compare`.
Arithmetic (`add`/`subtract`/`total`/`round`) rides Phase 1.5's rounding
helpers — introduce `RoundNumberToIncrement(i128, increment, mode)` here,
since it is shared with `PlainTime.round`.

### Phase 3 — `Temporal.PlainDate`

The heaviest phase, and the one worth the most: `from`, `with`,
`add`/`subtract` (the `add_iso_date` core from Phase 0), `until`/`since`
(day-and-below first), `equals`/`compare`, all getters, `toString`.
`dayOfYear`, `daysInMonth`, `daysInYear`, `inLeapYear` fall straight out of
Phase 0's helpers; `weekOfYear` is the only new algorithm.

### Phase 4 — `Temporal.PlainTime` + `Temporal.PlainDateTime`

Mostly assembly: bags, ctors, getters, `toString`. The interesting part is
`PlainDateTime.add` carrying time overflow into the date (24:00 → next day)
and the reverse for `subtract`.

### Phase 5 — `Temporal.Instant` + `Temporal.Now`

`i128` ns, `BigInt` at the boundary, `SystemTime` for `Now.instant()`.
`Now.plainDateTimeISO()` = `instant()` split through Phase 4's formatter
with a UTC offset of zero — which is *correct* today because
`LOCAL_OFFSET_MS` is 0 (`builtin_date.rs:62`) and honest as long as the doc
says so.

### Phase 6 — wiring + harness hygiene

- `crates/bowser_js/src/vm.rs:15931` `install_builtins`: add
  `crate::builtin_temporal::install(heap, global)?;` immediately after
  `crate::builtin_date::install(heap, global)?;` (`:15945`). **Engine core,
  not `install_web_apis_inner`** — Temporal is a JS builtin, so it must be
  present in a bare `Vm::new()` (that is what test262 and the `tests/w*.rs`
  files use), unlike the web-API islands which hang off
  `install_web_apis_inner` (`bindings.rs:5003`).
- `crates/bowser_js/tests/test262.rs:354` `KNOWN_GLOBALS`: add
  `"Temporal"` (see §2.7(1) for why omitting it poisons the reused `Vm`).
- `crates/bowser_js/tests/test262.rs:222` `UNSUPPORTED_FEATURES`: keep
  `"Temporal"` listed until the surface is complete, so a partial landing
  does not turn the scoreboard red for an unimplemented proposal.
- New integration test `crates/bowser_js/tests/w94_temporal.rs` following
  the `w90_aggregate_error.rs:1-40` template.

### Phase 7 — documented divergences

A "Deliberate v1 deviations" block in the module doc, matching
`builtin_date.rs:24-39`'s style. The list to write down: UTC-only
(no IANA zones, no DST), ISO calendar only, `Duration.add` refuses calendar
units, `until`/`since` `largestUnit` capped at `days` initially,
`toLocaleString` absent (no `Intl`), no `ZonedDateTime`/`TimeZone`/
`PlainYearMonth`/`PlainMonthDay`, offset strings rejected at parse.

---

## 6. Risk register

| Risk | Why it bites | Mitigation |
|---|---|---|
| Rounding-mode subtlety | 9 modes × 3 call sites; a wrong sign-conditional is invisible until a WPT/262 diff | One `RoundNumberToIncrement` fn, exhaustive unit test over `{-2.5,-1.5,-0.5,0.5,1.5,2.5} × 9 modes` |
| `Duration` sign rules | `IsValidDuration` rejects mixed signs; `negated()` on zero must stay `+0` | Construct through one `Duration::new` that validates; test `{P0D}.negated().sign === 0` |
| Property-bag key ordering | Bags are read by name, so a getter with side effects observes a fixed order | Read in spec order explicitly; pin with a test using a getter that logs |
| `toString` non-round-trip | A formatter bug silently corrupts every serialized value | Property loop `from(x.toString()).equals(x)` in Phase 1 tests |
| `KNOWN_GLOBALS` omission | Cross-test pollution only visible with `TEST262_RUN=1`, which needs a vendored tree this box lacks | Do it in Phase 6, not "later" |
| Scope creep into zones | Every zone question ends at "we need tzdata" | Reject non-UTC `tz` args loudly from Phase 0 |

---

## 7. Effort sketch

Rough, in the unit this repo's islands have actually cost (comparable
islands: `bindings_range.rs` 2230 lines/29 tests; `bindings_messagechannel.rs`
2720/20; `bindings_readablestream.rs` 3383/23):

| Phase | New lines (est.) | Tests |
|---|---|---|
| 0 scaffold + calendar core | 450 | 25 |
| 1 parse/format | 700 | 30 |
| 2 `Duration` | 600 | 20 |
| 3 `PlainDate` | 800 | 30 |
| 4 `PlainTime`/`PlainDateTime` | 700 | 25 |
| 5 `Instant`/`Now` | 400 | 15 |
| 6 wiring + integration | 250 | 12 |
| **Total** | **~3,900** | **~157** |

Comparable to one existing island, but with a much higher test-to-code
ratio because the spec is prose-precise. Phases 0–1 alone (~1,150 lines)
are a defensible first landing: they add no JS-visible surface but they are
the half of the work where being wrong is expensive and hard to detect
later.

---

## 8. Do not re-spawn / already landed

Recorded so a fanout does not duplicate work (the failure mode
`exploration/js-api-gap-audit-2026-11.md:100+` was written to prevent):

- `Date` (full `Date.prototype` surface, ISO-8601-subset `parse`,
  `ObjectKind::Date` tag): `crates/bowser_js/src/builtin_date.rs` (1650
  lines, 10 `#[test]`s), installed at `vm.rs:15945`. **Temporal does not
  replace it** and must not modify it beyond the `pub(crate)` promotions in
  Phase 0.
- `Intl` is absent and is *not* part of this plan. A separate audit is the
  right place for it; note only that Temporal's `toLocaleString` family and
  `Intl.DateTimeFormat`'s Temporal support both block on it.
- Time zones (`TimeZone`, `ZonedDateTime`, tzdata vendoring): explicitly
  out of scope here.
- `performance.now()` / `mark` / `measure`: landed
  (`bindings_performance.rs`, 565 lines/12 tests,
  `install_performance` `:375`). Unrelated to `Temporal.Now` — do not
  conflate the monotonic origin (`WebApis::time_origin`,
  `bindings.rs:2351`) with an epoch clock.
