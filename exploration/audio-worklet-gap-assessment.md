# Web Audio / AudioWorklet gap assessment

Status: scoping document. Read-only — no source edits, no commits.
Snapshot: `HEAD 13bf962` ("js: complete scrollIntoView union conversion"),
`develop`; tree dirty only with the pre-existing untracked
`.playwright-mcp/` and `crates/bowser_js/src/bindings_dataview.rs`.
Scope: `crates/bowser_js/src/**`, `crates/bowser_app/src/**`, plus the
`bowser_paint` / `bowser_layout` / `bowser_html` touchpoints that decide
whether an audio surface can exist at all.

## Method

Fixed-string, case-insensitive greps over `crates/` for every family name
(`AudioContext`, `OfflineAudioContext`, `AudioWorklet`, `AudioBuffer`,
`AudioNode`, `AudioParam`, `GainNode`, `OscillatorNode`, `AnalyserNode`,
`AudioBufferSourceNode`, `decodeAudioData`, `MediaStream*`,
`enumerateDevices`) — **two hits, both false positives** (§1). Then code
reading of the install path (`bindings.rs:5040` `install_web_apis_inner`,
`:532` `remove_context`, `:6525` `BindingRunner::try_run_task`), the
element-prototype block (`:5162`), `event_loop.rs`, and the app pump
(`bowser_app/src/window.rs:7848` `about_to_wait`, `:4287`
`pump_headless_with_budget`). Ground truth is **Chromium 158** on this
box, probed live via Playwright `evaluate` on `https://example.com` (a
secure context) and on `http://example.com` where the secure-context gate
matters; values are quoted verbatim and claims marked "verified" were
observed, not inferred. There is no WPT checkout here
(`vendor-sources/` holds only `fingerprint-gen/` and `wreq-util/`), so all
coverage figures are **qualitative** — the caveat at
`exploration/media-canvas-api-gap-audit.md:20-30`.

Not superseded, not superseding: `media-canvas-api-gap-audit.md:54`
("WebAudio, audio output — ABSENT, and out of reach without sign-off"),
`web-standards-scope.md:45,54,74` (WebAudio is P2),
`js-api-gap-audit-2026-11.md` (no audio coverage),
`web-conformance-gap-audit.md:337`. Those left it at one line each; this
is the depth pass.

## Verdict summary

| Area | Verdict | Evidence |
|---|---|---|
| `AudioContext` / `OfflineAudioContext` / `BaseAudioContext` | **ABSENT** | 0 hits; the two `oscillator` hits are spring physics (`bowser_app/src/scroll.rs:1335,3416`) |
| `AudioWorklet*` / `AudioWorkletProcessor` / `registerProcessor` | **ABSENT + architecturally blocked** | 0 hits; needs a second JS realm (§4) |
| `AudioBuffer`, `createBuffer` | **ABSENT** | 0 hits |
| `AudioNode` / `AudioParam` / every node type | **ABSENT** | 0 hits for `GainNode`, `OscillatorNode`, `AnalyserNode`, `AudioBufferSourceNode`, … |
| `Audio` / `HTMLAudioElement` / `HTMLMediaElement` | **ABSENT** | `grep -c -i audio crates/bowser_js/src/bindings.rs` = **0** |
| `<audio>` as a *layout* concept | **PRESENT** (empty box) | `bowser_layout/src/boxes.rs:1111,1116` `is_replaced_tag`; `bowser_layout/src/lib.rs:67`; `bowser_html/src/atom.rs:58` |
| Audio output device | **ABSENT — dep or FFI** | `bowser_app/Cargo.toml:15-25` has no audio backend; `grep 'cpal\|alsa\|pipewire\|rodio\|symphonia\|oboe' Cargo.lock` → no match (267 packages) |
| Audio codec (`decodeAudioData`) | **ABSENT** | 0 hits for `vorbis\|opus\|mp3\|aac\|flac`; no resampler, no windowing |
| FFT (for `AnalyserNode`) | **ABSENT** | `grep -rni fft crates/` → one comment (`builtin_string_number.rs:1053`) |
| `isSecureContext` | **ABSENT** | 0 hits — yet Chrome gates `audioWorklet` on it (§3.1) |
| Second JS realm / worker global | **ABSENT** | `new Worker(` → 0 hits; `DedicatedWorker`/`WorkerGlobalScope` → 0 hits |

There is no audio subsystem and no scaffolding towards one. Unlike canvas
— where the gaps are methods missing from a working subsystem — audio is a
greenfield crate-sized hole. The reusable half is the event loop, the
id-space convention, canvas's record-then-render idiom, and the
typed-array machinery; everything else is new.

## 1. Absence evidence

```
grep -rni "audiocontext\|audioworklet\|offlineaudio\|audiobuffer\|audionode\
\|oscillator\|gainnode\|decodeaudiodata\|mediastream\|enumeratedevices" \
  --include=*.rs crates/
```

Two hits, both `bowser_app/src/scroll.rs` — `:1335` ("the critically-damped
oscillator `x'' = -ω²x - 2ωx'`") and `:3416` ("the critically-damped
oscillator (`k = ω²`, `c = 2ω`)"), i.e. rubber-band and overscroll spring
physics. **The audio words do not occur in the engine.**

Three structural confirmations:

1. **No per-tag element prototype.** There is exactly one shared element
   prototype — `bindings.rs:5162` (`let element_proto =
   heap.alloc_object(...)`), populated with tag-gated natives in the
   `with_temp_root` block at `:5173`. Canvas hangs `getContext` there and
   returns `null` for non-`<canvas>` (`:5281` → `bindings_canvas.rs:1145`,
   doc `:1142-1144`); popover/dialog likewise (`:5291-5300`);
   `customElements` makes `HTMLElement.prototype` *be* that object
   (`bindings_custom_el.rs:29-33`, `:602-622`) because no second layer
   exists. So there is nowhere to put `HTMLMediaElement.prototype`, and
   `new Audio() instanceof HTMLAudioElement` cannot hold.
2. **No media event types.** Each island declares its own table
   (`bindings_xhr.rs:213`, `bindings_eventsource.rs:155`,
   `bindings_websocket.rs:213`). None lists `play`, `pause`, `timeupdate`,
   `ended`, `volumechange`, `ratechange`, `seeking`, `statechange`,
   `processorerror`.
3. **`bindings.rs` contains "audio" zero times**, in 62,832 lines that
   already host 42 `bindings_*` sibling modules.

## 2. The reusable half (with pins)

**Clock.** `WebApis.time_origin: Instant` (`bindings.rs:2375`, set
`:2562`); `pub fn web_apis_now_ms(ctx) -> Option<f64>` (`:4529-4536`)
returns `time_origin.elapsed().as_secs_f64() * 1000.0`. `performance.now()`
is that (`:10160-10165`), event `timeStamp` too (`:10424`), and the rAF
frame timestamp derives from it (`window.rs:4357-4361`; `HEADLESS_FRAME_MS
= 1000.0/60.0` at `:3895`). **`AudioContext.currentTime` is in seconds on
that same epoch** — `web_apis_now_ms(ctx)? / 1000.0`, not a new `Instant`.

**Scheduling + task delivery.** `event_loop.rs:296` `set_timeout`, `:301`
`set_interval`, `:307` `clear_timeout`, `:321` `has_pending_work`, `:418`
`run_until_idle`, `:432` `run_with_task_budget`; `:100-102` `trait Clock`,
whose `FakeClock` (`:153`) is `#[cfg(test)]`-only (`:157`) — so a renderer
must take its time source as a parameter. `bindings.rs:6525` hands one
`Task::FireTimer` to ~16 island hooks in id order (`:6535` … `:6583`); a
new island adds `try_run_audio_task` plus one line.

**`Float32Array`: a type, not a native builder.** `value.rs:453`
`TypedArrayKind` + `:461` `Float32`; `:401` `ObjectKind` with `:426`
`TypedArrayView { buffer, byte_offset, len_elems, etype }`; constructor at
`builtin_reflect_proxy.rs:3615`. But every builder is private or
`Uint8`-only: `builtin_typedarray.rs:215` `alloc_buffer` (private), `:249`
`alloc_uint8_view` (private, hard-codes `Uint8`), `:305`
`uint8array_from_bytes`, `:120` `uint8_view_bytes_mut` (write seam),
`builtin_reflect_proxy.rs:4128` `new_typed_array` (private, general),
`:6076` `uint8array_prototype`. Two islands already bypass this by building
the tag directly (`bindings_blob.rs:1669`, `bindings_crypto.rs:2812`) —
**both omit `set_prototype`, so those views have no methods.** Fix:
`typed_array_from_f32` + `f32_view_bytes_mut` + `float32array_prototype`
as `pub(crate)` helpers (~60 lines).

**Promises private → thenables only.** `bindings_blob.rs:53-77`: no
`Interp::new_promise`/`resolve_promise`/`vm_call` reach; `wrap_promise`
(`bindings.rs:13206`) and `settle_promise` (`:20066`) ride the private
`GcRoots` table. Sanctioned shape: `{ then(onFulfilled, onRejected) }` —
`await` works, `.catch`/`.finally`/`Promise.resolve(thenable)` do not.

**`DOMException` exists; nothing throws it.** `bindings_dom_exception.rs:481`
installs it with the WebIDL table at `:140-160` (incl. `IndexSizeError` 1,
`NotSupportedError` 9, `InvalidStateError` 11, `InvalidAccessError` 15;
`EncodingError` deliberately absent, matching Chrome's `code === 0`). But
`:110-113`: *"No `DOMException` ⇒ `TypeError` migration anywhere yet"* —
`grep -rn "bindings_dom_exception::" crates/bowser_js/src` gives only the
install (`bindings.rs:6122`) and teardown (`:598`). Web Audio throws
`DOMException` constantly (§3), so the island is the **first consumer** and
needs `pub(crate) fn throw_dom_exception(heap, ctx, name, message)` on
`NativeError::JsThrown(Value)` (idiom: `bindings_abort.rs:1146`,
`bindings_readablestream.rs:1067`; re-raise at `vm.rs:5649`).

**Threads.** `Vm` is `!Send` (`vm.rs:16304`: "the VM always runs on the
thread that created it"). Non-JS worker threads are routine
(`bindings_eventsource.rs:188`, `bindings_websocket.rs:267`,
`bindings_xhr.rs:255`, fetch pool `bindings.rs:18824`), so an offline
renderer on a 2 MiB-stack `std::thread` + `Mutex` + poll timer is
idiomatic. Running *JS* there is not (§4).

**Id space, GC, teardown.** Taken: idle `0x4…`, abort `0x5…`, idb `0x6…`,
resize `0x7…`, blob `0x8…`, xhr `0x9…`, intersection `0xA…`, subtle
`0xB…`, messagechannel `0xC…`, stream `0xD…`, file `0xE1…`, eventsource
`0xF1…`, web-locks `0xF2…`, broadcast `0xF4…`, websocket `0xF5…`,
perf-observer `0xF6…`. `0xF0…` is the documented next block
(`bindings_custom_el.rs:305-310`) but `0xF1`–`0xF6` are gone, so audio
should claim **`0xF800_0000`**. Ids ≥ `0x8000_0000` exceed `i32::MAX` and
*store as negative* `Value::Int` — compare via `as u32`
(`bindings_xhr.rs:225-229`, `bindings_file.rs:920`). Never hold `Gc`
handles in Rust tables: root through a hidden dense holder array on the
global and recover by hidden-id scan (`bindings_messagechannel.rs:29-44`,
`bindings_idb.rs:52-60`); add `remove_*_context(id)` to `remove_context`
(`bindings.rs:532-615`).

**Canvas's record-then-render idiom.** `bowser_paint/src/canvas.rs:62-98`
`CanvasCommand` (resolved `f32` + packed colour), `:240` `registry_alloc`,
`:270` `registry_push`, `:436` `bake_rgba8_at`; rationale at `:4-28`.
Audio wants the same split — but a display list is a *sequence* while an
audio graph is a **DAG over time**, so `bake` becomes a per-quantum
topological pass.

## 3. Chrome ground truth (probes, Chromium 158)

**3.1 Presence + secure-context gate.** `AudioContext`,
`OfflineAudioContext`, `AudioBuffer`, `AudioNode`, `AudioParam`,
`AudioBufferSourceNode`, `GainNode`, `OscillatorNode`, `AnalyserNode`,
`StereoPannerNode`, `ConvolverNode`, `PeriodicWave` are all `"function"`;
`AudioWorklet` is `"undefined"` (reached as `ctx.audioWorklet`).
`ctx.audioWorklet` is an `AudioWorklet` object with
`toString() === "[object AudioWorklet]"`, own proto props
`["constructor"]`, real `addModule` — **on `https://` only**: on
`http://example.com` the same expression is `"undefined"`. Bowser has no
`isSecureContext`.

**3.2 `AudioContext` shape** (no user gesture): `state "running"`,
`sampleRate 44100`, `baseLatency 0.01`, `outputLatency 0` (a number),
`currentTime 0`, `AudioContext.length 0`, `destination` an
`AudioDestinationNode` with `channelCount 2`, `maxChannelCount 2`,
`numberOfInputs 1`, `numberOfOutputs 0`.

Prototype surfaces (verbatim). `BaseAudioContext.prototype` carries the 22
`create*` factories (`createAnalyser` … `createWaveShaper`), plus
`audioWorklet, currentTime, decodeAudioData, destination, listener,
onstatechange, renderQuantumSize, sampleRate, state`.
`AudioContext.prototype` adds the device-facing set: `baseLatency, close,
createMediaElementSource, createMediaStreamDestination,
createMediaStreamSource, getOutputTimestamp, onerror, onsinkchange,
outputLatency, playbackStats, resume, setSinkId, sinkId, suspend`.
`AudioNode.prototype` = `channelCount, channelCountMode,
channelInterpretation, connect, constructor, context, disconnect,
numberOfInputs, numberOfOutputs`. `AudioParam.prototype` =
`automationRate, cancelAndHoldAtTime, cancelScheduledValues, constructor,
defaultValue, exponentialRampToValueAtTime, linearRampToValueAtTime,
maxValue, minValue, setTargetAtTime, setValueAtTime, setValueCurveAtTime,
value`. `suspend()`/`resume()` moved `state` `running → suspended →
running`; `currentTime` reached `0.18285714285714286` after a ~120 ms
`setTimeout` — a **real wall clock in seconds**.

**3.3 Node defaults** (all `channelCount` 2 unless stated). `GainNode`
1-in/1-out, `gain` value 1 / default 1 / min `-3.4028234663852886e+38` /
max `+3.4028234663852886e+38`. `OscillatorNode` 0/1, `frequency` 440,
`detune` 0, `type "sine"`. `AnalyserNode` 1/1, `fftSize` 2048,
`smoothingTimeConstant` 0.8, `frequencyBinCount` 1024.
`AudioBufferSourceNode` 0/1, `loop false`, `loopStart`/`loopEnd` 0.
`StereoPannerNode`, `DelayNode` (`delayTime.maxValue` 1),
`BiquadFilterNode`, `ConvolverNode`, `DynamicsCompressorNode`,
`WaveShaperNode` 1/1. `ConstantSourceNode` 0/1. `ChannelMergerNode` is
**6**-in/1-out with `channelCount` 1; `ChannelSplitterNode` 1/**6** with
`channelCount` 6. `node.context === ctx`; `disconnect()` → `undefined`;
`connect(dest)` returns `dest`.

**3.4 `AudioBuffer` + bounds.** `new AudioBuffer({length, sampleRate,
numberOfChannels})` throws, verbatim: no args → `TypeError: Failed to
construct 'AudioBuffer': 1 argument required, but only 0 present.`;
`length 0` → `NotSupportedError: ... The number of frames provided (0) is
less than or equal to the minimum bound (0).`; `sampleRate 0` and
`channels 0`/`33` → `NotSupportedError: ... is outside the range [3000,
768000]` / `[1, 32]`. `ctx.createBuffer` matches with `Failed to execute
'createBuffer' on 'BaseAudioContext': ...`; `sr 96001` does **not** throw.
`copyToChannel`/`copyFromChannel`/`getChannelData` are prototype *methods*;
`length`/`duration`/`numberOfChannels`/`sampleRate` are prototype
*accessors* (reading `AudioBuffer.prototype.length` throws `Illegal
invocation` — the `BRAND_ERROR` idiom at
`bindings_dom_exception.rs:134`). Verified: `copyToChannel(new
Float32Array([1,2,3,4]), 1)` then
`getChannelData(1)` → `1,2,3,4`; `copyFromChannel(dst, 1)` → `1,2,3,4`;
`getChannelData(2)` on 2 channels → `IndexSizeError: Failed to execute
'getChannelData' on 'AudioBuffer': channel index (2) exceeds number of
channels (2)`; `duration === length / sampleRate` exactly.

**3.5 `AudioParam`.** All seven methods present. Verified throws:
`setValueAtTime(1, -0.001)` → `RangeError: ... Time must be a finite
non-negative number`; `exponentialRampToValueAtTime(0, t)` → `RangeError:
... The float target value provided (0) should not be in the range (-1,
1)`; `setTargetAtTime(1, 0, -1)` → `RangeError: ... Time constant must be
a finite non-negative number`; `setValueCurveAtTime([1], 0, 0.1)` →
`InvalidStateError: ... The curve length provided must be 2 or greater`;
`setValueCurveAtTime([1,2], 0, 0)` → `RangeError: ... Duration must be a
finite positive number`; `cancelAndHoldAtTime(-1)` → `RangeError`.
**`value` is NOT clamped on assignment** — `gain.value = 5` reads 5,
`= 1e30` reads `1.0000000150474662e+30`; enforcement lives in the renderer,
so a clamping setter is observably wrong. By contrast
`oscillator.frequency` **is** clamped: `= -5` reads `-5`, `= 1e9` reads
**`22050`** (`sampleRate/2`); `osc.type = 'bogus'` is **silently ignored**.
Ramp verified numerically: `setValueAtTime(0,0)` +
`linearRampToValueAtTime(1, 0.05)` over 4410 frames at 44100 Hz →
`d[0] = 0`, `d[1102] ≈ 0.49977`, `d[3000] = 1`.

**3.6 Offline rendering + determinism.** `new OfflineAudioContext(2, 4410,
44100)`: `length 4410`, `sampleRate 44100`, `state "suspended"` before
render; `currentTime` reaches `0.10158730158730159` (= `4410/44100 +
128/44100`, one trailing quantum), `state "closed"` after;
`startRendering() instanceof Promise === true`. Two independent contexts
rendering the same graph are **bit-identical, 0 differing samples** — sine
440 Hz → gain 0.5 over 44100 frames, triangle 123.456 Hz → gain 0.25,
sawtooth 311.7 Hz → biquad lowpass 800 Hz Q 3.3 across two channels. Sine
matches `0.5·sin(2π·440·i/44100)` to **4.6e-6** max absolute residual: the
accuracy bar a correct implementation must hit.

**3.7 Misc contracts.** Cross-context `connect` → `InvalidAccessError:
Failed to execute 'connect' on 'AudioNode': cannot connect to an AudioNode
belonging to a different audio context.` `start(-1)` → `RangeError`; double
`start()` → `InvalidStateError`; double `stop()` → **no throw**; `start()`
after `stop()` → `InvalidStateError`; `start()` with no buffer → no throw
(silence). `channelCount = 0` → `NotSupportedError: Failed to set the
'channelCount' property on 'AudioNode': ...`;
`destination.channelCount = 3` → `IndexSizeError`. `fftSize = 100` or `1`
→ `IndexSizeError`, `= 32` → 32. `startRendering()` twice → no throw.
`decodeAudioData(<4 bytes>)` rejects `EncodingError: Unable to decode audio
data`. `getOutputTimestamp()` → `{contextTime: 0, performanceTime:
<number>}`. `new Audio()` is an `HTMLAudioElement` with `paused true`,
`currentTime 0`, `readyState 0`, `volume 1`, `networkState 0`,
`error null`, `crossOrigin null`, `canPlayType('audio/mpeg') ===
"probably"`.

**3.8 AudioWorklet (secure origin only).** `AudioWorkletNode.length === 2`.
`new AudioWorkletNode(ctx, 'x')` before any module →
`InvalidStateError: Failed to construct 'AudioWorkletNode': AudioWorkletNode
cannot be created: AudioWorklet does not have a valid
AudioWorkletGlobalScope. Load a script via audioWorklet.addModule()
first.` `addModule('data:application/javascript,...registerProcessor("p",
class extends AudioWorkletProcessor { process(){return true} })')`
resolves, and a second module also resolves. `new AudioWorkletNode(ctx,
'p')` then succeeds with `.parameters` an `AudioParamMap` exposing
`size/entries/forEach/get/has/keys/values`; an unregistered name →
`InvalidStateError: ... The node name 'nope' is not defined in
AudioWorkletGlobalScope.` Crucially `AudioWorkletProcessor`,
`registerProcessor`, `currentTime`, `sampleRate`, `currentFrame` are all
**`undefined` on `window`** — they exist only in the worklet scope, so
exposing them on the page global "for convenience" is wrong.

## 4. Why AudioWorklet is not a slice — the architectural block

The spec puts `registerProcessor` and `process()` inside an
`AudioWorkletGlobalScope`: a *separate JS realm* with its own global and
intrinsics, running on the audio render thread at 128-frame quanta (2.9 ms
at 44.1 kHz) under hard real-time deadlines. Three walls in Bowser:

1. **`Vm` is `!Send` and single-realm.** `vm.rs:16304`: *"`Vm` is `!Send`
   (it holds `Rc`s), so the VM always runs on the thread that created
   it."* A worklet realm must live on the render thread and there is no
   mechanism to hand a `Vm` across. `grep 'new Worker(' crates/` → 0 hits;
   `DedicatedWorker`/`WorkerGlobalScope` → 0 hits. Bowser has **no worker
   realms at all**, so this would be the first — and the hardest kind
   (real-time, not background).
2. **No real-time scheduling.** `event_loop.rs` is entirely cooperative:
   timers fire when the embedder pumps (`:418` `run_until_idle`, `:432`
   `run_with_task_budget`, driven from `window.rs:7848` `about_to_wait`).
   A `process()` that must return within 2.9 ms cannot ride a winit turn
   loop; doing it honestly needs a dedicated thread with a lock-free ring
   buffer to the device.
3. **No output device** to drive that thread (phase 4 below).

Achievable in phase 2 is the *shape*: `addModule` records/validates the
URL, `registerProcessor` is refused (wrong scope), `AudioWorkletNode`
constructs only from a **registered name**, and `process()` is driven by
the *offline* renderer at quantum boundaries. That makes graph placement,
`parameters` (`AudioParamMap`) and channel behaviour testable — but it is
not real-time worklet audio, and the divergence must be named in the
module docs and in §6 row 14.

## 5. Phasing plan

Constraints: std-only, no new `[dependencies]` without sign-off, tests per
phase, one crate per subsystem, no hot-path allocation.

| Phase | Content | Deps / risk |
|---|---|---|
| **0 — engine seams** (~120 lines, lands alone) | `typed_array_from_f32` + `f32_view_bytes_mut` + `float32array_prototype` (`builtin_typedarray.rs` / `builtin_reflect_proxy.rs`, ~60); `throw_dom_exception(heap, ctx, name, message)` in `bindings_dom_exception.rs` (~40), the first `DOMException` consumer | touches files other islands own, so must land alone |
| **1 — `OfflineAudioContext` + `AudioBuffer` + graph** | new `crates/bowser_js/src/bindings_audio.rs`: `GainNode`, `OscillatorNode` (sine/square/sawtooth/triangle), `ConstantSourceNode`, `AudioBufferSourceNode`, `StereoPannerNode`, `DelayNode`; full `AudioParam` automation (§3.5, incl. non-clamping `value`); renderer = 128-frame quanta in topological order on a `std::thread`, `Mutex` results, delay-0 timer delivery at id base **`0xF800_0000`** | pure computation, no device, no realm. §3.6 bit-exactness is the acceptance test |
| **2 — remaining offline nodes + AudioWorklet surface** | `AnalyserNode` (radix-2 in-place FFT, ~80 lines), `BiquadFilterNode`, `WaveShaperNode`, `ConvolverNode` (partitioned FFT convolution — significant); `AudioWorkletNode` + `addModule` + read-only `AudioParamMap` over `bindings.rs`-adjacent `builtin_collections.rs:126` `MAP_ENTRIES` | `process()` runs on the offline renderer, not a real-time thread (§4) |
| **3 — live `AudioContext` without a device** | `currentTime` on `web_apis_now_ms`; `destination` consumes and discards; honest `state` transitions; `suspend`/`resume`/`close` + `onstatechange`; `baseLatency`/`outputLatency` = **`0`** with a documented divergence (§7 rows 2, 9) | no device; every computing API works |
| **4 — actual output** | (a) `cpal` — new dependency, sign-off needed. (b) hand-rolled `std`-only ALSA via `extern "C"`: `Cargo.lock` already carries `libc` transitively (267 packages), so no *new crate*, but ~400 lines of `unsafe` FFI against `libasound` and AGENTS.md rule 4 demands a `// SAFETY:` block per `unsafe` plus a second reviewer. (c) raw PCM to a file — test-only, never shipped | **recommendation: stop at phase 3.** Chrome's own offline context never touches the device, so phases 1–2 stand alone; audible output is a product decision, not an island's |
| **5 — `HTMLMediaElement` / `new Audio()`** (different subsystem) | shares `play`/`pause`/`paused`/`currentTime`/`volume`/`readyState`/`networkState`/`canPlayType` and the `play`/`pause`/`timeupdate`/`ended` events; touches Web Audio only via `createMediaElementSource` | needs demuxer + codec + phase 4 — the triple `media-canvas-api-gap-audit.md:54` called "out of reach without sign-off". Ship only honest emptiness: `paused: true`, `currentTime: 0`, `volume: 1`, `readyState: 0`, `error: null`, `canPlayType()` → `""`, `play()` rejecting |

Phase 1 deliberately excludes channel-count reconfiguration, mixing
matrices beyond sum-then-clamp, `Convolver`, `Compressor`, `Analyser`,
`Panner`, `IIR`, `PeriodicWave` and `createScriptProcessor`.

## 6. Browser-parity checklist — the minimum useful subset

Rows 1–13 are the minimum: a page that only synthesizes or processes
samples offline is fully served by phase 1 plus `currentTime`. Rows 14–23
are what makes a page *believe* it is in a browser. "★" = required for a
`try { … } catch` feature-detect to conclude "Web Audio works".

| # | Item | Chrome | Bowser | Phase |
|---|---|---|---|---|
| 1 | ★ the five interface ctors | functions | native ctors | 1/3 |
| 2 | ★ `OfflineAudioContext` ctor bounds | `NotSupportedError` | exact via `DOMException` seam | 1 |
| 3 | ★ `createBuffer` bounds | `NotSupportedError`/`IndexSizeError` | exact | 1 |
| 4 | ★ `getChannelData` → `Float32Array`, OOB `IndexSizeError` | verified | proto-linked f32 view | 0+1 |
| 5 | ★ `copyToChannel`/`copyFromChannel` | verified round-trip | yes | 1 |
| 6 | ★ `AudioParam.value` setter does **not** clamp | verified (`1e30`) | must not clamp | 1 |
| 7 | ★ the seven automation methods + throws | verified | exact | 1 |
| 8 | ★ `connect`→`dest`, `disconnect`→`undefined` | verified | yes | 1 |
| 9 | ★ cross-context `connect` → `InvalidAccessError` | verified | per-context identity check | 1 |
| 10 | ★ `start`/`stop` lifecycle errors | verified set | exact | 1 |
| 11 | ★ `startRendering()` promise + **bit determinism** | 0 diffs, 3 graphs | `std::thread` topological render | 1 |
| 12 | ★ `currentTime` seconds on the shared epoch | advances with `setTimeout` | `web_apis_now_ms()/1000.0` | 3 |
| 13 | ★ `sampleRate`/`state`/`destination`/`length` | 44100, `suspended`→`closed` | yes | 1 |
| 14 | `audioWorklet`, `addModule`, `AudioWorkletNode`, `AudioParamMap` | secure-only, real-time `process()` | surface only; `process()` on the offline renderer | 2 |
| 15 | `AnalyserNode` | verified defaults | radix-2 FFT | 2 |
| 16 | `BiquadFilter`/`WaveShaper`/`Delay`/`StereoPanner` | verified defaults | direct-form DSP | 1–2 |
| 17 | `Convolver`/`Compressor`/`Panner`/`IIR`/`PeriodicWave` | present | deferred; `createX` throws `NotSupportedError` (§7) | — |
| 18 | `suspend`/`resume`/`close` + `onstatechange` | verified transitions | thenables (documented) | 3 |
| 19 | `baseLatency`/`outputLatency`/`getOutputTimestamp` | `0.01`/`0`/object | honest `0`; never fabricated | 3 |
| 20 | `decodeAudioData` | resolves or rejects `EncodingError` | **always rejects** `EncodingError` (no codec) | 2 |
| 21 | `new Audio()` / `HTMLMediaElement` | full element | separate subsystem; `canPlayType()`→`""`, `play()` rejects | 5 |
| 22 | secure-context gate for `audioWorklet` | `undefined` on `http:` | needs `isSecureContext` (absent) | 2 |
| 23 | `navigator.userActivation` | `{isActive, hasBeenActive}` | data at `script.rs:522-543`, not exposed | 3 |

## 7. Where a deterministic stub is actively misleading

A stub is **acceptable** when the page can observe it and degrade;
**misleading** when it cannot tell and therefore ships broken behaviour
that passes its own smoke tests. Ranked by cost of the lie:

| # | Stub | Why it is a lie | Correct v1 |
|---|---|---|---|
| 1 | `OfflineAudioContext` rendering silence | The promise resolves, `length`/`numberOfChannels`/`sampleRate` are right, so every shape-only test passes while audio is silent. Chrome is bit-deterministic here (§3.6), so "real audio is nondeterministic anyway" is not a defence. | render real samples, or throw `NotSupportedError` from `startRendering()` |
| 2 | `AudioContext` reporting `state: "running"` with no output | `resume()` resolving, `onstatechange`, advancing `currentTime` are all correct while nothing is audible; indistinguishable from a muted system. | acceptable **only** with `baseLatency`/`outputLatency` at `0` — a zero latency is the one signal a page can read to conclude "no device" |
| 3 | `AnalyserNode` returning zeros | `-Infinity`/`0` frequency data and `128` time-domain data is the "silence" answer, indistinguishable from a legitimately quiet graph. Visualizers and beat detection break while every call succeeds. | ship the real FFT, or throw |
| 4 | `decodeAudioData` resolving a fabricated buffer | Resolving answers "did my file decode?" *yes* — a lie a page acts on. | **reject** `EncodingError` (Chrome's own error for undecodable data) |
| 5 | `AudioWorkletNode` accepting an unregistered name | Chrome throws `InvalidStateError: ... not defined in AudioWorkletGlobalScope` (§3.8); a permissive stub turns a typo into a silent no-op. | gate-check registration even in the surface-only phase |
| 6 | `AudioParam` storing automation but ignoring it | Every call "works"; the audio is wrong in a way only listening reveals — subtler, and therefore worse, than silence. | implement the seven methods (~150 lines), or throw |
| 7 | `play()` resolving on `HTMLMediaElement` | Resolving implies playback started. | reject with `NotSupportedError` |
| 8 | `canPlayType()` answering `"probably"` | Makes a page choose the `<audio>` path over its Web Audio fallback. | `""` only |
| 9 | Fabricated `baseLatency`/`outputLatency` | Chrome reports measured values (`0.01`, `0.0232…` for `latencyHint: "playback"`); inventing plausible numbers is worse than `0` because `0` is testable. | honest `0` |
| 10 | `Audio` element reporting `duration: NaN`, `readyState: 4`, `error: null` | Those values mean "loaded and playable". | `readyState: 0` + `error: null` — the verified Chrome defaults for a fresh `new Audio()` |

The rule the plan follows: **every stub either throws the `DOMException`
Chrome would throw, or returns what Chrome returns for an object that has
not done anything yet — never what Chrome returns for one that
succeeded.**

## 8. Verification notes

Every `file:line` was read at `HEAD 13bf962` (`bindings.rs` 62,832 lines,
`lib.rs` 238, `event_loop.rs` 1,271). Every "verified" claim came from a
live `evaluate` against Chromium 158 during this audit, with the
secure-context distinction re-checked on `http://example.com`. Absence
claims come from the greps quoted in §1 and the verdict table. No source
files were edited: `git status --porcelain` lists only the pre-existing
untracked `.playwright-mcp/` and
`crates/bowser_js/src/bindings_dataview.rs`, plus this document. No tests
were run (nothing changed); no commits were made.
