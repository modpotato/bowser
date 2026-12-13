# Bowser

A from-scratch web browser engine in Rust. Standard-library first, minimal
dependencies, WebGPU rendering, extreme performance.

The goal: a smaller footprint and faster than every modern browser, loading
90% of real websites, aiming at the same test suites Chromium and Firefox
pass (web-platform-tests, test262).

## Layout

| Crate | Subsystem |
|---|---|
| `crates/bowser_url` | WHATWG URL parser |
| `crates/bowser_encoding` | WHATWG Encoding Standard: label table, BOM sniffing, legacy decoders, meta prescan |
| `crates/bowser_net` | TCP/TLS/HTTP networking, fetch, cookies |
| `crates/bowser_html` | HTML tokenizer + tree construction |
| `crates/bowser_dom` | DOM core, events |
| `crates/bowser_css` | CSS parsing, cascade, values |
| `crates/bowser_layout` | Layout: block, inline, flexbox |
| `crates/bowser_paint` | Display lists, WebGPU renderer |
| `crates/bowser_js` | JavaScript runtime (browser-specific, from scratch) |
| `crates/bowser_wpt` | web-platform-tests harness (scoreboard; pluggable driver; real `BowserDriver` in `bowser_app`) |
| `crates/bowser_app` | Browser binary and windowed UI |

## Building

```sh
cargo build --release
cargo test --workspace
```

### Verify a change against Chromium and Firefox

With the Chromium headless shell and Firefox for Playwright 1.60 already
installed, run the authored loopback corpus:

```sh
cargo build --locked -p bowser_app --bin bowser --target-dir target
uv run tools/popover-parity.py target/debug/bowser --suite all
```

Use `target/debug/bowser.exe` on Windows. The harness starts a new process per
case. Six popover fixtures and seven checkbox fixtures test both completed
script execution and exact 320×240 pixel output. A green marker records
completion; the red panel depends on the real popover or CSS `:checked` state.
The cancellation case checks restoration of both checkbox flags, then clears
the mixed flag before painting because Chromium and Firefox disagree on
`:checked` while indeterminate.

Seven more cases (`--suite bitmap`) decode an inline PNG sprite, crop or
resize it with `createImageBitmap`, and paint with `getContext("2d").drawImage`.
They check snapshots across resize and close, transparent padding, and errors
on closed bitmaps or zero-sized crops. The red pixels come from the canvas
backing store, not a styled element. This first path supports data-URL images,
canvas and bitmap sources with integer, nearest-neighbour drawing. It is not
a full Canvas API: network images, Blob and ImageData sources are not covered.

The script case (`--suite script`) builds a 25,000-row string in one script.
A second script checks the original snapshot and the appended result before
painting the panel. To measure append scaling without browser startup costs:

```sh
cargo test --locked -p bowser_js --lib str_append_bench_100k -- --test-threads=1 --nocapture
```

For a raw capture, use `--headless --cpu --rgba-out frame.rgba`. That creates
a **new** RGBA8 file and refuses to overwrite an existing one. Omitting
`--rgba-out` retains the binary stdout stream, which desktop overlays can
pollute with their own diagnostics.

These checks do not cover radio groups, form reset,
native widget drawing or general web compatibility. Timings include process
startup and different transport costs; sampled RSS is not private memory.

See `AGENTS.md` for contributor guidance.
