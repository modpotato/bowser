# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.60.0", "Pillow==13.0.0", "psutil==7.2.2"]
# ///
"""Local post-load popover, form control, canvas and script regressions, NOT WPT, test262 or a browser speed ranking.

  cargo build --locked -p bowser_app --bin bowser
  uv run tools/popover-parity.py path/to/bowser --suite all

Requires the matching Playwright Chromium headless shell and Firefox already
installed. Only loopback documents, no downloads. Each engine gets a fresh
process per case. Browser launch to raw bytes (Bowser) or PNG (Playwright)
includes automation and different transports; RSS is sampled sum over new
descendants, not private memory. Figures diagnose gross changes, not parity.
"""
import argparse
import base64
import hashlib
import io
import os
from contextlib import ExitStack
from urllib.parse import urlsplit
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Node in Playwright cannot resolve Windows extended-length drive paths from uv.
if sys.platform == "win32":
    sys.path[:] = [x[4:] if x.startswith("\\\\?\\") and x[5:7] == ":\\" else x for x in sys.path]

import psutil
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

CENTER = (110, 96)
CASES = {
    # Name: CSS override, synchronous load callback, expected red rectangle origin.
    "promoted-relative": (
        "position:relative;left:34px;top:26px;right:auto;bottom:auto;margin:0",
        "menu.showPopover()", (34, 26),
    ),
    "activation": ("", "button.click()", CENTER),
    "click-twice": ("", "button.click(); button.click()", None),
    "prevent-default": (
        "", """button.addEventListener("click", function(e) {
            e.preventDefault(); seen++;
        }); button.click(); if (seen !== 1) return""", None,
    ),
    "listener": (
        "", """button.removeAttribute("popovertarget");
        button.addEventListener("click", function(e) {
            if (!e.isTrusted && e.bubbles && e.cancelable) menu.showPopover();
        }); button.click()""", CENTER,
    ),
    "disabled": ("", 'button.setAttribute("disabled", ""); button.click()', None),
}
SIZE = (320, 240)


def document(css, action):
    # Green 8x8 completion marker: a script exception cannot pass a hidden case.
    return f"""<!doctype html><style>
    body {{margin:0}}
    #menu {{width:100px;height:48px;padding:0;border:0;background:red;{css}}}
    #done {{width:8px;height:8px}}
    </style><div id="done"></div><div style="height:172px"></div>
    <button id="open" hidden type="button" popovertarget="menu"></button>
    <div id="menu" popover></div>
    <script>window.addEventListener("load", function() {{
        var button = document.getElementById("open");
        var menu = document.getElementById("menu");
        var seen = 0;
        {action};
        document.getElementById("done").setAttribute("style", "background:lime");
    }});</script>""".encode()


# Check the rendered result *and* the DOM/event trace. These documents and
# popovers share the same green completion square and exact pixel oracle.
CHECKED = (0, 8)
CHECKS = {
    "initial-checked": ("checked", "if (!box.checked || !box.defaultChecked) return", CHECKED),
    "pre-activation": ("", """
        box.addEventListener('click', function(e) {
            if (box.checked && !e.isTrusted && e.cancelable) order += 'C';
            box.click();
        });
        parentBox.addEventListener('input', function(e) {
            if (e.target === box && e.isTrusted && !e.cancelable) order += 'I';
        });
        box.addEventListener('change', function(e) {
            if (e.bubbles && e.isTrusted && !e.cancelable) order += 'H';
        });
        box.click();
        if (order !== 'CIH' || !box.checked || box.defaultChecked || box.hasAttribute('checked')) return;
    """, CHECKED),
    "canceled": ("checked", """
        box.indeterminate = true;
        box.addEventListener('click', function(e) {
            if (!box.checked && !box.indeterminate) order += 'C';
            e.preventDefault();
        });
        box.addEventListener('input', function() {order += 'I';});
        box.addEventListener('change', function() {order += 'H';});
        box.click();
        if (order !== 'C' || !box.checked || !box.indeterminate) return;
        // Chromium and Firefox disagree on :checked while mixed. Assert the
        // restored value above, then clear the mixed flag before painting.
        box.indeterminate = false;
    """, CHECKED),
    "dirty-state": ("", """
        box.defaultChecked = true;
        if (!box.checked || !box.hasAttribute('checked')) return;
        box.checked = false;
        box.removeAttribute('checked');
        box.setAttribute('checked', '');
        if (box.checked || !box.defaultChecked) return;
    """, None),
    "disabled": ("disabled", """
        box.addEventListener('click', function() {order += 'C';});
        box.click();
        if (box.checked !== false || order !== '') return;
    """, None),
    "two-toggles": ("", """
        box.addEventListener('change', function() {order += box.checked ? '1' : '0';});
        box.click(); box.click();
        if (box.checked || order !== '10') return;
    """, None),
    "detached": ("", """
        var fresh = document.createElement('input');
        fresh.setAttribute('type','checkbox');
        fresh.addEventListener('click', function() {order += 'C';});
        fresh.addEventListener('input', function() {order += 'I';});
        fresh.addEventListener('change', function() {order += 'H';});
        fresh.click();
        if (!fresh.checked || order !== 'C') return;
        box.checked = fresh.checked;
    """, CHECKED),
}


def check_document(attrs, action):
    return f"""<!doctype html><style>
    body {{margin:0}}
    #done {{width:8px;height:8px}}
    #panel {{width:100px;height:48px}}
    #box:checked + #panel {{background:red}}
    </style><div id="done"></div><div id="holder">
    <input hidden id="box" type="checkbox" {attrs}><div id="panel"></div></div>
    <script>var box = document.getElementById('box');
    window.addEventListener('load', function() {{
        var parentBox = document.getElementById('holder');
        var order = '';
        {action};
        document.getElementById('done').setAttribute('style', 'background:lime');
    }});</script>""".encode()


# Inline lossless sprite: inspect the painted canvas, not a JS-reported hash.
# Each case must also set the marker after its asynchronous assertions.
BITMAPS = {
    "sprite": ("src, 100, 0, 100, 48", """
        if (bmp.width !== 100 || bmp.height !== 48) return;
        ctx.drawImage(bmp, 0, 0);
        bmp.close();
        if (bmp.width !== 0 || bmp.height !== 0) return;
    """, CHECKED),
    "destination": ("src", """
        ctx.drawImage(bmp, 100, 0, 100, 48, 110, 88, 100, 48);
    """, CENTER),
    "snapshot": ("src, 200, 48, -100, -48", """
        var buffer = document.createElement("canvas");
        buffer.width = 100;
        buffer.height = 48;
        var staging = buffer.getContext("2d");
        staging.drawImage(bmp, 0, 0);
        var snapshot = createImageBitmap(buffer);
        buffer.width = buffer.width;
        ctx.drawImage(buffer, 150, 10);
        snapshot.then(function(frozen) {
            ctx.drawImage(frozen, 0, 0);
            done();
        });
        return;
    """, CHECKED),
    "resized-copy": ("src, 110, 0, 50, 24, {resizeWidth:100, resizeHeight:48, resizeQuality:'pixelated'}", """
        if (bmp.width !== 100 || bmp.height !== 48) return;
        var pending = createImageBitmap(bmp);
        bmp.close();
        pending.then(function(copy) {
            ctx.drawImage(copy, 0, 0, 100, 48);
            done();
        });
        return;
    """, CHECKED),
    "outside": ("src, 100, 0, 200, 48", """
        if (bmp.width !== 200) return;
        ctx.drawImage(bmp, 0, 0);
    """, CHECKED),
    "closed": ("src", """
        bmp.close();
        try { ctx.drawImage(bmp, 0, 0); return; }
        catch (e) { if (e.name !== "InvalidStateError") return; }
        createImageBitmap(bmp).then(null, function(e) {
            if (e.name === "InvalidStateError") done();
        });
        return;
    """, None),
    "zero": ("src, 0, 0, 0, 48", "return", None),
}


def bitmap_document(source, action):
    sprite = Image.new("RGB", (200, 48), "blue")
    sprite.paste("red", (100, 0, 200, 48))
    data = io.BytesIO()
    sprite.save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return f"""<!doctype html><style>
    body {{margin:0}} #done {{width:8px;height:8px}}
    canvas {{display:block}}
    </style><div id="done"></div>
    <canvas id="target" width="320" height="232"></canvas>
    <img id="sprite" hidden src="data:image/png;base64,{encoded}">
    <script>window.addEventListener("load", function() {{
        var src = document.getElementById("sprite");
        var target = document.getElementById("target");
        var ctx = target.getContext("2d");
        if (ctx !== target.getContext("2d") || ctx.canvas !== target) return;
        function done() {{
            document.getElementById("done").setAttribute("style", "background:lime");
        }}
        var sync = true;
        createImageBitmap({source}).then(function(bmp) {{
            if (sync) return;
            {action};
            done();
        }}, function(e) {{
            if (e.name === "RangeError" && "{source}" === "src, 0, 0, 0, 48") done();
        }});
        sync = false;
    }});</script>""".encode()


# A feed assembled in a classic script, then read by another script.
# Neither script returns the accumulated string as its completion value.
SCRIPTS = {
    "feed": ("""
        let feed = "";
        for (let i = 0; i < 25000; i++) { feed += "row;"; }
        let snapshot = feed;
        feed += "end";
        0;
    """, """
        if (snapshot.length === 100000 && feed.length === 100003 &&
            feed.slice(-7) === "row;end") done();
    """, CHECKED),
}


def script_document(setup, check):
    return f"""<!doctype html><style>
    body {{margin:0}}
    #done {{width:8px;height:8px}}
    #panel {{width:100px;height:48px}}
    </style><div id="done"></div><div id="panel"></div>
    <script>{setup}</script>
    <script>function done() {{
        document.getElementById('panel').setAttribute('style', 'background:red');
        document.getElementById('done').setAttribute('style', 'background:lime');
    }}
    {check}</script>""".encode()


class LocalPage(BaseHTTPRequestHandler):
    def do_GET(self):
        key = urlsplit(self.path).path[1:]
        if key.startswith("script-"):
            case, render = SCRIPTS.get(key[7:]), script_document
        elif key.startswith("bitmap-"):
            case, render = BITMAPS.get(key[7:]), bitmap_document
        elif key.startswith("check-"):
            case, render = CHECKS.get(key[6:]), check_document
        else:
            case, render = CASES.get(key), document
        if not case:
            return self.send_error(404)
        body = render(*case[:2])
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def measure(render):
    parent = psutil.Process()
    exclude = set(parent.children(recursive=True))  # Playwright transport, not a browser
    done = threading.Event()
    peak = 0

    def sample():
        nonlocal peak
        while not done.wait(0.015):
            rss = 0
            for child in set(parent.children(recursive=True)) - exclude:
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak = max(peak, rss)

    monitor = threading.Thread(target=sample)
    monitor.start()
    start = time.perf_counter()
    try:
        pixels, version, elapsed = render(start)
    finally:
        done.set()
        monitor.join()
    return pixels, version, elapsed, peak


def bowser(exe, url, start):
    # Do not trim a polluted stdout stream or guess which bytes were
    # rendered. The engine creates a new, exclusive raw frame each time.
    with tempfile.TemporaryDirectory() as work:
        raw = Path(work) / "frame.rgba"
        subprocess.run(
            [exe, "--headless", "--cpu", "--rgba-out", raw, "--viewport", "320x240", url],
            stdout=subprocess.DEVNULL, check=True, timeout=40,
            env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
        )
        pixels = raw.read_bytes()
    elapsed = time.perf_counter() - start
    if len(pixels) != 4 * SIZE[0] * SIZE[1]:
        raise ValueError(f"Corrupt RGBA frame: {len(pixels)} bytes")
    return Image.frombytes("RGBA", SIZE, pixels).convert("RGB"), "CPU", elapsed


def reference(engine, url, start):
    browser = engine.launch(headless=True)
    try:
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        page.route("**/*", lambda r: r.continue_() if r.request.url == url else r.abort())
        page.goto(url)
        if "/bitmap-" in url:
            page.wait_for_selector("#done[style]", timeout=4000)
        png = page.screenshot()
        elapsed = time.perf_counter() - start
        return Image.open(io.BytesIO(png)).convert("RGB"), browser.version, elapsed
    finally:
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bowser", type=Path)
    parser.add_argument("--suite", choices=("popover", "checkbox", "bitmap", "script", "all"), default="popover")
    args = parser.parse_args()
    exe = args.bowser.resolve(strict=True)
    cases = dict(CASES) if args.suite in ("popover", "all") else {}
    if args.suite in ("bitmap", "all"):
        cases.update({"bitmap-" + key: case for key, case in BITMAPS.items()})
    if args.suite in ("checkbox", "all"):
        cases.update({"check-" + key: case for key, case in CHECKS.items()})
    if args.suite in ("script", "all"):
        cases.update({"script-" + key: case for key, case in SCRIPTS.items()})
    print("Bowser SHA256", hashlib.sha256(exe.read_bytes()).hexdigest())
    failures = 0
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalPage) as server, sync_playwright() as pw, ExitStack() as cleanup:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cleanup.callback(server.shutdown)
        for name, (_, _, location) in cases.items():
            url = f"http://127.0.0.1:{server.server_port}/{name}"
            expected = Image.new("RGB", SIZE, "white")
            expected.paste("lime", (0, 0, 8, 8))
            if location:
                x, y = location
                expected.paste("red", (x, y, x + 100, y + 48))
            for engine in (pw.chromium, pw.firefox, None):
                label = engine.name if engine else "bowser"
                frame, version, seconds, peak = measure(
                    lambda t: reference(engine, url, t) if engine else bowser(exe, url, t)
                )
                if frame.size != SIZE:
                    raise ValueError(f"{label}: unexpected size {frame.size}")
                diff = ImageChops.difference(frame, expected).getbbox()
                failures += int(bool(diff))
                print(name, label, version, f"{seconds*1000:.0f}ms",
                      f"{peak/2**20:.1f}MiB sampled" if peak else "RSS unavailable",
                      f"FAIL diff bounds={diff}" if diff else "PASS", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
