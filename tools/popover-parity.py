# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.60.0", "Pillow==13.0.0", "psutil==7.2.2"]
# ///
"""Local post-load popover regression, NOT WPT, test262 or a browser speed ranking.

  cargo build --locked -p bowser_app --bin bowser
  uv run tools/popover-parity.py path/to/bowser

Requires the matching Playwright Chromium headless shell and Firefox already
installed. Only loopback documents, no downloads. Each engine gets a fresh
process per case. Browser launch to raw bytes (Bowser) or PNG (Playwright)
includes automation and different transports; RSS is sampled sum over new
descendants, not private memory. Figures diagnose gross changes, not parity.
"""
import argparse
import hashlib
import io
import os
from contextlib import ExitStack
from urllib.parse import urlsplit
import subprocess
import sys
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


class LocalPage(BaseHTTPRequestHandler):
    def do_GET(self):
        case = CASES.get(urlsplit(self.path).path[1:])
        if not case:
            return self.send_error(404)
        body = document(*case[:2])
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
    run = subprocess.run(
        [exe, "--headless", "--cpu", "--viewport", "320x240", url],
        stdout=subprocess.PIPE, check=True, timeout=40,
        env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
    )
    elapsed = time.perf_counter() - start
    if len(run.stdout) != 4 * SIZE[0] * SIZE[1]:
        raise ValueError(f"Corrupt RGBA stream: {len(run.stdout)} bytes")
    return Image.frombytes("RGBA", SIZE, run.stdout).convert("RGB"), "CPU", elapsed


def reference(engine, url, start):
    browser = engine.launch(headless=True)
    try:
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        page.route("**/*", lambda r: r.continue_() if r.request.url == url else r.abort())
        page.goto(url)
        png = page.screenshot()
        elapsed = time.perf_counter() - start
        return Image.open(io.BytesIO(png)).convert("RGB"), browser.version, elapsed
    finally:
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bowser", type=Path)
    exe = parser.parse_args().bowser.resolve(strict=True)
    print("Bowser SHA256", hashlib.sha256(exe.read_bytes()).hexdigest())
    failures = 0
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalPage) as server, sync_playwright() as pw, ExitStack() as cleanup:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cleanup.callback(server.shutdown)
        for name, (_, _, location) in CASES.items():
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
