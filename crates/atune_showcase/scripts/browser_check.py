#!/usr/bin/env python3
"""Drive the built live demo in headless Chrome and check its acceptance rules.

Usage (after `trunk build` of the showcase into SITE and of the gallery into
SITE/gallery):

    cargo run -p atune_showcase -- --trials > HOST
    cargo run -p atune_showcase -- --trials --seed 7 --budget 324 --run cartpole/tpe/asha --run rastrigin/tpe/none \
        --run rosenbrock/grid/none --run himmelblau/gp/asha --run ackley/cmaes/none > CONFIGURED
    python3 crates/atune_showcase/scripts/browser_check.py --site SITE --host HOST --configured CONFIGURED --out OUT

The host prints every problem × sampler × scheduler combination, CartPole
and the default custom formula included; the check runs a cross-section of
them (`RUNS`: every sampler, every scheduler, every problem, real CartPole
training under no scheduler, pruners, PBT and Freeze-thaw, and mixed
combinations) in the browser, checks the default CartPole page: its
landscape computed in the page, the policy panel, the copy) and captures it
mid-run and done, then types, applies, links and draws custom functions
and runs the `CONFIGURED_RUNS` with the seed, trial count, speed and
view set from the query and from the controls. It also checks the
portfolio's demo kit v1: its script and tokens, its scheme order (dark by
default whatever the system prefers, then a choice saved by the header's
toggle, a `#light`/`#dark` fragment over that, and an embedding page's scheme,
followed live, over all), the toggle hidden when embedded, the links back to
the portfolio, the status wording, and the description and Open Graph tags.
With WebGL2 withheld, or the page binary's glue or module request blocked,
startup must end in the kit's failure wording with the app's controls
disabled. Every model map comes from the model
worker, and a second copy of the site with the worker's loader withheld
(`/0.1.1/demo/`) must fall back to the in-frame model, finish the map, and
hover the same exact reading as the worker. Every browser run must
list the host's trials exactly as the page's table formats them.
Bit-exactness is per platform for samplers that use transcendental functions
(`docs/concepts/determinism.md`), so only the unscheduled Random digests
(`EXACT_RUNS`: Rastrigin's, and CartPole's, whose training is basic
arithmetic) must equal the host's; other digests must repeat exactly within
the browser build (Pause/Resume and Reset).

The site is served from a loopback origin under a versioned path
(`/0.1.0/demo/`) beside an embedding parent page. Chrome gets the gallery
harness's SwiftShader WebGL2 flags, which request but do not guarantee a
software renderer; the report records the renderer each run used. The
protocol client and PNG inspection come from
`crates/atune_gui/scripts/cdp_capture.py`. Captures and a JSON report are
written to OUT.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "atune_gui" / "scripts"))

from cdp_capture import (  # noqa: E402
    DevTools,
    browser_websocket_url,
    capture_screenshot,
    inspect_png,
    websocket_url,
)

VERSION_PATH = "/0.1.0/demo/"
# The same build with the model worker's loader withheld, so the page's
# `WorkerService` fails to start and the showcase falls back to the in-frame
# model path.
NO_WORKER_PATH = "/0.1.1/demo/"
WORKER_LOADER = "atune_showcase_model_loader.js"
# Trial, x, y, value, best so far, outcome, trial seed.
TABLE_COLUMNS = 7
# The browser runs, as `function/sampler/scheduler`: every sampler alone on
# Rastrigin, TPE under every scheduler, TPE on every function, mixed
# combinations that pair the remaining samplers with schedulers on other
# functions, and CartPole trained unscheduled, pruned, forked and paused.
RUNS = (
    *(
        f"rastrigin/{sampler}/none"
        for sampler in (
            "random",
            "grid",
            "qmc",
            "tpe",
            "cmaes",
            "gp",
            "nsga2",
            "dehb",
            "carbs",
        )
    ),
    *(
        f"rastrigin/tpe/{scheduler}"
        for scheduler in (
            "median",
            "asha",
            "hyperband",
            "wilcoxon",
            "patient",
            "pbt",
            "pb2",
            "freeze-thaw",
        )
    ),
    *(f"{function}/tpe/none" for function in ("ackley", "rosenbrock", "himmelblau")),
    "ackley/dehb/hyperband",
    "himmelblau/carbs/median",
    "rosenbrock/grid/pbt",
    "himmelblau/gp/freeze-thaw",
    "ackley/nsga2/pb2",
    "rosenbrock/qmc/wilcoxon",
    "himmelblau/random/asha",
    "ackley/cmaes/patient",
    "custom/tpe/none",
    "custom/gp/asha",
    "cartpole/random/none",
    "cartpole/tpe/none",
    "cartpole/tpe/asha",
    "cartpole/cmaes/median",
    "cartpole/random/pbt",
    "cartpole/gp/freeze-thaw",
    "cartpole/dehb/hyperband",
)
DEFAULT_FORMULA = "0.1*(x^2 + y^2) - 3*exp(-((x - 2)^2 + (y + 1)^2)/2)"
RANDOM_RUN = "rastrigin/random/none"
# The default page's run (no `function` key) and its Random run.
DEFAULT_RUN = "cartpole/tpe/none"
CARTPOLE_RANDOM_RUN = "cartpole/random/none"
# The runs whose digest must equal the host's bit for bit.
EXACT_RUNS = (RANDOM_RUN, CARTPOLE_RANDOM_RUN)
# What each scheduled CartPole run must show in its outcomes: real training
# stopped by a pruner, forked by PBT, paused by Freeze-thaw.
CARTPOLE_EVENTS = {
    "cartpole/tpe/asha": "pruned at step",
    "cartpole/cmaes/median": "pruned at step",
    "cartpole/random/pbt": "fork of",
    "cartpole/gp/freeze-thaw": "paused at step",
    "cartpole/dehb/hyperband": "pruned at step",
}
# The learner's landscape: 49 × 49 cells, one training run each.
LANDSCAPE_CELLS = 49 * 49
# The runs repeated with another seed and trial count, against the host's
# `--seed CONFIGURED_SEED --budget CONFIGURED_BUDGET --run ...` output: the
# budget is past the former 256-trial cap, Grid's 18 × 18 lattice fills it
# exactly, GP-EI under ASHA and CMA-ES
# exercise the model map and the search-distribution overlay, and CartPole
# under ASHA prunes real training.
CONFIGURED_SEED = 7
CONFIGURED_BUDGET = 324
CONFIGURED_RUNS = (
    "cartpole/tpe/asha",
    "rastrigin/tpe/none",
    "rosenbrock/grid/none",
    "himmelblau/gp/asha",
    "ackley/cmaes/none",
)
# The speed slider's positions, slowest first (`app::Pace::ALL`).
PACES = ("crawl", "slow", "normal", "quick", "fast", "max")
EMBED_PAGE = """<!DOCTYPE html>
<html data-theme="dark"><head><meta charset="utf-8"><title>embed</title></head><body>
<script>
  window.__messages = [];
  window.addEventListener("message", (event) => {
    window.__messages.push({origin: event.origin, data: event.data});
  });
  // The host's scheme must outrank a saved choice and a fragment.
  localStorage.setItem("theme", "light");
</script>
<div style="height: 1400px">The demo is below the fold; loading it must not scroll here.</div>
<iframe id="demo" src="/0.1.0/demo/#light" width="1100" height="760"></iframe>
</body></html>
"""
# An embedding page defines its own objective through the unmodified build's
# problem seam, the `function=custom` and `f` query keys.
# The minimum, 0 at (2.5, -1.25), is a point of the 129 × 129 scan's grid.
HOST_FORMULA = "abs(x-2.5)+(y+1.25)^2"
HOST_QUERY = (
    "?function=custom&sampler=random&scheduler=none&seed=11&trials=40&pace=fast&f="
    + urllib.parse.quote(HOST_FORMULA, safe="")
)
EMBED_HOST_PAGE = EMBED_PAGE.replace(
    'src="/0.1.0/demo/#light"', f'src="/0.1.0/demo/{HOST_QUERY}"'
)
EMBED_HOST_BAD_PAGE = EMBED_PAGE.replace(
    'src="/0.1.0/demo/#light"', 'src="/0.1.0/demo/?function=custom&f=sin("'
)
# The demo kit v1's `--demo-bg` in each scheme, as computed styles report it.
KIT_LIGHT_BACKGROUND = "rgb(255, 255, 255)"
KIT_DARK_BACKGROUND = "rgb(31, 31, 31)"
KIT_HOME = {
    "header": "https://andrejorsula.github.io/",
    "footer": "https://andrejorsula.github.io/demos/",
}
CLAIM_WORDS = ("outperform", "better than", "beats", "superior", "worse than", "wins")
# The kit's failure wording, as `report_startup_error` writes it, and the page's
# own fallback when the WebAssembly never starts.
STARTUP_FAILURE_STATUS = (
    "The atune demo is unavailable right now. Reload the page, or open it in a "
    "current browser with WebGL2 and WebAssembly enabled."
)
# The app's actions, which a failed startup leaves disabled; the kit's scheme
# toggle stays usable.
APP_CONTROLS = (
    "atune-toggle",
    "atune-step",
    "atune-reset",
    "atune-function",
    "atune-sampler",
    "atune-scheduler",
    "atune-budget",
    "atune-seed",
    "atune-random-seed",
    "atune-pace",
    "atune-map",
    "atune-chart",
    "atune-contours",
    "atune-formula",
    "atune-apply",
    "atune-brush",
    "atune-brush-size",
    "atune-copy",
)
# The page binary's requests a load failure blocks: Trunk's loader imports the
# wasm-bindgen glue, then awaits `init` on the module. The model worker's
# `atune_showcase_model*` files match neither pattern.
BLOCKED_STARTUP = {
    "glue": "*/atune_showcase-*.js",
    "wasm": "*/atune_showcase-*_bg.wasm",
}
PAGE_DESCRIPTION = "Try atune in your browser: choose a sampler and scheduler to train a CartPole policy."
PAGE_METADATA = {
    "description": PAGE_DESCRIPTION,
    "og:type": "website",
    "og:site_name": "atune",
    "og:url": "https://andrejorsula.github.io/atune/latest/demo/",
    "og:title": "atune live demo",
    "og:description": PAGE_DESCRIPTION,
    "og:image": "https://andrejorsula.github.io/img/social-cards/atune.webp",
    "og:image:type": "image/webp",
    "og:image:width": "1200",
    "og:image:height": "630",
    "og:image:alt": "The atune live demo: trial values of a CartPole search and "
    "the best policy balancing its pole",
    "twitter:card": "summary_large_image",
}


class Failure(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "text/javascript",
    }

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def serve(root: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def launch_chrome(chrome: str, port: int, profile: Path) -> subprocess.Popen[bytes]:
    # Headless Chrome needs no display, and inheriting one can break it: a
    # An inherited display can prevent headless Chrome from initializing
    # WebGL2, so do not pass either display variable to the browser.
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("DISPLAY", "WAYLAND_DISPLAY")
    }
    return subprocess.Popen(
        [
            chrome,
            "--headless=new",
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            f"--user-data-dir={profile}",
            "--password-store=basic",
            "--window-size=1280,800",
            "--force-device-scale-factor=1",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--disable-extensions",
            "--no-proxy-server",
            "--run-all-compositor-stages-before-draw",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )


class BrowserPage(DevTools):
    """A page target whose owning browser context is disposed on disconnect."""

    def __init__(
        self,
        websocket: str,
        expected_port: int,
        browser: DevTools,
        context_id: str,
    ) -> None:
        super().__init__(websocket, expected_port)
        self._browser = browser
        self._context_id = context_id
        self._context_disposed = False

    def disconnect(self) -> None:
        if self._context_disposed:
            return
        try:
            super().disconnect()
        except OSError:
            pass
        self._browser.call(
            "Target.disposeBrowserContext",
            {"browserContextId": self._context_id},
        )
        self._context_disposed = True


class Browser:
    def __init__(self, cdp_port: int, origin: str, timeout: float) -> None:
        self.port = cdp_port
        self.origin = origin
        self.timeout = timeout
        self.browser = DevTools(
            browser_websocket_url(cdp_port, time.monotonic() + timeout), cdp_port
        )

    def page(
        self,
        path: str,
        width: int = 1280,
        height: int = 800,
        media: list[dict[str, str]] | None = None,
        before_navigation_script: str | None = None,
        blocked_urls: list[str] | None = None,
    ) -> BrowserPage:
        context = self.browser.call(
            "Target.createBrowserContext",
            {
                "disposeOnDetach": True,
                "originsWithUniversalNetworkAccess": [self.origin],
            },
        )["result"]["browserContextId"]
        page: DevTools | None = None
        try:
            target = self.browser.call(
                "Target.createTarget",
                {"url": "about:blank", "browserContextId": context},
            )["result"]["targetId"]
            page = BrowserPage(
                websocket_url(self.port, time.monotonic() + self.timeout, target),
                self.port,
                self.browser,
                context,
            )
            page.call("Page.enable")
            page.call("Runtime.enable")
            page.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": 1,
                    "mobile": width < 600,
                    "screenWidth": width,
                    "screenHeight": height,
                },
            )
            if media:
                page.call("Emulation.setEmulatedMedia", {"features": media})
            if before_navigation_script:
                page.call(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": before_navigation_script},
                )
            if blocked_urls:
                # Fails matching requests as a network error, frames included.
                page.call("Network.enable")
                page.call("Network.setBlockedURLs", {"urls": blocked_urls})
            page.call("Page.navigate", {"url": self.origin + path})
            return page
        except BaseException:
            try:
                if page is not None:
                    page.disconnect()
                else:
                    self.browser.call(
                        "Target.disposeBrowserContext",
                        {"browserContextId": context},
                    )
            except Exception:
                pass
            raise


def wait_for(page: DevTools, expression: str, timeout: float, what: str) -> object:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = page.evaluate(expression)
        except RuntimeError:
            value = None
        if value:
            return value
        time.sleep(0.05)
    raise Failure(f"timed out waiting for {what}")


def state(page: DevTools) -> dict[str, object]:
    value = page.evaluate(
        "(() => { const r = document.getElementById('atune-showcase').dataset; "
        "return {state: r.state, run: r.run, function: r.function, sampler: r.sampler, "
        "scheduler: r.scheduler, trials: Number(r.trials), "
        "generation: Number(r.generation), digest: r.digest, best: r.best, "
        "status: document.getElementById('atune-status').textContent, "
        "errors: Number(document.getElementById('atune-console-errors').dataset.count)}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected state {value!r}")
    return value


def ready(page: DevTools, timeout: float) -> None:
    wait_for(
        page,
        "document.querySelector('#atune_canvas[data-atune-ready=\"true\"]') !== null "
        "&& document.getElementById('atune-showcase').dataset.state === 'ready'",
        timeout,
        "showcase readiness",
    )


def dataset(page: DevTools) -> dict[str, str]:
    value = page.evaluate("({...document.getElementById('atune-showcase').dataset})")
    if not isinstance(value, dict):
        raise Failure(f"unexpected dataset {value!r}")
    return value


def controls(page: DevTools) -> dict[str, object]:
    """The values the page's run and view controls show."""

    value = page.evaluate(
        "(() => { const v = (id) => document.getElementById(id); return {"
        "function: v('atune-function').value, sampler: v('atune-sampler').value, "
        "scheduler: v('atune-scheduler').value, budget: v('atune-budget').value, "
        "seed: v('atune-seed').value, pace: v('atune-pace').value, "
        "pace_label: v('atune-pace-label').textContent, map: v('atune-map').value, "
        "chart: v('atune-chart').value, contours: v('atune-contours').checked, "
        "stage: v('atune-stage').dataset.map, "
        "run_error: v('atune-run-error').textContent, "
        "share: v('atune-share').getAttribute('href')}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected controls {value!r}")
    return value


def table(page: DevTools) -> list[list[str]]:
    rows = page.evaluate(
        "[...document.querySelectorAll('#atune-trials tr')].reverse()"
        ".map(r => [...r.children].map(c => c.textContent))"
    )
    if not isinstance(rows, list):
        raise Failure(f"unexpected table {rows!r}")
    return rows


def type_into(page: DevTools, element_id: str, value: str) -> None:
    """Sets a field's value and commits it, as leaving the field does."""

    page.evaluate(
        f"(() => {{ const s = document.getElementById({json.dumps(element_id)}); "
        f"s.value = {json.dumps(value)}; s.dispatchEvent(new Event('change')); return true; }})()"
    )


def slide(page: DevTools, pace: str) -> None:
    page.evaluate(
        "(() => { const s = document.getElementById('atune-pace'); "
        f"s.value = '{PACES.index(pace)}'; s.dispatchEvent(new Event('input')); return true; }})()"
    )


def plot(page: DevTools, attribute: str) -> list[float] | None:
    """A painted panel's rectangle in canvas points, from `data-*-plot`."""

    text = page.evaluate(
        f"document.getElementById('atune-showcase').dataset.{attribute} ?? ''"
    )
    if not text:
        return None
    return [float(part) for part in str(text).split(",")]


def click(page: DevTools, element_id: str) -> None:
    page.evaluate(f"(document.getElementById({json.dumps(element_id)}).click(), true)")


def choose(page: DevTools, element_id: str, value: str) -> None:
    page.evaluate(
        f"(() => {{ const s = document.getElementById({json.dumps(element_id)}); "
        f"s.value = {json.dumps(value)}; s.dispatchEvent(new Event('change')); return true; }})()"
    )


def run_to_done(page: DevTools, timeout: float) -> dict[str, object]:
    wait_for(
        page,
        "document.getElementById('atune-showcase').dataset.state === 'done'",
        timeout,
        "the run to finish",
    )
    return state(page)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise Failure(message)


def capture(
    page: DevTools, out: Path, name: str, size: tuple[int, int]
) -> dict[str, object]:
    # Two animation frames so the last DOM and canvas update are composited.
    page.evaluate(
        "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))"
    )
    png = capture_screenshot(page)
    dimensions, colors = inspect_png(png)
    check(dimensions == size, f"{name}: screenshot is {dimensions}, expected {size}")
    check(colors >= 16, f"{name}: screenshot has only {colors} colors")
    path = out / f"{name}.png"
    path.write_bytes(png)
    return {"png": str(path), "size": list(dimensions)}


def read_host(path: Path) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """Parse `atune_showcase --trials`: per-run digests and table rows.

    Summary lines are space-separated `key=value` pairs starting with `run=`;
    trial rows are tab-separated, the run key first, because the outcome cell
    contains spaces.
    """

    digests: dict[str, str] = {}
    rows: dict[str, list[list[str]]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("run="):
            pairs = dict(field.split("=", 1) for field in line.split())
            digests[pairs["run"]] = pairs["digest"]
        elif line:
            fields = line.split("\t")
            rows.setdefault(fields[0], []).append(fields[1:])
    return digests, rows


def run_query(key: str) -> str:
    function, sampler, scheduler = key.split("/")
    return f"?function={function}&sampler={sampler}&scheduler={scheduler}"


def scenario_runs(
    browser: Browser,
    host: tuple[dict[str, str], dict[str, list[list[str]]]],
    out: Path,
    timeout: float,
) -> dict:
    digests, host_rows = host
    results = {}
    for key in RUNS:
        expected = host_rows[key]
        page = browser.page(f"{VERSION_PATH}{run_query(key)}&pace=fast")
        try:
            ready(page, timeout)
            check(state(page)["run"] == key, f"{key}: query not applied")
            click(page, "atune-toggle")
            final = run_to_done(page, timeout)
            check(
                final["trials"] == len(expected),
                f"{key}: {final['trials']} rows, host has {len(expected)}",
            )
            table = page.evaluate(
                "[...document.querySelectorAll('#atune-trials tr')].reverse()"
                ".map(r => [...r.children].map(c => c.textContent))"
            )
            check(
                isinstance(table, list)
                and len(table) == len(expected)
                and all(len(row) == TABLE_COLUMNS for row in table),
                f"{key}: the table is not {len(expected)} rows of {TABLE_COLUMNS} cells",
            )
            mismatch = next(
                (
                    (index, ours, theirs)
                    for index, (ours, theirs) in enumerate(zip(table, expected))
                    if ours != theirs
                ),
                None,
            )
            check(
                mismatch is None,
                f"{key}: table differs from the host run at {mismatch}",
            )
            final["host_digest"] = digests[key]
            final["renderer"] = renderer(page)
            if key in EXACT_RUNS:
                check(
                    final["digest"] == digests[key],
                    f"{key}: digest {final['digest']} != host {digests[key]}",
                )
            if key in CARTPOLE_EVENTS:
                event = CARTPOLE_EVENTS[key]
                check(
                    any(event in row[5] for row in table),
                    f"{key}: no outcome says {event!r}",
                )
            if key.startswith("cartpole/"):
                final["policy"] = policy_panel(page, key)
            best_rows = page.evaluate(
                "document.querySelectorAll('#atune-trials tr.best').length"
            )
            has_best = any(row[4] != "—" for row in expected)
            check(
                best_rows == int(has_best), f"{key}: {best_rows} highlighted best rows"
            )
            wasm = page.evaluate(
                "performance.getEntriesByType('resource').filter(e => e.name.endsWith('.wasm')).length"
            )
            check(wasm == 1, f"{key}: {wasm} wasm modules loaded")
            text = str(page.evaluate("document.body.innerText")).lower()
            claims = [word for word in CLAIM_WORDS if word in text]
            check(not claims, f"{key}: comparative claim text {claims}")
            final["capture"] = capture(
                page, out, f"desktop-{key.replace('/', '-')}-done", (1280, 800)
            )
            check(final["errors"] == 0, f"{key}: console errors")
            results[key] = final
        finally:
            page.disconnect()
    return results


def policy_panel(page: DevTools, what: str) -> list[float]:
    """The policy panel's rectangle: painted, a strip below the maps and the
    chart, in the canvas."""

    frames(page)
    canvas = page.evaluate(
        "(() => { const r = document.getElementById('atune_canvas').getBoundingClientRect(); "
        "return [r.width, r.height]; })()"
    )
    panel = plot(page, "policyPlot")
    chart = plot(page, "chartPlot")
    heatmap = plot(page, "plot")
    check(
        isinstance(canvas, list)
        and panel is not None
        and chart is not None
        and heatmap is not None
        and panel[2] >= 250
        and panel[3] >= 150
        and panel[0] >= 0
        and panel[1] >= chart[1] + chart[3]
        and panel[1] >= heatmap[1] + heatmap[3]
        and panel[0] + panel[2] <= canvas[0] + 0.5
        and panel[1] + panel[3] <= canvas[1] + 0.5,
        f"{what}: policy panel {panel} against chart {chart} in canvas {canvas}",
    )
    return panel


def scenario_default(browser: Browser, expect: str, out: Path, timeout: float) -> dict:
    """The page without a query: CartPole with TPE. Its landscape is
    trained in the page a few cells per frame, the policy panel waits for the
    first completed trial, and the run, captured mid-run and done, repeats the
    browser's own `DEFAULT_RUN` digest."""

    results: dict[str, object] = {}
    page = browser.page(VERSION_PATH)
    try:
        ready(page, timeout)
        start = state(page)
        shown = controls(page)
        check(
            start["run"] == DEFAULT_RUN
            and shown["function"] == "cartpole"
            and "CartPole" in str(start["status"])
            and dataset(page)["budget"] == "100"
            and shown["budget"] == "100"
            and dataset(page)["pace"] == "max"
            and shown["pace"] == str(PACES.index("max"))
            and shown["pace_label"] == "as fast as possible",
            f"the default page runs {start} with controls {shown}",
        )
        copy = page.evaluate(
            "(() => { const t = (s) => document.querySelector(s).textContent; return {"
            "lead: t('.lead'), note: t('#atune-function-note'), "
            "trial: t('#atune-trial-note'), x: t('#atune-column-x'), "
            "y: t('#atune-column-y'), groups: [...document.querySelectorAll("
            "'#atune-function optgroup')].map(g => g.label), "
            "first: document.querySelector('#atune-function option').value, "
            "stage: document.getElementById('atune-stage').dataset.function, "
            "minimum: getComputedStyle(document.querySelector('.legend-minimum')).display}; })()"
        )
        check(
            isinstance(copy, dict)
            and "CartPole-v1" in copy["lead"]
            and "minimize a function" in copy["lead"]
            and "Augmented Random Search" in copy["note"]
            and "new linear policy" in copy["trial"]
            and "9 epochs" in copy["trial"]
            and copy["x"] == "x: log10 step size"
            and copy["y"] == "y: log10 noise"
            and copy["groups"] == ["Reinforcement learning", "Test functions"]
            and copy["first"] == "cartpole"
            and copy["stage"] == "cartpole"
            and copy["minimum"] == "none",
            f"default page copy: {copy}",
        )
        progress = str(dataset(page).get("landscape", ""))
        check(
            progress == "ready" or progress.endswith(f"/{LANDSCAPE_CELLS}"),
            f"landscape state {progress!r}",
        )
        policy_panel(page, "before the first trial")
        # The default pace finishes within a few frames, so the mid-run
        # capture slows the run down first; the pace never changes the trials.
        slide(page, "quick")
        click(page, "atune-toggle")
        wait_for(
            page,
            "Number(document.getElementById('atune-showcase').dataset.trials) >= 12",
            timeout,
            "a dozen trials at 15 trials/s",
        )
        results["mid_run"] = capture(page, out, "default-cartpole-mid-run", (1280, 800))
        mid = state(page)
        check(mid["state"] == "running", f"mid-run state {mid}")
        slide(page, "max")
        final = run_to_done(page, timeout)
        check(
            final["trials"] == 100 and final["digest"] == expect,
            f"the default run made {final['trials']} rows, digest {final['digest']} "
            f"(the browser's {DEFAULT_RUN} run: {expect})",
        )
        wait_for(
            page,
            "document.getElementById('atune-showcase').dataset.landscape === 'ready'",
            timeout,
            "the CartPole landscape",
        )
        cost = page.evaluate(
            "Number(document.getElementById('atune-showcase').dataset.landscapeMs)"
        )
        check(
            isinstance(cost, (int, float)) and cost > 0,
            f"no landscape timing: {cost!r}",
        )
        results["landscape_ms"] = cost
        results["ms_per_training_run"] = round(cost / LANDSCAPE_CELLS, 3)
        results["policy"] = policy_panel(page, "after the run")
        results["done"] = capture(page, out, "default-cartpole-tpe-done", (1280, 800))
        check(final["errors"] == 0, "console errors on the default page")
        results["digest"] = final["digest"]
    finally:
        page.disconnect()
    return results


def scenario_pause_resume_reset(browser: Browser, runs: dict, timeout: float) -> dict:
    results = {}
    for key in ("rastrigin/cmaes/none", "rastrigin/tpe/freeze-thaw"):
        results[key] = pause_resume_reset(
            browser, key, str(runs[key]["digest"]), timeout
        )
    return results


def pause_resume_reset(browser: Browser, key: str, expect: str, timeout: float) -> dict:
    page = browser.page(f"{VERSION_PATH}{run_query(key)}&pace=fast")
    try:
        ready(page, timeout)
        for _ in range(7):
            click(page, "atune-step")
        held = state(page)
        check(
            held["trials"] == 7 and held["state"] == "paused", f"after 7 steps: {held}"
        )
        time.sleep(1.0)
        check(state(page)["trials"] == 7, "a paused run advanced")
        check(
            page.evaluate("document.getElementById('atune-toggle').textContent")
            == "Resume",
            "toggle does not offer Resume",
        )
        click(page, "atune-toggle")
        resumed = run_to_done(page, timeout)
        check(resumed["digest"] == expect, f"resumed digest {resumed['digest']}")
        click(page, "atune-reset")
        cleared = state(page)
        check(
            cleared["trials"] == 0
            and cleared["state"] == "ready"
            and cleared["generation"] == 1,
            f"after reset: {cleared}",
        )
        rows = page.evaluate("document.querySelectorAll('#atune-trials tr').length")
        check(rows == 0, f"{rows} rows after reset")
        click(page, "atune-toggle")
        again = run_to_done(page, timeout)
        check(again["digest"] == expect, f"reset digest {again['digest']}")
        choose(page, "atune-sampler", "random")
        switched = state(page)
        check(
            switched["sampler"] == "random"
            and switched["trials"] == 0
            and switched["generation"] == 2
            and "Random" in str(switched["status"]),
            f"after sampler change: {switched}",
        )
        choose(page, "atune-sampler", "tpe")
        check(
            "TPE" in str(state(page)["status"]),
            "status did not follow a second sampler change",
        )
        choose(page, "atune-function", "himmelblau")
        choose(page, "atune-scheduler", "pbt")
        combined = state(page)
        check(
            combined["run"] == "himmelblau/tpe/pbt"
            and combined["generation"] == 5
            and "Himmelblau" in str(combined["status"])
            and "PBT" in str(combined["status"]),
            f"after function and scheduler changes: {combined}",
        )
        notes = page.evaluate(
            "['function', 'sampler', 'scheduler', 'trial']"
            ".map(n => document.getElementById(`atune-${n}-note`).textContent)"
        )
        check(
            isinstance(notes, list)
            and "Himmelblau" in notes[0]
            and "TPE" in notes[1]
            and "first 10 trials" in notes[1]
            and "PBT" in notes[2]
            and "checkpoint" in notes[2]
            and "9 training steps" in notes[3],
            f"notes did not follow the run: {notes}",
        )
        return {"held": held, "resumed": resumed["digest"], "reset": again["digest"]}
    finally:
        page.disconnect()


def formula(page: DevTools) -> dict[str, object]:
    value = page.evaluate(
        "(() => { const f = document.getElementById('atune-formula'); return {"
        "value: f.value, invalid: f.getAttribute('aria-invalid'), "
        "error: document.getElementById('atune-formula-error').textContent, "
        "hidden: document.getElementById('atune-custom').hidden, "
        "link: document.getElementById('atune-formula-link').getAttribute('href'), "
        "note: document.getElementById('atune-function-note').textContent}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected formula state {value!r}")
    return value


def set_formula(page: DevTools, text: str) -> None:
    page.evaluate(
        f"(document.getElementById('atune-formula').value = {json.dumps(text)}, true)"
    )


def key(
    page: DevTools, name: str, code: int, modifiers: int = 0, text: str = ""
) -> None:
    for kind in ("keyDown", "keyUp"):
        page.call(
            "Input.dispatchKeyEvent",
            {
                "type": kind,
                "key": name,
                "code": name if len(name) > 1 else f"Key{name.upper()}",
                "windowsVirtualKeyCode": code,
                "modifiers": modifiers,
                "text": text if kind == "keyDown" else "",
            },
        )


def plot_point(
    page: DevTools, u: float, v: float, attribute: str = "plot"
) -> tuple[float, float]:
    """Viewport coordinates of the unit-square point (u, v) of a map.

    The page publishes where the last frame painted the heatmap's square in
    `data-plot` (the model map's in `data-model-plot`), in canvas points, which
    are CSS pixels at this device scale.
    """

    rect = page.evaluate(
        "(() => { const c = document.getElementById('atune_canvas'); "
        "c.scrollIntoView({block: 'center'}); const r = c.getBoundingClientRect(); "
        "return {left: r.left, top: r.top, width: r.width, height: r.height}; })()"
    )
    check(isinstance(rect, dict), f"no canvas rect: {rect!r}")
    frames(page)
    square = plot(page, attribute)
    check(
        square is not None and square[2] >= 200 and abs(square[2] - square[3]) < 0.5,
        f"no square {attribute} map: {square}",
    )
    left, top, side, _ = square
    return rect["left"] + left + side * u, rect["top"] + top + side * (1 - v)


def mouse(page: DevTools, kind: str, x: float, y: float, held: bool) -> None:
    page.call(
        "Input.dispatchMouseEvent",
        {
            "type": kind,
            "x": x,
            "y": y,
            "button": "left" if kind != "mouseMoved" else "none",
            "buttons": 1 if held else 0,
            "clickCount": 1 if kind != "mouseMoved" else 0,
        },
    )


# One drawn term, `± a*exp(-(<x part> + <y part>)/w)`, capturing the signed
# centre offsets.
TERM = re.compile(
    r" ([-+]) [0-9.]+\*exp\(-\((?:\(x ([-+]) ([0-9.]+)\)|x)\^2 \+ "
    r"(?:\(y ([-+]) ([0-9.]+)\)|y)\^2\)/([0-9.]+)\)"
)


def terms(source: str) -> list[tuple[str, float, float, str]]:
    """The drawn terms of `source`: sign, centre x, centre y, and width."""

    found = []
    for match in TERM.finditer(source):
        sign, xs, xv, ys, yv, width = match.groups()
        # `(x - c)` is centred at +c, `(x + c)` at -c.
        cx = 0.0 if xv is None else (float(xv) if xs == "-" else -float(xv))
        cy = 0.0 if yv is None else (float(yv) if ys == "-" else -float(yv))
        found.append((sign, cx, cy, width))
    return found


def frames(page: DevTools, count: int = 3) -> None:
    for _ in range(count):
        page.evaluate("new Promise(r => requestAnimationFrame(() => r(true)))")


def scenario_custom(browser: Browser, out: Path, timeout: float) -> dict:
    results: dict[str, object] = {}
    page = browser.page(f"{VERSION_PATH}?sampler=tpe&pace=fast")
    try:
        ready(page, timeout)
        check(
            formula(page)["hidden"] is True,
            "the formula panel shows for a built-in function",
        )
        choose(page, "atune-function", "custom")
        chosen = state(page)
        shown = formula(page)
        check(
            chosen["run"] == "custom/tpe/none"
            and shown["hidden"] is False
            and shown["value"] == DEFAULT_FORMULA,
            f"choosing Custom: {chosen} {shown}",
        )
        check(
            "global minimum is unknown" in str(shown["note"]),
            f"custom note: {shown['note']}",
        )

        # The canvas description follows the drawing control without changing
        # the run or formula.
        def canvas_label() -> object:
            return page.evaluate(
                "document.getElementById('atune_canvas').getAttribute('aria-label')"
            )

        before_brush_state = state(page)
        before_brush_formula = formula(page)["value"]
        drawing_off = str(canvas_label())
        check(
            "With drawing on" not in drawing_off,
            f"drawing-off canvas description: {drawing_off}",
        )
        choose(page, "atune-brush", "valley")
        frames(page)
        drawing_on = str(canvas_label())
        check(
            "With drawing on" in drawing_on
            and state(page) == before_brush_state
            and formula(page)["value"] == before_brush_formula,
            f"drawing-on description or unchanged state: {drawing_on} {state(page)}",
        )
        choose(page, "atune-brush", "off")
        frames(page)
        drawing_off_again = str(canvas_label())
        check(
            drawing_off_again == drawing_off
            and state(page) == before_brush_state
            and formula(page)["value"] == before_brush_formula,
            f"drawing-off description or unchanged state: {drawing_off_again} {state(page)}",
        )
        # A formula that does not compile leaves the run and the field alone.
        generation = chosen["generation"]
        set_formula(page, "x + * y")
        click(page, "atune-apply")
        refused = formula(page)
        check(
            state(page)["generation"] == generation
            and refused["value"] == "x + * y"
            and refused["invalid"] == "true"
            and str(refused["error"]).startswith("column 5"),
            f"a bad formula: {refused}",
        )

        # Typed keystrokes reach the field even after the canvas had focus,
        # and Ctrl+Enter applies.
        x, y = plot_point(page, 0.5, 0.5)
        mouse(page, "mousePressed", x, y, True)
        mouse(page, "mouseReleased", x, y, False)
        page.evaluate(
            "(() => { const f = document.getElementById('atune-formula'); f.focus(); "
            "f.value = ''; return true; })()"
        )
        # The minimum, 0 at (1.25, -2.5), is a point of the scan's grid.
        typed_formula = "abs(x-1.25)+abs(y+2.5)"
        for char in typed_formula:
            page.call("Input.dispatchKeyEvent", {"type": "char", "text": char})
        typed = formula(page)["value"]
        check(typed == typed_formula, f"typing reached the field as {typed!r}")
        key(page, "Enter", 13, modifiers=2, text="\r")
        applied = formula(page)
        check(
            state(page)["generation"] == generation + 1
            and applied["error"] == ""
            and applied["invalid"] == "false"
            and "is 0 at (1.25, -2.5)" in str(applied["note"]),
            f"Ctrl+Enter: {state(page)} {applied}",
        )
        click(page, "atune-toggle")
        done = run_to_done(page, timeout)
        summary = page.evaluate("document.getElementById('atune-summary').textContent")
        check(
            "lowest point of the 129 × 129 grid is 0 at (1.25, -2.5)" in str(summary),
            f"custom summary: {summary}",
        )
        results["typed"] = {"digest": done["digest"], "link": applied["link"]}

        # A shared link restores the formula and the run.
        link = page.evaluate("document.getElementById('atune-formula-link').href")
        check(
            isinstance(link, str) and "%2B" in link, f"link does not escape '+': {link}"
        )
        relative = link.split("/demo/", 1)[1]
        linked = browser.page(f"{VERSION_PATH}{relative}&pace=fast")
        try:
            ready(linked, timeout)
            check(
                formula(linked)["value"] == typed_formula,
                f"linked formula {formula(linked)}",
            )
            click(linked, "atune-toggle")
            again = run_to_done(linked, timeout)
            check(again["digest"] == done["digest"], "the linked run differs")
        finally:
            linked.disconnect()

        # Drawing: a click digs one valley where it lands, a drag adds several
        # hills, and each restarts the run.
        choose(page, "atune-brush", "valley")
        before = formula(page)["value"]
        generation = state(page)["generation"]
        x, y = plot_point(page, 0.5, 0.5)
        mouse(page, "mouseMoved", x, y, False)
        frames(page)
        mouse(page, "mousePressed", x, y, True)
        frames(page)
        mouse(page, "mouseReleased", x, y, False)
        frames(page)
        clicked = str(formula(page)["value"])
        dug = terms(clicked)
        check(
            clicked.startswith(str(before))
            and len(dug) == 1
            and dug[0][0] == "-"
            and abs(dug[0][1]) <= 0.1
            and abs(dug[0][2]) <= 0.1
            and dug[0][3] == "0.64"
            and state(page)["generation"] == generation + 1
            and state(page)["state"] == "ready",
            f"a click did not dig one valley at the centre: {clicked!r} {state(page)}",
        )
        choose(page, "atune-brush", "hill")
        choose(page, "atune-brush-size", "large")
        x0, y0 = plot_point(page, 0.1, 0.8)
        x1, y1 = plot_point(page, 0.9, 0.8)
        mouse(page, "mouseMoved", x0, y0, False)
        frames(page)
        mouse(page, "mousePressed", x0, y0, True)
        frames(page)
        for step in range(1, 21):
            mouse(page, "mouseMoved", x0 + (x1 - x0) * step / 20, y0, True)
            frames(page, 1)
        mouse(page, "mouseReleased", x1, y1, False)
        frames(page)
        dragged = str(formula(page)["value"])
        hills = terms(dragged)[1:]
        check(
            dragged.startswith(clicked)
            and 4 <= len(hills) <= 6
            and all(sign == "+" and width == "2.56" for sign, _, _, width in hills)
            and all(abs(cy - 3.0) <= 0.15 for _, _, cy, _ in hills)
            and hills[0][1] < -3.5
            and hills[-1][1] > 2.0,
            f"a drag added {hills}: {dragged!r}",
        )
        click(page, "atune-toggle")
        drawn = run_to_done(page, timeout)
        results["drawn"] = {
            "formula": dragged,
            "digest": drawn["digest"],
            "capture": capture(page, out, "desktop-custom-drawn-done", (1280, 800)),
        }
        check(drawn["errors"] == 0, "console errors while drawing")
    finally:
        page.disconnect()

    # A link whose formula does not compile falls back to the default and
    # says why.
    page = browser.page(f"{VERSION_PATH}?function=custom&f=sin(")
    try:
        ready(page, timeout)
        fallback = formula(page)
        check(
            fallback["value"] == DEFAULT_FORMULA
            and "link's formula was not used" in str(fallback["error"]),
            f"a bad link: {fallback}",
        )
        results["bad_link"] = fallback["error"]
    finally:
        page.disconnect()
    return results


def scenario_hidden(browser: Browser, expect: str, timeout: float) -> dict:
    # No `function` key: the default CartPole problem, whose Random run must
    # equal the host's.
    page = browser.page(f"{VERSION_PATH}?sampler=random&pace=slow")
    set_visibility = (
        "(() => {{ Object.defineProperty(document, 'visibilityState', "
        "{{value: '{0}', configurable: true}}); "
        "document.dispatchEvent(new Event('visibilitychange')); return true; }})()"
    )
    try:
        ready(page, timeout)
        click(page, "atune-toggle")
        wait_for(
            page,
            "Number(document.getElementById('atune-showcase').dataset.trials) >= 2",
            timeout,
            "two slow trials",
        )
        page.evaluate(set_visibility.format("hidden"))
        hidden = state(page)
        check(hidden["state"] == "paused", f"hidden page did not pause: {hidden}")
        check(
            "hidden" in str(hidden["status"]),
            f"status does not say hidden: {hidden['status']}",
        )
        time.sleep(1.2)
        page.evaluate(set_visibility.format("visible"))
        time.sleep(0.6)
        visible = state(page)
        check(
            visible["state"] == "paused" and visible["trials"] == hidden["trials"],
            f"run continued without Resume: {visible}",
        )
        slide(page, "fast")
        check(dataset(page)["pace"] == "fast", "the speed slider did not set the pace")
        click(page, "atune-toggle")
        final = run_to_done(page, timeout)
        check(final["digest"] == expect, f"hidden-pause digest {final['digest']}")
        return {"paused_at": hidden["trials"], "digest": final["digest"]}
    finally:
        page.disconnect()


def completed(rows: list[list[str]]) -> int:
    """How many table rows ended complete (no run here resumes a trial)."""

    return sum(1 for row in rows if row[5].endswith("complete"))


def scenario_configured(
    browser: Browser,
    host: tuple[dict[str, str], dict[str, list[list[str]]]],
    out: Path,
    timeout: float,
) -> dict:
    """Runs set entirely from the query: seed, trial count, the fastest
    speed, and each model map and chart, against the host's runs."""

    digests, host_rows = host
    views = (("ei", "gap", "0"), ("sd", "params", "1"))
    results = {}
    for index, run in enumerate(CONFIGURED_RUNS):
        model, chart, contours = views[index % 2]
        query = (
            f"{run_query(run)}&seed={CONFIGURED_SEED}&trials={CONFIGURED_BUDGET}"
            f"&pace=max&map={model}&chart={chart}&contours={contours}"
        )
        page = browser.page(f"{VERSION_PATH}{query}")
        try:
            ready(page, timeout)
            data = dataset(page)
            check(
                data["run"] == run
                and data["seed"] == str(CONFIGURED_SEED)
                and data["budget"] == str(CONFIGURED_BUDGET)
                and data["pace"] == "max"
                and (data["map"], data["chart"], data["contours"])
                == (model, chart, contours),
                f"{run}: query not applied: {data}",
            )
            shown = controls(page)
            check(
                shown["budget"] == str(CONFIGURED_BUDGET)
                and shown["seed"] == str(CONFIGURED_SEED)
                and shown["pace"] == str(PACES.index("max"))
                and shown["pace_label"] == "as fast as possible"
                and (shown["map"], shown["chart"]) == (model, chart)
                and shown["contours"] is (contours == "1")
                and shown["stage"] == model
                and shown["share"] == f"?{query.lstrip('?')}",
                f"{run}: controls {shown}",
            )
            click(page, "atune-toggle")
            final = run_to_done(page, timeout)
            rows = table(page)
            expected = host_rows[run]
            mismatch = next(
                (
                    (index, ours, theirs)
                    for index, (ours, theirs) in enumerate(zip(rows, expected))
                    if ours != theirs
                ),
                None,
            )
            check(
                len(rows) == len(expected) and mismatch is None,
                f"{run}: {len(rows)} rows against the host's {len(expected)}, "
                f"first difference {mismatch}",
            )
            points = wait_for(
                page,
                f"Number(document.getElementById('atune-showcase').dataset.modelPoints) "
                f"=== {completed(rows)}",
                timeout,
                f"{run}: the model map of all {completed(rows)} completed trials",
            )
            check(final["errors"] == 0, f"{run}: console errors")
            results[run] = {
                "digest": final["digest"],
                "host_digest": digests[run],
                "trials": final["trials"],
                "model_points": completed(rows) if points else None,
                "capture": capture(
                    page,
                    out,
                    f"configured-{run.replace('/', '-')}-{model}-{chart}",
                    (1280, 800),
                ),
            }
        finally:
            page.disconnect()
    return results


def scenario_settings(browser: Browser, expect: str, timeout: float) -> dict:
    """The run and view controls: each run setting restarts the run, an
    unusable value is put back with a reason, the view settings leave the run
    alone, and the share link (also written to the address bar) reopens the
    same page."""

    results: dict[str, object] = {}
    page = browser.page(f"{VERSION_PATH}?sampler=tpe&pace=fast")
    try:
        ready(page, timeout)
        start = state(page)
        check(
            dataset(page)["budget"] == "100" and dataset(page)["seed"] == "42",
            f"defaults: {dataset(page)}",
        )
        type_into(page, "atune-budget", "12")
        data = dataset(page)
        check(
            data["budget"] == "12"
            and int(data["generation"]) == start["generation"] + 1
            and data["state"] == "ready"
            and controls(page)["run_error"] == "",
            f"trials 12: {data}",
        )
        type_into(page, "atune-budget", "100000")
        shown = controls(page)
        check(
            dataset(page)["budget"] == "100000"
            and shown["budget"] == "100000"
            and shown["run_error"] == "",
            f"trials 100000 (no upper limit): {shown}",
        )
        type_into(page, "atune-budget", "3")
        shown = controls(page)
        check(
            dataset(page)["budget"] == "4"
            and shown["budget"] == "4"
            and "3 became 4" in str(shown["run_error"]),
            f"trials 3: {shown}",
        )
        type_into(page, "atune-budget", "")
        shown = controls(page)
        check(
            dataset(page)["budget"] == "4"
            and shown["budget"] == "4"
            and "was not used" in str(shown["run_error"]),
            f"an empty trial count: {shown}",
        )
        type_into(page, "atune-budget", "24")
        generation = int(dataset(page)["generation"])
        type_into(page, "atune-seed", "-3")
        shown = controls(page)
        check(
            int(dataset(page)["generation"]) == generation
            and shown["seed"] == "42"
            and "was not used" in str(shown["run_error"]),
            f"seed -3: {shown}",
        )
        type_into(page, "atune-seed", "18446744073709551615")
        check(
            dataset(page)["seed"] == "18446744073709551615"
            and controls(page)["run_error"] == "",
            f"the largest seed: {dataset(page)}",
        )
        click(page, "atune-random-seed")
        drawn = dataset(page)["seed"]
        check(
            drawn.isdigit()
            and int(drawn) < 1_000_000
            and controls(page)["seed"] == drawn,
            f"random seed {drawn}",
        )
        type_into(page, "atune-seed", "42")
        click(page, "atune-toggle")
        run = run_to_done(page, timeout)
        check(run["trials"] == 24, f"a 24-trial run made {run['trials']} rows")

        # The view settings repaint without touching the run.
        before = dataset(page)
        choose(page, "atune-map", "off")
        frames(page)
        check(
            plot(page, "modelPlot") is None and controls(page)["stage"] == "off",
            "the model map stayed on",
        )
        choose(page, "atune-map", "sd")
        choose(page, "atune-chart", "params")
        page.evaluate(
            "(() => { const c = document.getElementById('atune-contours'); c.checked = false; "
            "c.dispatchEvent(new Event('change')); return true; })()"
        )
        slide(page, "quick")
        frames(page)
        after = dataset(page)
        check(
            (after["generation"], after["digest"], after["state"])
            == (before["generation"], before["digest"], before["state"])
            and (after["map"], after["chart"], after["contours"], after["pace"])
            == ("sd", "params", "0", "quick")
            and plot(page, "modelPlot") is not None,
            f"view changes: {after}",
        )
        share = str(controls(page)["share"])
        search = page.evaluate("location.search")
        check(
            search == share
            and all(
                part in share
                for part in (
                    "function=cartpole",
                    "sampler=tpe",
                    "scheduler=none",
                    "seed=42",
                    "trials=24",
                    "pace=quick",
                    "map=sd",
                    "chart=params",
                    "contours=0",
                )
            ),
            f"share link {share} (address bar {search})",
        )
        click(page, "atune-copy")
        copied = wait_for(
            page,
            "document.getElementById('atune-copy-status').textContent || null",
            timeout,
            "the copy button to answer",
        )
        # The served page is a secure context (127.0.0.1), so the page reaches
        # `navigator.clipboard` and reports how the write settled; headless
        # Chrome may refuse the write without a user grant.
        check(
            copied
            in (
                "Link copied.",
                "The browser refused the clipboard; copy the link instead.",
            ),
            f"the copy button did not use the clipboard: {copied!r}",
        )
        results["copy"] = copied
        results["share"] = share
        digest = run["digest"]
    finally:
        page.disconnect()

    linked = browser.page(f"{VERSION_PATH}{share}")
    try:
        ready(linked, timeout)
        data = dataset(linked)
        check(
            (data["seed"], data["budget"], data["map"], data["chart"], data["contours"])
            == ("42", "24", "sd", "params", "0")
            and data["pace"] == "quick",
            f"the shared link opened {data}",
        )
        slide(linked, "max")
        click(linked, "atune-toggle")
        again = run_to_done(linked, timeout)
        check(again["digest"] == digest, "the shared run differs")
    finally:
        linked.disconnect()

    # A link's unusable values fall back and say so.
    page = browser.page(f"{VERSION_PATH}?trials=2&seed=x&map=nope&sampler=typo")
    try:
        ready(page, timeout)
        data = dataset(page)
        error = str(controls(page)["run_error"])
        check(
            data["budget"] == "4"
            and data["seed"] == "42"
            and data["map"] == "mean"
            and data["pace"] == "max"
            and state(page)["run"] == "cartpole/tpe/none"
            and "asked for 2 trials" in error
            and "seed" in error
            and 'model map "nope" was not used' in error
            and 'sampler "typo" was not used' in error,
            f"a link with unusable values: {data} {error!r}",
        )
        results["bad_link"] = error
        click(page, "atune-toggle")
        done = run_to_done(page, timeout)
        check(done["trials"] == 4, f"the default pace ran {done['trials']} of 4")
    finally:
        page.disconnect()
    results["default_digest"] = expect
    return results


def scenario_models(browser: Browser, out: Path, timeout: float) -> dict:
    """Every model map and chart over one finished GP-EI run, captured."""

    results = {}
    page = browser.page(f"{VERSION_PATH}?function=himmelblau&sampler=gp&pace=max")
    try:
        ready(page, timeout)
        click(page, "atune-toggle")
        run_to_done(page, timeout)
        for model, chart in (("mean", "values"), ("sd", "gap"), ("ei", "params")):
            choose(page, "atune-map", model)
            choose(page, "atune-chart", chart)
            wait_for(
                page,
                "Number(document.getElementById('atune-showcase').dataset.modelPoints) === 100",
                timeout,
                f"the {model} map",
            )
            check(
                page.evaluate(
                    "document.getElementById('atune-showcase').dataset.modelSource === 'worker'"
                ),
                f"the {model} map did not use the model worker",
            )
            results[model] = capture(
                page, out, f"models-himmelblau-gp-{model}-{chart}", (1280, 800)
            )
        check(state(page)["errors"] == 0, "console errors while switching views")
    finally:
        page.disconnect()
    return results


def model_run(
    browser: Browser, path: str, source: str, out: Path, name: str, timeout: float
) -> dict[str, object]:
    """One finished GP-EI run's model map and an exact hover reading.

    `source` is where the page must compute the model (`worker` or `inline`);
    the reading is `data-model-hover`, the mean and standard deviation the
    tooltip drew, in Rust's round-trip `{:?}` form.
    """

    page = browser.page(f"{path}?function=himmelblau&sampler=gp&pace=max")
    try:
        ready(page, timeout)
        loader = page.evaluate(
            f"fetch({json.dumps(WORKER_LOADER)}, {{cache: 'no-store'}}).then(r => r.status)"
        )
        click(page, "atune-toggle")
        run_to_done(page, timeout)
        wait_for(
            page,
            "Number(document.getElementById('atune-showcase').dataset.modelPoints) === 100",
            timeout,
            f"the {source} model map",
        )
        check(
            dataset(page)["modelSource"] == source,
            f"{name}: the model came from {dataset(page)['modelSource']!r}, not {source!r}",
        )
        x, y = plot_point(page, 0.3, 0.6, "modelPlot")
        mouse(page, "mouseMoved", x, y, False)
        reading = wait_for(
            page,
            "document.getElementById('atune-showcase').dataset.modelHover",
            timeout,
            f"the {source} hover reading",
        )
        result = capture(page, out, name, (1280, 800))
        errors = state(page)["errors"]
        check(errors == 0, f"{name}: {errors} console errors")
    finally:
        page.disconnect()
    return {"loader": loader, "reading": reading, **result}


def scenario_model_fallback(browser: Browser, out: Path, timeout: float) -> dict:
    """Without its worker the page computes the model inline,
    finishes the map and answers hovers with the worker's exact readings."""

    worker = model_run(
        browser, VERSION_PATH, "worker", out, "model-worker-hover", timeout
    )
    inline = model_run(
        browser, NO_WORKER_PATH, "inline", out, "model-inline-hover", timeout
    )
    check(worker["loader"] == 200, f"the worker loader answered {worker['loader']}")
    check(
        inline["loader"] == 404,
        f"the withheld worker loader answered {inline['loader']}",
    )
    check(
        inline["reading"] == worker["reading"],
        f"inline reading {inline['reading']!r} differs from the worker's "
        f"{worker['reading']!r}",
    )
    return {"worker": worker, "inline": inline}


def startup_state(page: DevTools) -> dict[str, object]:
    """The page's startup outcome: its status, run, readiness and controls."""

    value = page.evaluate(
        "(() => { const root = document.getElementById('atune-showcase'); "
        "const by = id => document.getElementById(id); return {"
        "status: by('atune-status').textContent, state: root.dataset.state ?? null, "
        "trials: root.dataset.trials ?? null, run: root.dataset.run ?? null, "
        "generation: root.dataset.generation ?? null, digest: root.dataset.digest ?? null, "
        "failed: root.dataset.atuneStartupFailed ?? null, "
        "ready: by('atune_canvas').dataset.atuneReady ?? null, "
        "disabled: "
        + json.dumps(list(APP_CONTROLS))
        + ".map(id => [id, by(id)?.disabled ?? null]), "
        "themeDisabled: document.querySelector('[data-demo-theme-toggle]')?.disabled ?? null, "
        "console: by('atune-console-errors').textContent}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected startup state {value!r}")
    return value


def scenario_renderer_startup_failure(
    browser: Browser, timeout: float, out: Path | None = None
) -> dict:
    """A failed WebGL startup disables app actions and keeps its error terminal."""

    block_webgl = """
      (() => {
        const original = HTMLCanvasElement.prototype.getContext;
        window.__atune_blocked_webgl = [];
        HTMLCanvasElement.prototype.getContext = function (type, ...args) {
          if (typeof type === "string" && ["webgl2", "webgl"].includes(type.toLowerCase())) {
            window.__atune_blocked_webgl.push(type.toLowerCase());
            return null;
          }
          return original.call(this, type, ...args);
        };
      })();
    """
    page = browser.page(
        VERSION_PATH,
        before_navigation_script=block_webgl,
    )
    controls = list(APP_CONTROLS)
    try:
        wait_for(
            page,
            "document.getElementById('atune-status')?.textContent.includes('unavailable right now')",
            timeout,
            "renderer startup failure status",
        )
        before = {
            **startup_state(page),
            "blocked": page.evaluate("window.__atune_blocked_webgl"),
        }
        check(
            isinstance(before, dict)
            and "unavailable right now" in str(before.get("status")),
            f"blocked WebGL startup did not report unavailable: {before!r}",
        )
        check(
            set(before["blocked"]) == {"webgl2", "webgl"},
            f"did not block both WebGL contexts: {before!r}",
        )
        check(
            before["failed"] == "true"
            and before["ready"] is None
            and before["state"] == "ready"
            and before["trials"] == "0",
            f"startup failure did not remain terminal before input: {before!r}",
        )
        check(
            all(disabled is True for _id, disabled in before["disabled"]),
            f"app controls remained enabled after startup failure: {before['disabled']!r}",
        )
        check(
            before["themeDisabled"] is False,
            "startup failure disabled the demo-kit theme toggle",
        )
        page.evaluate(
            "(() => { const by = id => document.getElementById(id); "
            + "const original = Object.fromEntries("
            + json.dumps(controls)
            + ".map(id => [id, by(id)?.value])); "
            + "for (const id of ['atune-function','atune-sampler','atune-scheduler','atune-map','atune-chart','atune-brush','atune-brush-size']) { "
            + "const el=by(id); if (el?.options?.length > 1) el.value=el.options[1].value; "
            + "el?.dispatchEvent(new Event('change',{bubbles:true})); } "
            + "for (const id of ['atune-budget','atune-seed']) { const el=by(id); if(el) el.value='123'; el?.dispatchEvent(new Event('change',{bubbles:true})); } "
            + "const pace=by('atune-pace'); if(pace) pace.value='1'; pace?.dispatchEvent(new Event('input',{bubbles:true})); "
            + "const contours=by('atune-contours'); if(contours) contours.checked=!contours.checked; contours?.dispatchEvent(new Event('change',{bubbles:true})); "
            + "const formula=by('atune-formula'); if(formula) formula.value='x*x'; formula?.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',ctrlKey:true,bubbles:true})); "
            + "for (const id of ['atune-toggle','atune-step','atune-reset','atune-random-seed','atune-apply','atune-copy']) by(id)?.dispatchEvent(new MouseEvent('click',{bubbles:true})); "
            + "for (const [id,value] of Object.entries(original)) if(by(id) && value !== undefined) by(id).value=value; "
            + "return true; })()"
        )
        after = startup_state(page)
        check(
            all(
                before.get(key) == after.get(key)
                for key in (
                    "status",
                    "state",
                    "trials",
                    "run",
                    "generation",
                    "digest",
                    "failed",
                    "ready",
                )
            ),
            f"startup state or error changed after synthetic app actions: before={before!r} after={after!r}",
        )
        check(
            all(disabled is True for _id, disabled in after["disabled"]),
            f"app controls became enabled after synthetic actions: {after['disabled']!r}",
        )
        check(
            after["themeDisabled"] is False,
            "startup failure disabled the demo-kit theme toggle",
        )
        check(
            "WebGL isn't supported" in str(after["console"]),
            f"renderer error was not recorded in console UI: {after['console']!r}",
        )
        results = {"before": before, "after": after}
        if out is not None:
            results["capture"] = capture(
                page, out, "renderer-startup-failure", (1280, 800)
            )
        return results
    finally:
        page.disconnect()


def scenario_wasm_load_failure(
    browser: Browser, timeout: float, out: Path | None = None
) -> dict:
    """A page binary that never loads ends startup as a failed renderer does.

    Trunk's loader awaits `init` in a module script with no catch, so Rust's
    `report_startup_error` never runs when the glue or the module fails. A
    failed import reports at the loader's script element; the rejected
    top-level `await` of a failed module fetch reports at the window, which
    the console line `[window.error]` records.
    """

    results: dict[str, object] = {}
    status = "document.getElementById('atune-status')?.textContent"
    for name, pattern in BLOCKED_STARTUP.items():
        page = browser.page(VERSION_PATH, blocked_urls=[pattern])
        try:
            try:
                wait_for(
                    page,
                    f"{status} === {json.dumps(STARTUP_FAILURE_STATUS)}",
                    timeout,
                    f"the startup failure status with the {name} blocked",
                )
            except Failure as error:
                raise Failure(
                    f"{error}; the status still reads {page.evaluate(status)!r}"
                ) from None
            frames(page)
            outcome = startup_state(page)
            check(
                outcome["status"] == STARTUP_FAILURE_STATUS
                and outcome["failed"] == "true"
                and outcome["ready"] is None
                and outcome["trials"] is None,
                f"{name} blocked: startup did not end in its terminal failure: {outcome!r}",
            )
            check(
                all(disabled is True for _id, disabled in outcome["disabled"]),
                f"{name} blocked: app controls remained enabled: {outcome['disabled']!r}",
            )
            check(
                outcome["themeDisabled"] is False,
                f"{name} blocked: the startup failure disabled the demo-kit theme toggle",
            )
            console = str(outcome["console"])
            check(
                "atune showcase failed to start: " in console
                and (name != "wasm" or "[window.error]" in console),
                f"{name} blocked: the console lines do not record the failure: {console!r}",
            )
            results[name] = outcome
            if out is not None:
                results[f"{name}_capture"] = capture(
                    page, out, f"wasm-load-failure-{name}", (1280, 800)
                )
        finally:
            page.disconnect()
    # An embedding page learns of the failure through the startup protocol.
    page = browser.page(
        "/embed.html", 1280, 900, blocked_urls=[BLOCKED_STARTUP["wasm"]]
    )
    try:
        message = wait_for(
            page,
            "window.__messages.find(m => m.data && m.data.type === 'wasm-demo-error') ?? null",
            timeout,
            "the embedded startup error message",
        )
        check(isinstance(message, dict), f"message {message!r}")
        data = message["data"]
        check(
            data.get("protocol") == 1
            and data.get("id") == "atune"
            and data.get("phase") == "startup"
            and isinstance(data.get("message"), str)
            and data["message"].strip()
            and message["origin"] == browser.origin,
            f"embedded startup error message {message}",
        )
        readies = page.evaluate(
            "window.__messages.filter(m => m.data && m.data.type === 'wasm-demo-ready').length"
        )
        check(readies == 0, "the embedded demo posted ready without its module")
        results["embed"] = message
    finally:
        page.disconnect()
    return results


def renderer(page: DevTools) -> dict[str, object]:
    """The renderer identity of the demo canvas's own WebGL2 context."""

    identity = page.evaluate(
        "(() => { const gl = document.getElementById('atune_canvas').getContext('webgl2'); "
        "if (!gl) return null; const debug = gl.getExtension('WEBGL_debug_renderer_info'); "
        "return {renderer: gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER), "
        "vendor: gl.getParameter(debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR), "
        "version: gl.getParameter(gl.VERSION), "
        "source: debug ? 'WEBGL_debug_renderer_info' : 'WebGL2RenderingContext.RENDERER'}; })()"
    )
    check(
        isinstance(identity, dict) and all(identity.values()),
        f"no WebGL2 renderer identity: {identity!r}",
    )
    return identity


def scenario_routes(browser: Browser, timeout: float) -> dict:
    results = {}
    # `index.html` exercises the page's path normalization; the bare directory
    # form is the common link.
    for name, path in (
        ("legacy_link", f"{VERSION_PATH}?view=history&study=0#keep"),
        ("legacy_link_index", f"{VERSION_PATH}index.html?view=history&study=0#keep"),
    ):
        results[name] = forwarded_to_gallery(browser, path, timeout)
    results.update(gallery_and_embed(browser, timeout))
    return results


def forwarded_to_gallery(browser: Browser, path: str, timeout: float) -> dict:
    page = browser.page(path)
    try:
        forwarded = wait_for(
            page,
            "(() => { const c = document.querySelector('canvas[data-atune-ready=\"true\"]'); "
            "return c && location.pathname.endsWith('/demo/gallery/') "
            "? {path: location.pathname, search: location.search, hash: location.hash, "
            "view: c.dataset.atuneView} : null; })()",
            timeout,
            "the legacy gallery link to forward",
        )
        check(
            isinstance(forwarded, dict)
            and forwarded["search"] == "?view=history&study=0"
            and forwarded["hash"] == "#keep"
            and forwarded["view"] == "history",
            f"forwarded to {forwarded}",
        )
        return forwarded
    finally:
        page.disconnect()


def gallery_and_embed(browser: Browser, timeout: float) -> dict:
    results = {}
    page = browser.page(f"{VERSION_PATH}gallery/")
    try:
        results["gallery"] = wait_for(
            page,
            "document.querySelector('canvas[data-atune-ready=\"true\"]')?.dataset.atuneView ?? null",
            timeout,
            "the gallery",
        )
        wasm = page.evaluate(
            "performance.getEntriesByType('resource').filter(e => e.name.endsWith('.wasm')).length"
        )
        check(wasm == 1, f"gallery: {wasm} wasm modules loaded")
    finally:
        page.disconnect()
    page = browser.page("/embed.html", 1280, 900)
    try:
        message = embedded_messages(page, browser, timeout)
        time.sleep(0.5)
        scrolled = page.evaluate("window.scrollY")
        check(
            scrolled == 0,
            f"loading the embedded demo scrolled the parent to {scrolled}",
        )
        results["embed"] = message
        # Demo kit: the frame follows the embedding page's scheme, live, over
        # its saved choice and fragment, and hides its links back to the
        # portfolio and its scheme toggle.
        frame = "document.getElementById('demo').contentWindow"
        embedded = page.evaluate(
            f"(() => {{ const w = {frame}; const root = w.document.documentElement; return {{"
            "theme: root.dataset.theme ?? null, embedded: root.hasAttribute('data-embedded'),"
            "scheme: w.demoTheme(), background: w.getComputedStyle(root).backgroundColor,"
            "saved: w.localStorage.getItem('theme'), hash: w.location.hash,"
            "homes: [...w.document.querySelectorAll('.demo-home')].map(a => a.offsetParent === null),"
            "toggles: [...w.document.querySelectorAll('[data-demo-theme-toggle]')].map(b => b.offsetParent === null)}; })()"
        )
        check(
            embedded["theme"] == "dark"
            and embedded["embedded"]
            and embedded["scheme"] == "dark"
            and embedded["background"] == KIT_DARK_BACKGROUND
            and embedded["saved"] == "light"
            and embedded["hash"] == "#light"
            and embedded["homes"] == [True, True]
            and embedded["toggles"] == [True],
            f"embedded demo kit state {embedded}",
        )
        page.evaluate("document.documentElement.dataset.theme = 'light'")
        followed = wait_for(
            page,
            f"{frame}.demoTheme() === 'light' ? {frame}.getComputedStyle("
            f"{frame}.document.documentElement).backgroundColor : null",
            timeout,
            "the frame following the parent's light scheme",
        )
        check(followed == KIT_LIGHT_BACKGROUND, f"light frame background {followed}")
        results["embed_kit"] = {"dark": embedded, "light_background": followed}
    finally:
        page.disconnect()
    return results


def embedded_messages(page: DevTools, browser: Browser, timeout: float) -> dict:
    """The embedded frame's protocol-1 ready message, from the site's origin; no error."""
    message = wait_for(
        page,
        "window.__messages.find(m => m.data && m.data.type === 'wasm-demo-ready') ?? null",
        timeout,
        "the embedded ready message",
    )
    check(isinstance(message, dict), f"message {message!r}")
    data = message["data"]
    check(
        data.get("protocol") == 1
        and data.get("id") == "atune"
        and isinstance(data.get("build"), str)
        and bool(data["build"].strip())
        and message["origin"] == browser.origin,
        f"ready message {message}",
    )
    errors = page.evaluate(
        "window.__messages.filter(m => m.data && m.data.type === 'wasm-demo-error').length"
    )
    check(errors == 0, "embedded demo posted an error")
    return message


FRAME = "document.getElementById('demo').contentWindow.document"


def frame_state(page: DevTools) -> dict[str, object]:
    value = page.evaluate(
        f"(() => {{ const d = {FRAME}; const r = d.getElementById('atune-showcase').dataset; "
        "const f = d.getElementById('atune-formula'); return {state: r.state, run: r.run, "
        "trials: Number(r.trials), digest: r.digest, best: r.best, formula: f.value, "
        "error: d.getElementById('atune-formula-error').textContent, "
        "note: d.getElementById('atune-function-note').textContent, "
        "summary: d.getElementById('atune-summary').textContent, "
        "rows: d.querySelectorAll('#atune-trials tr').length, "
        "errors: Number(d.getElementById('atune-console-errors').dataset.count)}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected frame state {value!r}")
    return value


def scenario_host_objective(browser: Browser, out: Path, timeout: float) -> dict:
    """An embedding page's own objective runs in the unmodified build.

    The host defines the objective through the problem seam (`function=custom`
    and `f`), receives the protocol-1 ready message and no error, and the run
    it starts in the frame finishes on the host's function with the same
    digest as the same link opened directly. A host formula that does not
    compile still posts ready, falls back and says why.
    """
    results: dict[str, object] = {}
    direct = browser.page(f"{VERSION_PATH}{HOST_QUERY}")
    try:
        ready(direct, timeout)
        click(direct, "atune-toggle")
        results["direct"] = run_to_done(direct, timeout)
    finally:
        direct.disconnect()

    page = browser.page("/embed-host.html", 1280, 900)
    try:
        results["ready"] = embedded_messages(page, browser, timeout)
        wait_for(
            page,
            f"{FRAME}.getElementById('atune-showcase')?.dataset.state === 'ready'",
            timeout,
            "the embedded showcase readiness",
        )
        before = frame_state(page)
        check(
            before["run"] == "custom/random/none"
            and before["formula"] == HOST_FORMULA
            and before["error"] == ""
            and "is 0 at (2.5, -1.25)" in str(before["note"]),
            f"the host objective did not reach the frame: {before}",
        )
        page.evaluate(f"({FRAME}.getElementById('atune-toggle').click(), true)")
        wait_for(
            page,
            f"{FRAME}.getElementById('atune-showcase').dataset.state === 'done'",
            timeout,
            "the embedded run to finish",
        )
        done = frame_state(page)
        check(
            done["trials"] == 40
            and done["rows"] == 40
            and done["errors"] == 0
            and "lowest point of the 129 × 129 grid is 0 at (2.5, -1.25)"
            in str(done["summary"])
            and done["digest"] == results["direct"]["digest"]
            and done["best"] == results["direct"]["best"],
            f"embedded host-objective run {done} vs direct {results['direct']}",
        )
        late_errors = page.evaluate(
            "window.__messages.filter(m => m.data && m.data.type === 'wasm-demo-error').length"
        )
        check(late_errors == 0, "embedded demo posted an error during the run")
        results["embedded"] = done
        # The host page keeps the frame below its fold; bring it into view so
        # the capture shows the host's run, not the parent's text.
        page.evaluate("(document.getElementById('demo').scrollIntoView(), true)")
        results["capture"] = capture(
            page, out, "embed-host-objective-done", (1280, 900)
        )
    finally:
        page.disconnect()

    page = browser.page("/embed-host-bad.html", 1280, 900)
    try:
        results["bad_ready"] = embedded_messages(page, browser, timeout)
        wait_for(
            page,
            f"{FRAME}.getElementById('atune-showcase')?.dataset.state === 'ready'",
            timeout,
            "the embedded showcase readiness after a bad host formula",
        )
        fallback = frame_state(page)
        check(
            fallback["formula"] == DEFAULT_FORMULA
            and "link's formula was not used" in str(fallback["error"]),
            f"a bad host formula: {fallback}",
        )
        results["bad_formula"] = fallback["error"]
    finally:
        page.disconnect()
    return results


def scenario_keyboard(browser: Browser, timeout: float) -> dict:
    page = browser.page(VERSION_PATH)
    try:
        ready(page, timeout)
        page.evaluate("(document.getElementById('atune-sampler').focus(), true)")
        order = []
        for _ in range(16):
            for kind in ("rawKeyDown", "keyUp"):
                page.call(
                    "Input.dispatchKeyEvent",
                    {
                        "type": kind,
                        "key": "Tab",
                        "code": "Tab",
                        "windowsVirtualKeyCode": 9,
                    },
                )
            order.append(
                page.evaluate(
                    "document.activeElement ? (document.activeElement.id "
                    "|| document.activeElement.tagName.toLowerCase()) : 'none'"
                )
            )
        check("atune_canvas" not in order, f"canvas took keyboard focus: {order}")
        check("input" not in order, f"eframe's text agent is in the tab order: {order}")
        check(
            all(
                element in order
                for element in (
                    "atune-budget",
                    "atune-seed",
                    "atune-random-seed",
                    "atune-map",
                    "atune-chart",
                    "atune-contours",
                    "atune-pace",
                    "atune-share",
                    "atune-copy",
                )
            ),
            f"tab order did not reach the controls: {order}",
        )
        # eframe swallows Tab while its canvas has focus; the page's capturing
        # listener must let Tab move focus off a focused canvas.
        page.evaluate("(document.getElementById('atune_canvas').focus(), true)")
        check(
            page.evaluate("document.activeElement?.id") == "atune_canvas",
            "the canvas could not take focus for the Tab check",
        )
        for kind in ("rawKeyDown", "keyUp"):
            page.call(
                "Input.dispatchKeyEvent",
                {
                    "type": kind,
                    "key": "Tab",
                    "code": "Tab",
                    "windowsVirtualKeyCode": 9,
                },
            )
        left = page.evaluate(
            "document.activeElement?.id || document.activeElement?.tagName"
        )
        check(left != "atune_canvas", "Tab did not move focus off the focused canvas")
        click(page, "atune-step")
        page.evaluate("(document.getElementById('atune-toggle').focus(), true)")
        for kind in ("keyDown", "keyUp"):
            page.call(
                "Input.dispatchKeyEvent",
                {
                    "type": kind,
                    "key": "Enter",
                    "code": "Enter",
                    "windowsVirtualKeyCode": 13,
                    "text": "\r" if kind == "keyDown" else "",
                },
            )
        started = state(page)
        check(
            started["state"] in ("running", "done"),
            f"Enter on the toggle did not start: {started}",
        )
        return {"tab_order": order, "tab_from_canvas": left}
    finally:
        page.disconnect()


# Records the function select's `disabled` state when the probe attaches
# (module scripts may already have run), before each change after it and
# after each batch of changes, and gives
# the canvas focus as soon as it is focusable before readiness, as eframe does
# when its app holds focus during startup.
STARTUP_PROBE = """
(() => {
  window.__atuneStartup = { disabled: [] };
  const watch = () => {
    const select = document.getElementById("atune-function");
    const canvas = document.getElementById("atune_canvas");
    if (!select || !canvas) return false;
    window.__atuneStartup.disabled.push(select.disabled);
    const focusCanvas = () => {
      if (canvas.hasAttribute("data-atune-ready")) return;
      canvas.focus();
      window.__atuneStartup.focused = document.activeElement === canvas;
    };
    if (canvas.hasAttribute("tabindex")) focusCanvas();
    // Records batch, so keep each change's previous state, then the current one.
    new MutationObserver((records) => {
      for (const record of records) window.__atuneStartup.disabled.push(record.oldValue !== null);
      window.__atuneStartup.disabled.push(select.disabled);
    }).observe(select, { attributes: true, attributeFilter: ["disabled"], attributeOldValue: true });
    new MutationObserver((records, observer) => {
      if (canvas.hasAttribute("tabindex")) {
        focusCanvas();
        observer.disconnect();
      }
    }).observe(canvas, { attributes: true, attributeFilter: ["tabindex"] });
    return true;
  };
  if (!watch()) document.addEventListener("DOMContentLoaded", watch);
})();
"""


def scenario_startup(browser: Browser, timeout: float) -> dict:
    page = browser.page(VERSION_PATH, before_navigation_script=STARTUP_PROBE)
    try:
        ready(page, timeout)
        probe = page.evaluate(
            "({...window.__atuneStartup, active: document.activeElement?.id "
            "|| document.activeElement?.tagName})"
        )
        check(isinstance(probe, dict), f"startup probe did not run: {probe!r}")
        check(
            True in probe["disabled"] and probe["disabled"][-1:] == [False],
            f"controls were not inert until the page was ready: {probe['disabled']}",
        )
        check(
            probe.get("focused") is True,
            f"the probe could not focus the canvas: {probe}",
        )
        check(probe["active"] == "BODY", f"readiness left focus on {probe['active']}")
        return probe
    finally:
        page.disconnect()


def scenario_narrow(browser: Browser, expect: str, out: Path, timeout: float) -> dict:
    results = {}
    for width, height in ((320, 640), (390, 844)):
        page = browser.page(f"{VERSION_PATH}?sampler=tpe&pace=fast", width, height)
        try:
            ready(page, timeout)
            time.sleep(0.3)
            settled = page.evaluate(
                "({scroll: window.scrollY, active: document.activeElement?.id "
                "|| document.activeElement?.tagName})"
            )
            check(
                isinstance(settled, dict)
                and settled["scroll"] == 0
                and settled["active"] in ("BODY", None),
                f"{width}px: startup moved scroll or focus: {settled}",
            )
            click(page, "atune-toggle")
            final = run_to_done(page, timeout)
            check(
                final["digest"] == expect,
                f"{width}px: CartPole TPE digest {final['digest']} did not repeat",
            )
            overflow = page.evaluate(
                "document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            check(
                overflow == 0, f"{width}px: page overflows horizontally by {overflow}px"
            )
            cut = page.evaluate(
                "[...document.querySelectorAll('main select, main button, main input, main a')]"
                ".filter(e => e.offsetParent !== null).filter(e => { "
                "const r = e.getBoundingClientRect(); "
                "return r.left < 0 || r.right > document.documentElement.clientWidth; })"
                ".map(e => e.id || e.tagName)"
            )
            check(cut == [], f"{width}px: controls cut off: {cut}")
            title_lines = page.evaluate(
                "(() => { const h1 = document.querySelector('header h1');"
                " const lines = node => { const range = document.createRange();"
                " range.selectNodeContents(node); return new Set([...range.getClientRects()]"
                ".map(r => Math.round(r.top))).size; };"
                " return {name: lines(h1.firstChild), subtitle: lines(h1.querySelector('span'))}; })()"
            )
            check(
                title_lines == {"name": 1, "subtitle": 1},
                f"{width}px: the title wraps: {title_lines}",
            )
            panels = [
                plot(page, name)
                for name in ("plot", "modelPlot", "chartPlot", "policyPlot")
            ]
            check(
                all(panel is not None for panel in panels)
                and all(panel[2] <= width for panel in panels),
                f"{width}px: panels {panels}",
            )
            policy_panel(page, f"{width}px")
            results[width] = capture(page, out, f"narrow-{width}-done", (width, height))
        finally:
            page.disconnect()
    return results


def kit_scheme(page: DevTools) -> dict[str, object]:
    """The page's scheme, saved choice, fragment and header toggle."""

    value = page.evaluate(
        "(() => { const root = document.documentElement;"
        " const toggle = document.querySelector('header [data-demo-theme-toggle]');"
        " const box = toggle ? toggle.getBoundingClientRect() : null; return {"
        "theme: root.dataset.theme ?? null, scheme: window.demoTheme(),"
        "saved: localStorage.getItem('theme'), hash: location.hash, search: location.search,"
        "background: getComputedStyle(root).backgroundColor,"
        "toggle: box && toggle.offsetParent !== null ? {x: box.left + box.width / 2,"
        " y: box.top + box.height / 2, width: box.width, height: box.height,"
        " pressed: toggle.getAttribute('aria-pressed')} : null}; })()"
    )
    if not isinstance(value, dict):
        raise Failure(f"unexpected scheme {value!r}")
    return value


def click_kit_toggle(
    page: DevTools, timeout: float, expected: str
) -> dict[str, object]:
    """Clicks the header's scheme toggle as a pointer does."""

    toggle = kit_scheme(page)["toggle"]
    check(isinstance(toggle, dict), "the header has no visible scheme toggle")
    for kind in ("mousePressed", "mouseReleased"):
        mouse(page, kind, toggle["x"], toggle["y"], kind == "mousePressed")
    wait_for(
        page,
        f"window.demoTheme() === {json.dumps(expected)}",
        timeout,
        f"the toggle to switch to {expected}",
    )
    return kit_scheme(page)


def reload_kit(page: DevTools, timeout: float) -> dict[str, object]:
    page.evaluate("(window.__before_reload = true)")
    page.call("Page.reload")
    wait_for(page, "!window.__before_reload", timeout, "the reloaded page")
    ready(page, timeout)
    return kit_scheme(page)


def scenario_demo_kit(browser: Browser, out: Path, timeout: float) -> dict:
    """The portfolio's demo kit v1: its scripts, font, scheme order, toggle, links and words."""
    results = {}
    # Dark by default: the system preference is not consulted.
    page = browser.page(
        f"{VERSION_PATH}?sampler=gp",
        media=[{"name": "prefers-color-scheme", "value": "light"}],
    )
    try:
        ready(page, timeout)
        kit = page.evaluate(
            "(() => { const root = document.documentElement; return {"
            "theme: root.dataset.theme ?? null, scheme: window.demoTheme(),"
            "embedded: root.hasAttribute('data-embedded'),"
            "background: getComputedStyle(root).backgroundColor,"
            "accent: getComputedStyle(root).getPropertyValue('--demo-accent').trim(),"
            "font: getComputedStyle(root).getPropertyValue('--demo-font').trim(),"
            "canvas_font: document.getElementById('atune_canvas').dataset.canvasFont ?? null,"
            "scripts: [...document.scripts].map(s => s.getAttribute('src')).filter(Boolean),"
            "sheets: [...document.querySelectorAll('link[rel=stylesheet]')].map(l => l.getAttribute('href')),"
            "icon: document.querySelector('link[rel=icon]')?.getAttribute('href') ?? null,"
            "meta: Object.fromEntries([...document.querySelectorAll("
            "'meta[name=description], meta[property^=og], meta[name^=twitter]')]"
            ".map(m => [m.getAttribute('property') ?? m.getAttribute('name'), m.content])),"
            "homes: Object.fromEntries([...document.querySelectorAll('.demo-home')].map(a =>"
            " [a.closest('footer') ? 'footer' : 'header', a.offsetParent !== null ? a.href : null]))}; })()"
        )
        check(
            kit["theme"] == "dark"
            and kit["scheme"] == "dark"
            and not kit["embedded"]
            and kit["background"] == KIT_DARK_BACKGROUND
            and kit["accent"] == "#7c91d9",
            f"a light system scheme without a fragment or saved choice did not open dark: {kit}",
        )
        check(
            "./demo-kit/theme.js" in kit["scripts"]
            and kit["sheets"][:1] == ["./demo-kit/tokens.css"]
            and kit["icon"] == "https://andrejorsula.github.io/img/favicon.svg",
            f"kit assets {kit}",
        )
        check(kit["homes"] == KIT_HOME, f"links back to the portfolio {kit['homes']}")
        check(
            kit["meta"] == PAGE_METADATA,
            f"the page's description and Open Graph tags {kit['meta']}",
        )
        # The canvas draws its text in the kit's Inter, like the page's chrome.
        check(
            kit["font"].startswith("'Inter Demo', Inter,")
            and kit["canvas_font"] == "Inter",
            f"the canvas font {kit['canvas_font']!r} under the kit's {kit['font']!r}",
        )
        scheme = kit_scheme(page)
        toggle = scheme["toggle"]
        check(
            isinstance(toggle, dict)
            and toggle["width"] == toggle["height"] == 28
            and toggle["pressed"] == "true"
            and scheme["saved"] is None,
            f"the header's scheme toggle in the default dark scheme: {scheme}",
        )
        results["dark"] = kit
        results["dark_capture"] = capture(page, out, "desktop-kit-dark-gp", (1280, 800))
        # The toggle switches the page and the canvas live and saves the choice.
        light = click_kit_toggle(page, timeout, "light")
        check(
            light["theme"] == "light"
            and light["saved"] == "light"
            and light["background"] == KIT_LIGHT_BACKGROUND
            and light["toggle"]["pressed"] == "false",
            f"the toggle did not switch to a saved light scheme: {light}",
        )
        results["light"] = light
        results["light_capture"] = capture(
            page, out, "desktop-kit-light-gp", (1280, 800)
        )
        # A fragment outranks the saved choice, live and on load.
        page.evaluate("location.hash = 'dark'")
        background = wait_for(
            page,
            "window.demoTheme() === 'dark' ? getComputedStyle(document.documentElement).backgroundColor : null",
            timeout,
            "the #dark fragment",
        )
        check(background == KIT_DARK_BACKGROUND, f"#dark background {background}")
        fragment = reload_kit(page, timeout)
        check(
            fragment["theme"] == "dark"
            and fragment["hash"] == "#dark"
            and fragment["saved"] == "light",
            f"the #dark fragment did not win over the saved light scheme: {fragment}",
        )
        # The toggle drops the fragment, which would otherwise outrank it.
        toggled = click_kit_toggle(page, timeout, "light")
        check(
            toggled["theme"] == "light"
            and toggled["hash"] == ""
            and toggled["search"] == "?sampler=gp"
            and toggled["saved"] == "light",
            f"the toggle kept the #dark fragment: {toggled}",
        )
        # The saved choice outranks the dark default on the next visit.
        saved = reload_kit(page, timeout)
        check(
            saved["theme"] == "light" and saved["background"] == KIT_LIGHT_BACKGROUND,
            f"the saved light scheme did not survive a reload: {saved}",
        )
        results["fragment"] = fragment
        results["saved"] = saved
    finally:
        page.disconnect()
    # The wasm replaces the status at once, so read the served page's.
    with urllib.request.urlopen(
        f"{browser.origin}{VERSION_PATH}", timeout=timeout
    ) as response:
        served = response.read().decode("utf-8")
    loading = re.search(r'id="atune-status"[^>]*>([^<]*)<', served)
    check(
        loading is not None and loading.group(1) == "Loading the atune demo…",
        f"the served status line reads {loading and loading.group(1)!r}",
    )
    results["loading"] = loading.group(1)
    return results


def scenario_dark_reduced_motion(browser: Browser, out: Path, timeout: float) -> dict:
    page = browser.page(
        f"{VERSION_PATH}?sampler=tpe",
        media=[
            {"name": "prefers-color-scheme", "value": "dark"},
            {"name": "prefers-reduced-motion", "value": "reduce"},
        ],
    )
    try:
        ready(page, timeout)
        # The fastest pace is the default under reduced motion too.
        pace = dataset(page)["pace"]
        check(pace == "max", f"reduced motion did not keep the default pace: {pace}")
        label = controls(page)["pace_label"]
        check(label == "as fast as possible", f"the speed label reads {label!r}")
        background = page.evaluate(
            "getComputedStyle(document.documentElement).backgroundColor"
        )
        check(
            background == KIT_DARK_BACKGROUND,
            f"dark scheme did not apply: {background}",
        )
        for _ in range(12):
            click(page, "atune-step")
        stepped = state(page)
        check(
            stepped["trials"] == 12 and stepped["state"] == "paused",
            f"after 12 steps: {stepped}",
        )
        return {
            "pace": pace,
            "background": background,
            "capture": capture(page, out, "desktop-dark-tpe-12", (1280, 800)),
        }
    finally:
        page.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--host", type=Path, required=True, help="`atune_showcase --trials` output"
    )
    parser.add_argument(
        "--configured",
        type=Path,
        required=True,
        help="`atune_showcase --trials --seed 7 --budget 324 --run ...` output",
    )
    parser.add_argument("--chrome", default="google-chrome")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    host = read_host(args.host)
    if (
        len(host[0]) != 6 * 9 * 9
        or not set(RUNS) <= set(host[0])
        or set(host[1]) != set(host[0])
        or any(len(rows) < 100 for rows in host[1].values())
        or any(len(row) != TABLE_COLUMNS for rows in host[1].values() for row in rows)
    ):
        parser.error(f"{args.host} is not `atune_showcase --trials` output")
    configured = read_host(args.configured)
    summaries = [
        line
        for line in args.configured.read_text().splitlines()
        if line.startswith("run=")
    ]
    if set(configured[0]) != set(CONFIGURED_RUNS) or not all(
        f" seed={CONFIGURED_SEED} budget={CONFIGURED_BUDGET} " in line
        for line in summaries
    ):
        parser.error(
            f"{args.configured} is not the configured runs at seed "
            f"{CONFIGURED_SEED} and {CONFIGURED_BUDGET} trials"
        )
    for required in (args.site / "index.html", args.site / "gallery" / "index.html"):
        if not required.is_file():
            parser.error(f"missing {required}")
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="atune-showcase-check-") as scratch:
        root = Path(scratch) / "root"
        (root / "0.1.0").mkdir(parents=True)
        (root / "0.1.0" / "demo").symlink_to(
            args.site.resolve(), target_is_directory=True
        )
        no_worker = root / NO_WORKER_PATH.strip("/")
        no_worker.mkdir(parents=True)
        for entry in args.site.resolve().iterdir():
            if entry.name != WORKER_LOADER:
                (no_worker / entry.name).symlink_to(
                    entry, target_is_directory=entry.is_dir()
                )
        (root / "embed.html").write_text(EMBED_PAGE)
        (root / "embed-host.html").write_text(EMBED_HOST_PAGE)
        (root / "embed-host-bad.html").write_text(EMBED_HOST_BAD_PAGE)
        server, http_port = serve(root)
        cdp_port = free_port()
        chrome = launch_chrome(args.chrome, cdp_port, Path(scratch) / "profile")
        report: dict[str, object] = {}
        try:
            browser = Browser(cdp_port, f"http://127.0.0.1:{http_port}", args.timeout)
            report["renderer_startup_failure"] = scenario_renderer_startup_failure(
                browser, args.timeout, args.out
            )
            report["wasm_load_failure"] = scenario_wasm_load_failure(
                browser, args.timeout, args.out
            )
            runs = scenario_runs(browser, host, args.out, args.timeout)
            report["runs"] = runs
            report["pause_resume_reset"] = scenario_pause_resume_reset(
                browser, runs, args.timeout
            )
            report["default"] = scenario_default(
                browser, str(runs[DEFAULT_RUN]["digest"]), args.out, args.timeout
            )
            report["hidden"] = scenario_hidden(
                browser, host[0][CARTPOLE_RANDOM_RUN], args.timeout
            )
            report["routes"] = scenario_routes(browser, args.timeout)
            report["keyboard"] = scenario_keyboard(browser, args.timeout)
            report["startup"] = scenario_startup(browser, args.timeout)
            report["narrow"] = scenario_narrow(
                browser,
                str(runs[DEFAULT_RUN]["digest"]),
                args.out,
                args.timeout,
            )
            report["dark_reduced_motion"] = scenario_dark_reduced_motion(
                browser, args.out, args.timeout
            )
            report["demo_kit"] = scenario_demo_kit(browser, args.out, args.timeout)
            report["custom"] = scenario_custom(browser, args.out, args.timeout)
            report["host_objective"] = scenario_host_objective(
                browser, args.out, args.timeout
            )
            report["configured"] = scenario_configured(
                browser, configured, args.out, args.timeout
            )
            report["settings"] = scenario_settings(
                browser, str(runs[DEFAULT_RUN]["digest"]), args.timeout
            )
            report["models"] = scenario_models(browser, args.out, args.timeout)
            report["model_fallback"] = scenario_model_fallback(
                browser, args.out, args.timeout
            )
            remaining_contexts = browser.browser.call("Target.getBrowserContexts")[
                "result"
            ]["browserContextIds"]
            report["remaining_browser_contexts"] = len(remaining_contexts)
            check(
                not remaining_contexts,
                f"browser contexts remain after scenarios: {remaining_contexts}",
            )
            report["result"] = "passed"
        except Failure as error:
            report["result"] = f"failed: {error}"
        finally:
            chrome.terminate()
            try:
                chrome.wait(timeout=10)
            except subprocess.TimeoutExpired:
                chrome.kill()
                chrome.wait()
            server.shutdown()
            shutil.rmtree(Path(scratch) / "profile", ignore_errors=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("result") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
