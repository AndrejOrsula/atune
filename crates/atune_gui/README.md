# `atune_gui`

The study viewer for [`atune`](https://github.com/AndrejOrsula/atune): one
egui/eframe crate with two entry points — a native desktop window and a
WebAssembly build that runs in a browser.

It is **read-only**. Nothing here creates a study, changes one, or drives an
optimisation; it is a rendering layer over the study-reading APIs, so pointing it
at a running study's journal is safe.

This crate is `publish = false` and never goes to crates.io. It is a demo and a
diagnostic tool rather than a library API.

## The views

Nine, each a separate chart (or, for the findings, a report) over the same
study:

| View | What it shows |
|---|---|
| Optimization history | Best-so-far and per-trial values, with running trials marked |
| Per-seed bands | One band per replicate of a multi-seed trial, so seed spread is visible rather than averaged away |
| Parallel coordinates | Every trial as a line across the parameter axes |
| Parameter importance | PED-ANOVA importance, closed-form and deterministic |
| Pareto front | The non-dominated set of a multi-objective study, with the dominated cloud behind it |
| PBT lineage | The fork genealogy of a population-based-training study as a tree |
| Slice plot | One parameter against the objective, holding the rest as they were |
| Bounds over time | The range each trial was actually drawn from — the strip that makes a grown open bound visible |
| Doctor findings | The advisory engine's sampler-independent findings, exactly as `atune doctor` and the report print them |

The per-seed bands, the lineage tree and the bounds strip are the views that
exist because atune's model has something to show that a generic dashboard does
not: replicate fans, trials that fork, and search spaces that grow.

## Run it

Native, from a clone of the repository:

```sh
cargo run -p atune_gui                 # opens the bundled demo study
cargo run -p atune_gui -- study.atj    # a journal file written by any atune study
```

The argument is a storage spec, opened through the facade's
`open_storage_read_only`. The default native build enables its journal, SQLite
and remote observer backends, so `.atj`, `.db`/`.sqlite` and
`atune://host:port` specs are supported. With no argument the viewer opens the
bundled demo. An explicit spec that fails to load is reported and exits; it is
never silently replaced with demo data. The `--no-default-features` browser
build deliberately omits all native storage backends.

The remote `atune://` observer has no authentication or TLS. Use it only on
loopback or a private VPN protected by firewall and cloud/network ACLs. Put an
mTLS-authenticated proxy in front when authentication or TLS is required.

In the browser, with [trunk](https://trunkrs.dev/) installed
(`cargo install --locked trunk` and `rustup target add wasm32-unknown-unknown`):

```sh
cd crates/atune_gui && trunk serve
```

That compiles the crate's `cdylib` for `wasm32-unknown-unknown`, runs
`wasm-bindgen`, and serves `index.html`, whose `#egui_canvas` element the
library's `start` function mounts the app onto. The browser build has no
filesystem, so it renders the embedded demo study only.

## The demo study

The bundled demo is built entirely from constants — no random numbers, no clock,
no I/O — so it is identical on every machine and every run, which is what lets
the tests use it as a fixture. It is three studies: a single-objective
population-based-training run with a fork tree, replicate fans and running
trials, a two-objective study with a clear Pareto front, and an open-range
study whose recorded bounds widen mid-run (grown 10 → 80). It is a fixture
chosen to light up every view, not an approximation of a real result, and the
interface labels it as a demo.

## How it is tested

Every chart's data-to-geometry step is a **pure function** that returns
coordinates in a normalised plot box; the app shell only maps that box onto the
screen. So the charts are unit-tested with no window and no GPU, which is where
the correctness of a viewer actually lives: whether the geometry faithfully
represents the data, not whether it looks right.

`egui` and `eframe` are confined to this crate and never reach `atune_core`. The
browser build depends on the model layer plus two WebAssembly-clean features of
the facade (`importance` and `diagnose`) — no operating-system code, no
linear-algebra backend, no SQLite — and CI compiles it for
`wasm32-unknown-unknown` on every change.

## Deterministic visual evidence

The scoped harness captures all nine views through both the native Glow/OpenGL
path and the browser Glow/WebGL2 path:

```sh
bash crates/atune_gui/scripts/visual_evidence.sh --iteration 1
```

It uses a private Xvfb display, a fixed 1280×800 viewport at 1 pixel per point,
dark visuals, default eframe fonts, disabled animations and dithering, and a
fresh Chrome profile for each route. Evidence, route metadata, console logs,
PNG dimensions, source/diff and complete untracked-tree binding hashes, and a
dirty-tree marker land under `target/visual/<commit>/iteration-N/`. Use
`--iteration 2` or `--iteration 3` only when a visual fix needs another
inspected run. Iterations are integer, one-based attempts; an existing
`iteration-N` directory is refused, and failed attempts remain evidence and
consume that slot. There are at most three attempts per commit; after all three
attempt slots are consumed, a fresh run requires a new committed HEAD. Never
reuse or delete an earlier failed iteration. In particular, a fresh
`--iteration 1` run for a HEAD with all three slots consumed requires that new
committed HEAD. The source hash includes `index.html`, so evidence is bound to
the exact entrypoint tree it served and does not prove a later edit. Attempt
reservation is strictly sequential: a later slot requires a valid terminal
`manifest.json` in every earlier slot. The JSON must parse and carry the exact
HEAD, iteration number, and terminal status (`failed` or `passed`); empty,
partial, or mismatched manifests block later attempts. The slot directory is
claimed with an atomic `mkdir`, and final manifests are written to a
same-directory temporary file, `fsync`ed, atomically replaced, and followed by
a directory `fsync` where supported. An incomplete reservation blocks later
attempts.

The native pass also records four extra `edge_captures`: Slice and Growth over
fixed running-only and policy-only studies. They are selected only by the
harness, while the nine-route browser matrix remains the ordinary embedded demo.

Browser capture requests ANGLE's full SwiftShader driver; an earlier Chrome 150
headless run created WebGL2 but produced only the CSS background with the
fallback-only `swiftshader-webgl` mode. Chromium requires an explicit unsafe
SwiftShader opt-in for that software renderer; the harness therefore loads only
the repository-built page from its literal loopback origin, disables proxying
and background networking, and keeps Chrome's browser, renderer, GPU, and
network sandboxes enabled. Requested flags do not establish the selected driver:
the September 8 capture reported NVIDIA/ANGLE despite these flags, with no
launcher override or diagnostic explaining the selection. Use the measured
application-context identity in each manifest, not an assumed SwiftShader or
hardware backend. This is WASM/WebGL2 runtime evidence, not WebGPU evidence.

Native capture queries the selected Xvfb display and requires its server to be
alive, owned by the harness, and free of startup errors before launching the
viewer. Browser capture accepts readiness only after a `Page.captureScreenshot`
from the compositor contains rendered pixels; the DOM marker and canvas size
alone are insufficient. Each readiness record also echoes the validated trial
and parameter substate. Blank or malformed PNGs fail the attempt and retain
their diagnostics. PNG acceptance uses a strict decoder (chunk CRCs, zlib end
and trailing-data checks, all row filters, and `IEND`) and counts visible RGB
after compositing transparency onto the fixed dark background; transparent
metadata variation cannot satisfy the rendered-content check. The manifest
re-decodes every PNG and reconciles its result with the capture record.

Renderer identity is measured from the application context: native captures
consume the version, renderer, and vendor diagnostics emitted by
`egui_glow::Painter`, while browser captures query the same eframe-owned
WebGL2 canvas with `getParameter` (using `WEBGL_debug_renderer_info` when
available). The manifest records these values per capture and rejects a run
with missing or changing identity; backend labels alone do not satisfy this
check. `glxinfo` or another unrelated display probe is not application
renderer evidence.

The route slugs are `history`, `bands`, `parallel`, `importance`, `pareto`,
`lineage`, `slice`, `growth`, and `findings`. Native capture accepts the
visual-only `ATUNE_GUI_VIEW`, `ATUNE_GUI_STUDY`, `ATUNE_GUI_TRIAL`, and
`ATUNE_GUI_PARAM` variables; browser capture uses matching `view`, `study`,
`trial`, and `param` query keys. Without those selectors, normal startup
defaults remain unchanged.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at
your option.
