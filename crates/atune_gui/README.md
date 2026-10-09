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

That compiles the `atune_gui_gallery` binary for `wasm32-unknown-unknown`,
runs `wasm-bindgen`, and serves `index.html`, whose `#egui_canvas` element the
binary's `main` mounts the app onto. The browser build has no filesystem, so it
renders the embedded demo studies only. The published docs serve it at
`demo/gallery/`; the live optimization demo at `demo/` is
[`atune_showcase`](../atune_showcase/README.md), which reuses this crate's
history chart through `StudyObservation`.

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
screen. The charts are unit-tested without a window or GPU.

## Deterministic visual evidence

The scoped harness captures all nine views through both the native
Glow/OpenGL path and the browser Glow/WebGL2 path:

```sh
bash crates/atune_gui/scripts/visual_evidence.sh --iteration 1
```

It fixes a private Xvfb display, a 1280×800 viewport at 1 pixel per point, dark
visuals, default fonts, disabled animations and dithering, and a fresh,
credential-free Chrome profile per route (`--password-store=basic`, loopback
only, sandboxes on). The native pass adds four `edge_captures` (Slice and
Growth over running-only and policy-only studies). Evidence, logs, and a
`manifest.json` binding the commit, source and untracked-tree hashes, the
producing Python's identity, and each capture's measured renderer land in
`target/visual/<commit>/iteration-N/`.

- **Attempts:** at most three per commit, strictly sequential; an existing or
  failed `iteration-N` is never reused or deleted, and a fourth run needs a new
  committed HEAD.
- **Acceptance:** a PNG counts only if a strict decoder finds rendered pixels
  over the fixed background and it matches its capture record; any missing or
  changing renderer identity fails the attempt.
- **Renderer:** requested SwiftShader flags do not decide the driver (Chrome has
  chosen NVIDIA/ANGLE despite them), so trust the identity in the manifest.
  Browser captures use WASM/WebGL2, not WebGPU.

Route slugs: `history`, `bands`, `parallel`, `importance`, `pareto`, `lineage`,
`slice`, `growth`, `findings`. Native capture reads `ATUNE_GUI_VIEW`,
`ATUNE_GUI_STUDY`, `ATUNE_GUI_TRIAL`, and `ATUNE_GUI_PARAM`; the browser uses
the matching `view`, `study`, `trial`, and `param` query keys.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at
your option.
