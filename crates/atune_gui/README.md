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

Seven, each a separate chart over the same study:

| View | What it shows |
|---|---|
| Optimization history | Best-so-far and per-trial values, with running trials marked |
| Per-seed bands | One band per replicate of a multi-seed trial, so seed spread is visible rather than averaged away |
| Parallel coordinates | Every trial as a line across the parameter axes |
| Parameter importance | PED-ANOVA importance, closed-form and deterministic |
| Pareto front | The non-dominated set of a multi-objective study, with the dominated cloud behind it |
| PBT lineage | The fork genealogy of a population-based-training study as a tree |
| Slice plot | One parameter against the objective, holding the rest as they were |

The per-seed bands and the lineage tree are the two views that exist because
atune's model has something to show that a generic dashboard does not: replicate
fans, and trials that fork.

## Run it

Native, from a clone of the repository:

```sh
cargo run -p atune_gui                 # opens the bundled demo study
cargo run -p atune_gui -- study.atj    # a journal file written by any atune study
```

The argument is a storage spec, opened through the facade's `open_storage`, so
which specs work is decided by the *features this crate builds the facade with*
— and its default set is `system` alone. A journal file is therefore in; a
`*.db` SQLite study needs the facade's `sqlite` feature and an
`atune://host:port` server needs `remote`, neither of which this crate enables,
and `open_storage` says so by name rather than guessing. With no argument — or if
the spec fails to load, which it reports on stderr first — the viewer opens the
bundled demo study, so the window is never empty.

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
the tests use it as a fixture. It is two studies: a single-objective
population-based-training run with a fork tree, replicate fans and running
trials, and a two-objective study with a clear Pareto front. It is a fixture
chosen to light up every view, not an approximation of a real result, and the
interface labels it as a demo.

## How it is tested

Every chart's data-to-geometry step is a **pure function** that returns
coordinates in a normalised plot box; the app shell only maps that box onto the
screen. So the charts are unit-tested with no window and no GPU, which is where
the correctness of a viewer actually lives: whether the geometry faithfully
represents the data, not whether it looks right.

`egui` and `eframe` are confined to this crate and never reach `atune_core`. The
browser build depends on the model layer plus one WebAssembly-clean feature of
the facade — no operating-system code, no linear-algebra backend, no SQLite — and
CI compiles it for `wasm32-unknown-unknown` on every change.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at
your option.
