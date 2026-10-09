# atune_showcase — the live browser demo

Internal (`publish = false`) crate behind the documentation site's live demo at
`/<version>/demo/`. A seeded atune study minimizes a
two-dimensional test function one trial at a time in the browser:

| Function | Box | Global minimum |
|---|---|---|
| Rastrigin | \[−5.12, 5.12\]² | 0 at the origin |
| Ackley | \[−5, 5\]² | 0 at the origin |
| Rosenbrock | \[−2, 2\] × \[−1, 3\] | 0 at (1, 1) |
| Himmelblau | \[−5, 5\]² | 0 at four points |
| Custom | \[−5, 5\]² | not known; the page reports the lowest point of a 129 × 129 grid |

The custom function is a formula in `x` and `y` that the visitor types, or
draws on the heatmap: with a brush selected, a click or drag appends Gaussian
valleys or hills to the formula, so the drawing stays an editable, shareable
expression. The page's link carries the formula in its `f` query key.

Any of the nine catalog samplers (Random, Grid, QMC, TPE, CMA-ES, GP-EI,
NSGA-II, DEHB, CARBS) runs under any of the schedulers (none, Median, ASHA,
Hyperband, Wilcoxon, Patient, PBT, PB2, Freeze-thaw), from a seed and a budget
of 4 to 256 trials the visitor sets (seed 42 and 64 trials by default), at one
of six speeds. The page shows the function's heatmap with the sampled points; a
model map of what a Gaussian process fitted to the completed trials predicts
(its mean, standard deviation, or expected improvement; for GP-EI, the model
GP-EI itself fits); TPE's good set and CMA-ES's search distribution on the
heatmap; a chart of the values (CARBS: value against cost with its Pareto
front), each trial's gap to the minimum, or x and y per trial; and a table of
every trial's parameters, value, outcome and per-trial seed. Every setting has
a query key, and the page's share link carries them all. It states facts about
each run and never ranks the samplers.

Without a scheduler, a trial evaluates `f(x, y)` once. With one (or with DEHB,
which assigns fidelities), a trial is a simulated nine-step training run whose
loss falls from the function's ceiling to exactly `f(x, y)` with seeded noise
(`training`), so pruners can stop it, PBT and PB2 can fork it from a
checkpoint, and Freeze-thaw can pause and resume it. Every step is integer
hashing and basic float arithmetic, so the curves replay identically in the
browser.

## Layout

| Module | Role |
|---|---|
| `controller` | Owns the study and builds the chosen sampler and scheduler. `tick` runs at most one `ask`/train/`tell` transaction; Start, Pause, Resume, Step, Reset and a change of function, sampler, scheduler, seed or budget act between transactions, and a new configuration is built before the old run is replaced. No window, clock or browser, so host tests drive the exact sequence. |
| `problem` | The objectives: the four shown functions, the `(x − 1.25)²` regression fixture, and a custom landscape, with declared bounds so CMA-ES sees the whole space. |
| `formula` | The custom-function language: a bounded recursive-descent parser (4096 bytes, nesting 32) compiled to a fixed-stack postfix program. |
| `landscape` | A parsed formula scanned on a 129 × 129 grid of \[−5, 5\]² (finite everywhere, with its lowest point and ceiling) and the brush strokes that append to it. |
| `training` | The simulated training curve a scheduled trial reports from. |
| `heatmap` | Pure geometry: sampled value fields, their color ramps and marching-squares contours, and the unit-square mapping. |
| `belief` | What a run has learned, from public atune state only: the Gaussian process over the completed trials, TPE's good set, and CMA-ES's search ellipses. |
| `chart` | The gap-to-minimum (log scale) and per-parameter charts beside `atune_gui`'s history chart. |
| `app` | `Session`: frame pacing at six speeds, the view settings, the custom function and its brush, and egui painting of the heatmap, the model map (computed a few rows per frame within a time slice) and the chart, with hover readings. Renders headless in tests. |
| `web` | Wasm only. Wires the semantic DOM controls and the share link, the eframe canvas, pausing when the page is hidden, and the portfolio embed's `wasm-demo-ready`/`wasm-demo-error` messages. |

The `atune_showcase` binary is the only browser entry point (`data-bin` in
`index.html`). Natively it runs all 405 function, sampler and scheduler
combinations (the custom function with its default formula) to completion and prints one `run=function/sampler/scheduler`
summary line each, with the sequence digest the page exposes as `data-digest`;
`--trials` also prints every trial, tab-separated, as the page's table formats
it; `--seed N` and `--budget N` change the run as the page's fields do, and
`--run function/sampler/scheduler` (repeatable) selects runs. The page reads the
same slugs from its `function`, `sampler` and `scheduler` query keys, and the
rest of its settings from `f`, `seed`, `trials`, `pace`, `map`, `chart` and
`contours`.

## Build and serve

```console
$ cd crates/atune_showcase && trunk serve
```

serves the live demo at `http://127.0.0.1:8081/`. Trunk builds with the
workspace's `wasm-release` profile (`opt-level = "z"`, LTO) and runs
`wasm-opt -Oz`. The published `/demo/` tree also carries the fixture gallery in
its `gallery/` child; build it the way CI does:

```console
$ (cd crates/atune_showcase && trunk build index.html --release --locked --dist "$OUT" --public-url ./)
$ (cd crates/atune_gui && trunk build index.html --release --locked --dist "$OUT/gallery" --public-url ./)
$ bash crates/atune_showcase/scripts/check_demo_tree.sh "$OUT"
```

The root build must come first, because `trunk build --dist` empties its
destination. For a published tree, CI also sets `RUSTFLAGS` to remap the
home, toolchain and checkout prefixes out of panic locations, and fails if one
survives (the `docs.yml` "the wasm demo" step). A request carrying one of the gallery's query keys (`view`,
`study`, `trial`, `param`) is forwarded to `gallery/` with its query and
fragment, so links made before the split still open the viewer.

## Browser check

`scripts/browser_check.py` serves an assembled tree under a versioned path and
drives headless Chrome through the gallery harness's `cdp_capture.py` client.
It checks that a cross-section of runs (`RUNS`, and `CONFIGURED_RUNS` with seed
7 and 100 trials) list the host's trials exactly as the page's table formats
them; Pause, Resume, Reset and every setting's effect on the run; the custom
formula's typing, links and brush; the share link and query fallbacks; legacy
gallery forwarding and the portfolio embed; keyboard reach and the 320 px and
390 px layouts; and the dark, reduced-motion page. The scenario functions are
the authority. Chrome may pick a host GPU despite the requested SwiftShader
flags, so `report.json` records each run's WebGL2 renderer.

```console
$ cargo run -p atune_showcase -- --trials > host.txt
$ cargo run -p atune_showcase -- --trials --seed 7 --budget 100 \
    --run rastrigin/tpe/none --run rosenbrock/grid/none \
    --run himmelblau/gp/asha --run ackley/cmaes/none > configured.txt
$ python3 crates/atune_showcase/scripts/browser_check.py --site "$OUT" \
    --host host.txt --configured configured.txt --out evidence
```

Bit-exactness is per platform for samplers that use transcendental functions
(`docs/concepts/determinism.md`): only the unscheduled Rastrigin Random
digest must equal the host's; the other runs match the host to the displayed
precision and repeat bit for bit within the browser build.
