# atune_showcase — the live browser demo

Unpublished browser demo at `/<version>/demo/`. Choose CartPole, a test
function, or a custom formula:

| Problem | Box | Best value |
|---|---|---|
| CartPole (the default) | log10 step size × log10 noise in [−2.5, 0]² | lower bound 0 (balancing for all 500 steps from the first epoch on); no location is claimed |
| Rastrigin | [−5.12, 5.12]² | 0 at the origin |
| Ackley | [−5, 5]² | 0 at the origin |
| Rosenbrock | [−2, 2] × [−1, 3] | 0 at (1, 1) |
| Himmelblau | [−5, 5]² | 0 at four points |
| Custom | [−5, 5]² | not known; the page reports the lowest point of a 129 × 129 grid |

Enter a formula in `x` and `y`, or draw Gaussian valleys and hills. Share links
store the formula in the `f` query key.

Nine samplers (all but NSGA-III) support the listed schedulers. Set seed,
budget (at least 4), and speed; defaults are seed 42 and 100 trials. GP-EI and
CARBS fit up to 512 completed trials; Grid's lattice is at most 1024 × 1024.
The page shows sampled points, predictions, trial values and parameters, and the
CartPole policy. Settings can be shared by query string. Runs are not ranked.

The model map runs GP fitting, raster sampling, and hover prediction in a Web
Worker. Native runs, tests, and worker failures use the synchronous fallback.
`data-model-source` reports `worker` or `inline`; `data-model-points` reports
the fitted trial count, `0` below the fit minimum, and an empty value when the
map is off or not ready for the current run. The pointer maps into the problem
box with clamping. `data-model-hover` is the last exact mean and deviation,
separated by a space and formatted with Rust `{:?}`; it is empty when the
pointer leaves the plot or the answer is pending. Only one fit or hover request
is outstanding, and replies for a stale generation, map, or pointer position
are discarded.

The page uses the portfolio's [demo kit v1](https://andrejorsula.github.io/demo-kit/v1/).
`demo-kit/` contains vendored copies of its `theme.js` and `tokens.css`. The
deployed kit documents the shared behavior; keep these local assets compatible
with that v1 contract when refreshing them.
Theme selection follows `window.demoTheme()`: embedding page, `#light` or
`#dark` fragment, saved `theme` choice, then dark. It ignores the system
preference. The header toggle updates the page and canvas live and hides when
embedded.

The canvas bundles Inter Regular 4.000 from the Inter Project, under the SIL
Open Font License 1.1 (`fonts/OFL-Inter.txt`); egui fonts provide missing
glyphs. The page chrome loads Inter from the demo-kit host. The page uses the
portfolio's `/img/favicon.svg`; its `demo-home` links hide when embedded.

Without a scheduler, each test-function trial evaluates `f(x, y)` once.
Schedulers and DEHB run a nine-step synthetic training trial with seeded noise
that ends at `f(x, y)`. Pruners can stop it, PBT and PB2 can fork it, and
Freeze-thaw can pause and resume it. Cost-aware CARBS uses two minimized
objectives. ASHA runs those trials through all nine steps without pruning.

## CartPole

The default problem trains a linear Gymnasium CartPole-v1 policy with
Augmented Random Search. Trials vary log10 step size (`x`) and log10 noise (`y`),
minimizing mean episode shortfall over nine epochs. Zero is a lower bound: all
evaluation episodes must balance for 500 steps from the first epoch. See
[`environment.rs`](src/cartpole/environment.rs) and
[`training.rs`](src/cartpole/training.rs) for implementation and determinism
details.

`atune_showcase` is the page entry point (`data-bin` in `index.html`);
`atune_showcase_model` is the browser worker. Native runs print all 486
problem/sampler/scheduler combinations as `run=function/sampler/scheduler`.
Each line includes the sequence digest exposed as `data-digest`. `--trials`
also prints the tab-separated trial rows used by the page.
`--seed N`, `--budget N`, and repeatable `--run function/sampler/scheduler`
select the run. The page reads `function`, `sampler`, and `scheduler` plus
`f`, `seed`, `trials`, `pace`, `map`, `chart`, and `contours` from its query;
without `function`, it opens CartPole.

## Build and serve

```console
$ cd crates/atune_showcase && trunk serve
```

serves the demo at `http://127.0.0.1:8081/`. Serve the worker from the same
origin; its relative URL also works under versioned paths with `--public-url ./`.
The page waits for the worker's readiness message and falls back inline on
construction, protocol, or worker errors.

The `/demo/` tree also contains the gallery. Build the showcase first because
`trunk build --dist` empties its destination. From the repository root:

```sh
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
(cd crates/atune_showcase && trunk build index.html --release --locked --dist "$OUT" --public-url ./)
(cd crates/atune_gui && trunk build index.html --release --locked --dist "$OUT/gallery" --public-url ./)
bash crates/atune_showcase/scripts/check_demo_tree.sh "$OUT"
```

Requests with gallery query keys (`view`, `study`, `trial`, `param`) go to
`gallery/` with their query and fragment, so existing links still open the viewer.

## Browser check

`scripts/browser_check.py` serves the assembled tree from loopback under a
versioned path and drives headless Chrome with `cdp_capture.py`. Its scenarios
define coverage. It checks:

- A cross-section of runs (`RUNS`, including CartPole without a scheduler,
  pruners, PBT, and Freeze-thaw) and `CONFIGURED_RUNS` with seed 7 and 324
  trials. Each run must list the host's trials as formatted by the page's table.
- The default CartPole page: its copy, landscape trained in the page, policy
  panel in every layout, captures during and after a run, and in-page time per
  training run.
- Pause, Resume, Reset, and each setting's effect on the run; custom formula
  typing, links, and brush; the share link, its query fallbacks, and the copy
  button's clipboard write.
- Legacy gallery forwarding, the portfolio embed, keyboard reach, Tab out of
  a focused canvas, initially disabled controls, and canvas focus release when
  the page signals readiness.
- The 320 px and 390 px layouts; dark mode and reduced motion.
- The demo kit assets, canvas Inter font, dark default over a light system,
  the header toggle changing theme live, saving its choice, and removing a
  fragment; a `#dark` fragment taking precedence over a saved choice; and an
  embedding page's scheme taking precedence over both, with the toggle hidden.
  It also checks portfolio links, status wording, the page description, and
  Open Graph tags.
- Startup failures when WebGL2, wasm-bindgen glue, or the WebAssembly module is
  unavailable. The app must show the kit's failure wording and disable its
  controls; an embedded page must also receive the startup error.
- The model worker and a copy of the site served without its loader. The
  in-frame fallback must finish the map and return the worker's exact hover
  reading.

The browser check starts Chrome with SwiftShader flags, which request a
software renderer but do not guarantee one. `report.json` records the WebGL2
renderer used for each run.

```sh
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
mkdir -p "$OUT/site"
(cd crates/atune_showcase && trunk build index.html --release --locked --dist "$OUT/site" --public-url ./)
(cd crates/atune_gui && trunk build index.html --release --locked --dist "$OUT/site/gallery" --public-url ./)
bash crates/atune_showcase/scripts/check_demo_tree.sh "$OUT/site"
cargo run -p atune_showcase -- --trials > "$OUT/host.txt"
cargo run -p atune_showcase -- --trials --seed 7 --budget 324 --run cartpole/tpe/asha --run rastrigin/tpe/none \
    --run rosenbrock/grid/none --run himmelblau/gp/asha --run ackley/cmaes/none > "$OUT/configured.txt"
python3 crates/atune_showcase/scripts/browser_check.py --site "$OUT/site" \
    --host "$OUT/host.txt" --configured "$OUT/configured.txt" --out "$OUT/evidence"
```

For samplers that use transcendental functions, bit-exactness is per platform
(`docs/concepts/determinism.md`). Only the unscheduled Rastrigin Random and
CartPole Random digests must match the host. Other runs must match host values
to the displayed precision and repeat bit for bit within the browser build.
Both targets use pure-Rust `libm` for the test functions' `cos` and `exp`:
glibc's `cos` and the wasm build's differ in the last bit at some points, such
as trial 97 of the default Rastrigin Random run.
