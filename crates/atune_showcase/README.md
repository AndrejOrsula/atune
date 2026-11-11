# atune_showcase — the live browser demo

Internal (`publish = false`) crate behind the documentation site's live demo at
`/<version>/demo/`. A seeded atune study tunes a real reinforcement learner, or
minimizes a two-dimensional test function, one trial at a time in the browser:

| Problem | Box | Best value |
|---|---|---|
| CartPole (the default) | log10 step size × log10 noise in \[−2.5, 0\]² | lower bound 0 (balancing for all 500 steps from the first epoch on); no location is claimed |
| Rastrigin | \[−5.12, 5.12\]² | 0 at the origin |
| Ackley | \[−5, 5\]² | 0 at the origin |
| Rosenbrock | \[−2, 2\] × \[−1, 3\] | 0 at (1, 1) |
| Himmelblau | \[−5, 5\]² | 0 at four points |
| Custom | \[−5, 5\]² | not known; the page reports the lowest point of a 129 × 129 grid |

The custom function is a formula in `x` and `y` that the visitor types, or
draws on the heatmap: with a brush selected, a click or drag appends Gaussian
valleys or hills to the formula, so the drawing stays an editable, shareable
expression. The page's link carries the formula in its `f` query key.

Nine of the ten catalog samplers (all but NSGA-III: Random, Grid, QMC, TPE, CMA-ES, GP-EI,
NSGA-II, DEHB, CARBS) runs under any of the schedulers (none, Median, ASHA,
Hyperband, Wilcoxon, Patient, PBT, PB2, Freeze-thaw), from a seed and a budget
of at least 4 trials the visitor sets, with no upper limit, at one of six
speeds; it opens at seed 42, 100 trials and the fastest speed. GP-EI,
CARBS and the model map fit their Gaussian processes to the most recent 512
completed trials, so a trial's cost stops growing there, and Grid's lattice
stops at atune's 1024 × 1024 points. The page shows the problem's heatmap with the sampled points; a
model map of what a Gaussian process fitted to the completed trials predicts
(its mean, standard deviation, or expected improvement; for GP-EI, the model
GP-EI itself fits); TPE's good set and CMA-ES's search distribution on the
heatmap; a chart of the values (CARBS: value against cost with its Pareto
front), each trial's gap to the minimum, or x and y per trial; for CartPole,
the best policy balancing the pole; and a table of every trial's parameters,
value, outcome and per-trial seed. Every setting has
a query key, and the page's share link carries them all. It states facts about
each run and never ranks the samplers.

The model map's GP fit, raster sampling and exact hover predictions run in a
dedicated Web Worker. The canvas posts GP-EI's training pairs and shades the
returned samples with the same colors, contours and marker as the inline
path. Only one map and one hover query can be in flight; replies carry the
generation, completed trial count and map, so outdated results are discarded.
Hover readings show `model: …` until the exact pointer position's answer
arrives. The map uses 64 × 64 cells through 128 fitted points and 48 × 48
thereafter. Native sessions, tests and browsers where the worker fails keep
the synchronous fit and row-sliced sampling path. The page exposes the active
path as `data-model-source` (`worker` or `inline`) beside `data-model-points`,
and the reading the hover tooltip last drew as `data-model-hover` (mean and
standard deviation in Rust's round-trip `{:?}` form, empty while none or
pending).

The page shares the portfolio's look through its demo kit v1
(<https://andrejorsula.github.io/demo-kit/v1/>): `demo-kit/` holds
byte-identical copies of the kit's `theme.js` and `tokens.css`, which Trunk
copies beside the page. The page's chrome takes the kit's tokens, and
`app::apply_kit` copies them into egui. Both follow `window.demoTheme()`: an
embedding portfolio page's scheme, else a `#light` or `#dark` fragment, else
the scheme last chosen with the header's toggle or the portfolio's switcher
(`localStorage` key `theme`), else dark; the system preference is not
consulted. The toggle switches the page and the canvas live, and hides when the
demo is embedded. The kit's font resolves against the portfolio host the demo is
served from; the canvas draws its text in the same Inter (4.000 Regular, the
portfolio's own `Inter-Regular.otf`, under the SIL Open Font License 1.1 in
`fonts/OFL-Inter.txt`) through `app::install_fonts`, with egui's bundled fonts
behind it for the glyphs Inter lacks, and exposes the font its frames used as
the canvas's `data-canvas-font`. The favicon is the portfolio's `/img/favicon.svg`, and the `demo-home` links
back to the portfolio hide when the demo is embedded. Refresh the copies from
the portfolio's `static/demo-kit/v1/` only when the kit changes.

Without a scheduler, a test-function trial evaluates `f(x, y)` once. With one
(or with DEHB, which assigns fidelities), a trial is a simulated nine-step
training run whose loss falls from the function's ceiling to exactly `f(x, y)`
with seeded noise (`training`), so pruners can stop it, PBT and PB2 can fork it
from a checkpoint, and Freeze-thaw can pause and resume it. Every step is
integer hashing and basic float arithmetic, so the curves replay identically in
the browser. Cost-aware CARBS uses two minimized objectives; ASHA continues
those multi-objective trials through all nine steps and does not prune them.

## CartPole

The default problem trains a linear policy for Gymnasium's CartPole-v1
with Augmented Random Search. Each trial varies log10 step size (`x`) and
log10 noise (`y`), and minimizes mean episode shortfall over nine training
epochs. Zero is a lower bound: it requires all evaluation episodes to balance
for all 500 steps from the first epoch. The implementation details and
determinism constraints live in [`environment.rs`](src/cartpole/environment.rs)
and [`training.rs`](src/cartpole/training.rs).

The `atune_showcase` binary is the page entry point (`data-bin` in
`index.html`); `atune_showcase_model` is its dedicated browser worker, with a
harmless informational entry point natively. The default binary remains
`atune_showcase`. Natively it runs all 486 problem, sampler and scheduler
combinations (CartPole, the four functions, and the custom function with its
default formula) to completion, in about 75 s for a release build on a busy
32-thread host, and prints
one `run=function/sampler/scheduler`
summary line each, with the sequence digest the page exposes as `data-digest`;
`--trials` also prints every trial, tab-separated, as the page's table formats
it; `--seed N` and `--budget N` change the run as the page's fields do, and
`--run function/sampler/scheduler` (repeatable) selects runs. The page reads the
same slugs from its `function`, `sampler` and `scheduler` query keys, and the
rest of its settings from `f`, `seed`, `trials`, `pace`, `map`, `chart` and
`contours`. Without a `function` key it runs `cartpole`; a link with explicit
keys opens the same run as before.

## Build and serve

```console
$ cd crates/atune_showcase && trunk serve
```

serves the live demo at `http://127.0.0.1:8081/`. Trunk builds with the
workspace's `wasm-release` profile (`opt-level = "z"`, LTO) and runs
`wasm-opt -Oz`. Trunk also builds the worker link (`data-type="worker"`,
`data-loader-shim`), emitting `atune_showcase_model_loader.js`,
`atune_showcase_model.js` and `atune_showcase_model_bg.wasm` beside the page.
Serve these files from the same origin; the worker URL is relative to the
page, including under versioned paths with `--public-url ./`. The shell waits
for the worker's readiness message before sending jobs. Construction,
protocol and worker errors select the inline fallback without a console error.
The published `/demo/` tree also carries the fixture gallery in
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
It checks that a cross-section of runs (`RUNS`, CartPole under no scheduler,
pruners, PBT and Freeze-thaw included, and `CONFIGURED_RUNS` with seed 7 and
324 trials) list the host's trials exactly as the page's table formats them;
the default CartPole page (its copy, its landscape trained in the page, its
policy panel in every layout, a capture mid-run and done, and the in-page time
per training run); Pause, Resume, Reset and every setting's effect on the run;
the custom
formula's typing, links and brush; the share link and query fallbacks; legacy
gallery forwarding and the portfolio embed; keyboard reach and the 320 px and
390 px layouts; the dark, reduced-motion page; and the demo kit (its assets, the canvas's Inter, dark by default over a light system, the header toggle's live, saved switch that drops a fragment, a `#dark` fragment over a saved choice, an embedding page's scheme over both with the toggle hidden, the portfolio links, the status wording, and the page's description and Open Graph tags); a startup whose WebGL2 renderer, wasm-bindgen glue or WebAssembly module fails, which must end in the kit's failure wording with the app's controls disabled and, embedded, post the startup error; and the model worker, including
a copy of the site without the worker's loader whose in-frame fallback must
finish the map and hover the worker's exact reading. The scenario functions are
the authority. Chrome may pick a host GPU despite the requested SwiftShader
flags, so `report.json` records each run's WebGL2 renderer.

```console
$ cargo run -p atune_showcase -- --trials > host.txt
$ cargo run -p atune_showcase -- --trials --seed 7 --budget 324 \
    --run cartpole/tpe/asha --run rastrigin/tpe/none \
    --run rosenbrock/grid/none --run himmelblau/gp/asha \
    --run ackley/cmaes/none > configured.txt
$ python3 crates/atune_showcase/scripts/browser_check.py --site "$OUT" \
    --host host.txt --configured configured.txt --out evidence
```

Bit-exactness is per platform for samplers that use transcendental functions
(`docs/concepts/determinism.md`): only the unscheduled Rastrigin Random and
CartPole Random digests must equal the host's; the other runs match the host to
the displayed precision and repeat bit for bit within the browser build. The
test functions take `cos` and `exp` from the pure-Rust `libm` crate on both
targets, because glibc's `cos` and the wasm build's differ in the last bit at
some points (trial 97 of the default Rastrigin Random run).
