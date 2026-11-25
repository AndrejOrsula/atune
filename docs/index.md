# atune

Tune hyperparameters in Rust or Python, or run any program that prints a score.
<a href="demo/">Try the live demo</a> to tune a CartPole agent or a test function
in your browser.

## What it is

A study runs trials against an objective and records their results. With a
stateless sampler and fixed search space, the seed and trial number determine
the parameters across thread counts. See [Determinism](concepts/determinism.md).

For reinforcement learning, atune supports early stopping, population-based
training, and [multi-seed evaluation](howto/multi-seed-rl-protocol.md).
[Open ranges](concepts/search-spaces.md#open-search-spaces) can expand within
limits. [`atune doctor`](howto/read-a-doctor-report.md) can suggest bounds
when you prefer to adjust them yourself.

## A 60-second quickstart

### 1. Install

[Set up Rust, Python, or the CLI](tutorial/install.md) from a source checkout.
Registry packages are pending.

### 2. Minimise the Rastrigin function

These examples search two parameters for 256 trials. The minimum is at the origin.

{{ code_block("rastrigin") }}

### 3. Run it

| From the checkout | Command |
|---|---|
| Rust | `cargo run -p atune --example rastrigin` |
| Python, after installation | `python examples/python/rastrigin.py` |

Both print the best trial, objective value, and parameters.

## Where to go next

| Task | Guide |
|---|---|
| Run a study | [First study](tutorial/first-study.md) · [Tune a command](howto/tune-any-program.md) |
| Understand or extend atune | [Studies and trials](concepts/study-and-trial.md) · [Write a sampler](extending/sampler.md) · [Design choices](explanation/why-atune.md) |
| Look up an interface | [CLI](reference/cli.md) · [Python API](api/python.md) · [Rust API](api/rust.md) |
| Explore results | <a href="demo/gallery/">Study viewer</a> · <a href="bench/">Benchmarks</a> · [Benchmark methods](explanation/benchmarks.md) |

The demo runs in memory. The browser viewer shows bundled studies. To open
your own storage, use the read-only native viewer. It reports a load error if
the study cannot be opened.

## Licence

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
