# atune

Tune hyperparameters from Rust or Python, or use the CLI to tune a program that
prints a score. <a href="demo/">Try the live demo</a> with CartPole or a test
function.

<a id="a-60-second-quickstart"></a>

## Quickstart

### 1. Install

Follow [the install guide](tutorial/install.md): `cargo add atune` for Rust, a
one-line installer for the `atune` command, or a source build for Python.

### 2. Minimise the Rastrigin function

The examples search two parameters for 256 trials. The minimum is at the origin.

{{ code_block("rastrigin") }}

### 3. Run it

| Language | Command |
|---|---|
| Rust | `cargo run -p atune --example rastrigin` |
| Python, after installation | `python examples/python/rastrigin.py` |

Each prints the best trial, value, and parameters.

## What it is

A study runs trials against an objective and records results. For stateless
samplers with a fixed space, the seed and trial number determine parameters
across worker counts. See [Determinism](concepts/determinism.md).

For reinforcement learning, atune supports early stopping, population-based
training, and [multi-seed evaluation](howto/multi-seed-rl-protocol.md). It can
also expand [open ranges](concepts/search-spaces.md#open-search-spaces) within
limits and suggest bounds with [`atune doctor`](howto/read-a-doctor-report.md).

## Where to go next

| Task | Guide |
|---|---|
| Run a study | [First study](tutorial/first-study.md) · [Tune a command](howto/tune-any-program.md) |
| Understand or extend atune | [Studies and trials](concepts/study-and-trial.md) · [Write a sampler](extending/sampler.md) · [Design choices](explanation/why-atune.md) |
| Look up an interface | [CLI](reference/cli.md) · [Python API](api/python.md) · [Rust API](api/rust.md) |
| Explore results | <a href="demo/gallery/">Study viewer</a> · <a href="bench/">Benchmarks</a> · [Benchmark methods](explanation/benchmarks.md) |

The demo runs in memory; the browser viewer shows bundled studies. Use the
read-only native viewer to open your own storage.

## Licence

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
