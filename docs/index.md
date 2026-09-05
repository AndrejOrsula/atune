# atune

**Rust-native hyperparameter optimization, built for reinforcement learning.**

atune searches for the configuration that makes a program do better. You
describe the knobs — a learning rate, a batch size, a network width — and atune
proposes values, watches the results, and spends the remaining budget where the
results are best. It runs as a Rust library, as a Python package, and as a
command-line tool that can tune a program it knows nothing about.

!!! warning "Nothing is released yet"
    atune is under construction, no version has been published, and no API is
    stable. These pages are being written alongside the code; a page marked
    *not written yet* is a placeholder rather than a gap in the software.

## What it is

- **A library first.** The objective is a function in your own process — no
  subprocess, no interpreter in the loop. Trials run on real threads, and the
  core compiles to `wasm32`.
- **Reproducible by construction.** With a stateless sampler the parameters of
  trial *n* are a pure function of the study seed, *n* and the search space, so
  changing the thread count changes the wall clock and nothing else. That is a
  [contract](concepts/determinism.md), asserted by tests, not a hope.
- **Built around the methods RL needs.** Multi-fidelity search (DEHB) and
  population-based training (PBT), the pruners that stop a losing run early
  (median, ASHA, Hyperband, Wilcoxon), and multi-seed evaluation protocols —
  because a single seed does not settle whether one configuration beats
  another.
- **A search space that can admit it was wrong.** A range declared
  [open](concepts/search-spaces.md#open-search-spaces) grows while the study
  runs when the best trials crowd its edge — bounded, journaled, and printed
  as it happens — and [`atune doctor`](howto/read-a-doctor-report.md) reports
  the same evidence as advice when you would rather move the bound yourself.
- **Interoperable.** A Python package via PyO3, Optuna journal import and
  export so existing dashboards keep working, and a CLI that tunes any program
  that reads environment variables and prints a number.

## A 60-second quickstart

### 1. Install

For Rust, `cargo add atune`. For Python, `pip install atune`. For the
command-line tool, `cargo install atune_cli`, which installs a binary called
`atune`. Neither package index has anything to serve yet — see
[Install](tutorial/install.md) for how to build from a clone in the meantime.

### 2. Minimise the Rastrigin function

Rastrigin is the standard multimodal test problem: a bowl with a cosine ripple
laid over it, minimised at the origin, and littered with local minima that a
hill climber falls into. Below is the same problem in each language. Neither
listing was typed into this page: both are included, whole and unedited, from
[`examples/`](https://github.com/AndrejOrsula/atune/tree/main/examples) in the
repository, so what you read here is the file you would run.

{{ code_block("rastrigin") }}

The two arms are each idiomatic rather than line-for-line identical, but they
run the same study: 256 trials with the default sampler, in both languages —
and a parity gate compares their results float for float.

### 3. Run it

From a clone, `cargo run -p atune --example rastrigin` for the Rust arm, and
`python examples/python/rastrigin.py` for the Python one after
`maturin develop --release -m crates/atune_py/Cargo.toml`. Each prints the best
trial it found, its objective value, and the parameters that produced it. The
Rust arm prints the same trial number every time, on any number of threads.

## Where to go next

The site is organised by what you are trying to do, not by module.

| If you want to… | Go to |
|---|---|
| Learn atune from nothing, in order | **[Tutorial](tutorial/install.md)** — install, a first study, then a real RL agent |
| Get one specific job done | **[How-to](howto/tune-any-program.md)** — self-contained recipes, in any order |
| Understand what a study, a sampler or a seed *is* | **[Concepts](concepts/study-and-trial.md)** — the shared vocabulary, language-neutral |
| Plug in your own sampler, scheduler or storage | **[Extending](extending/sampler.md)** — the traits, and how to publish one as a crate |
| Look up a flag, a feature or an error | **[Reference](reference/cli.md)** — generated from the code, so it cannot describe something that no longer exists |
| Know why atune is built the way it is | **[Explanation](explanation/why-atune.md)** — the reasoning, the evidence and the measurements |
| Read the API, symbol by symbol | **[Python API](api/python.md)** and **[Rust API](api/rust.md)** |
| Look at a study without installing anything | **<a href="demo/">the study viewer</a>** — the `atune_gui` views compiled to WebAssembly, over a bundled deterministic demo study |
| See how the samplers measure up | **<a href="bench/">the benchmark page</a>** — the kurobako suite's own interactive output, and [what it does and does not measure](explanation/benchmarks.md) |

The browser viewer is demo-only: it renders bundled deterministic studies and
cannot open a caller's storage. The native viewer accepts an explicit storage
spec, reports an explicit load failure instead of silently switching to demo
data, and remains read-only.

## Licence

Dual-licensed under [Apache-2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT), at your
option.
