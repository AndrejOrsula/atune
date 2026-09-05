# atune

**Rust-native hyperparameter optimization, built for reinforcement learning.**

atune searches for the configuration that makes a program do better. You
describe the knobs — a learning rate, a batch size, a network width — and atune
proposes values, watches the results, and spends the remaining budget where the
results are best. It runs as a Rust library, as a Python package, and as a
command-line tool that can tune a program it knows nothing about.

## Why another HPO framework?

- **Rust-native.** The objective is a function in your own process — no
  subprocess, no interpreter in the loop. Real threads with no GIL, a single
  binary with no runtime to ship beside it, and a core that compiles to `wasm32`.
- **RL-first.** The methods that demonstrably work for reinforcement learning
  are the design centre rather than an afterthought: multi-fidelity search
  (ASHA, Hyperband, DEHB), population-based training (PBT, PB2), freeze-thaw,
  in-loop online tuning, and multi-seed evaluation protocols — because one seed
  does not settle whether one configuration beats another.
- **A search space that can admit it was wrong.** A range declared `open`
  grows while the study runs when the best trials crowd its edge — bounded by
  an explicit limit, rolled back if the new region only fails, every move
  journaled and printed as it happens. The overnight run no longer dies on a
  guessed bound, and `atune doctor` gives the same evidence as advice when
  you would rather move it yourself.
- **Reproducible by construction.** With a stateless sampler the parameters of
  trial *n* are a pure function of the study seed, *n* and the search space, so
  changing the thread count changes the wall clock and nothing else. That is a
  [contract](docs/concepts/determinism.md) with tests behind it.
- **Interop, not isolation.** A Python package via PyO3, Optuna journal and
  RDB-SQLite import/export so existing dashboards keep working, and a CLI that
  tunes any program that prints a number.

[Why atune](docs/explanation/why-atune.md) argues it at length,
[Prior art](docs/explanation/prior-art.md) says where an existing tool is the
better answer, and [Benchmarks](docs/explanation/benchmarks.md) is the measured
comparison, each number with the command that reproduces it.

## Quickstart

Three statements — create, optimize, read the best trial — minimise the 2-D
Rastrigin function on four threads, reproducibly:

```rust
use atune::prelude::*;

let study = Study::builder()
    .parallelism(4)
    .budget(Budget::trials(256))
    .create(StudyConfig::new("rastrigin").with_seed(42))?;

study.optimize(|ctx| {
    let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
    let bowl = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
    Ok((20.0 + bowl(x) + bowl(y)).into())
})?;

let best = study.best_trial()?.expect("256 trials were evaluated");
```

Storage is in memory until you ask for something durable, the sampler defaults
to uniform `Random`, and the closure needs no type annotation. That listing is
the `atune` crate's own rustdoc quickstart, so `cargo test --workspace --doc`
compiles and runs it; the same study as a runnable file, with its output printed,
is [`examples/rust/rastrigin.rs`](examples/rust/rastrigin.rs) —
`cargo run -p atune --example rastrigin`, byte-identical output on every run and
on any number of threads.

**From Python**, the same study is
[`examples/python/rastrigin.py`](examples/python/rastrigin.py). That the two
agree is not a claim: `cargo dev check-parity` runs both arms and compares the
best trial's number, value and every parameter, floats bit for bit.

**From a shell**, with nothing linked against atune, `atune run` spawns your
program once per trial, substitutes the sampled values into its arguments, and
reads the objective off its last line of standard output:

```sh
atune run --study thermostat.atj --trials 12 --seed 7 --param 'kp=uniform(0.05, 1.0)' \
    --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
```

That is copied out of
[`examples/cli/tune_a_script.md`](examples/cli/tune_a_script.md), which tunes a
thermostat rather than a neural network, and which
`cargo test -p atune_cli --test cli_docs` executes with its output asserted — so
the command above is one that has run, not one that ought to work.

## Documentation

The guide is written; it is not deployed yet, so read it here —
[`docs/`](docs/index.md) is the landing page, and it is organised by what you
are trying to do: [Tutorial](docs/tutorial/install.md) to learn in order,
[How-to](docs/howto/tune-any-program.md) for one job at a time,
[Concepts](docs/concepts/study-and-trial.md) for the vocabulary,
[Extending](docs/extending/sampler.md) to plug in your own sampler, scheduler or
storage, and [Reference](docs/reference/cli.md) — flags, features, errors and
formats, generated from the code, so it cannot describe something that no longer
exists.

## Repository layout

| Path | Contents |
|---|---|
| [`examples/`](examples/) | Every listing the guide shows — Rust, Python, CLI — each gated by a test |
| `crates/atune_core` | Model, the four plugin seams, samplers, schedulers, storage — `wasm32`-clean |
| `crates/atune` | The facade: re-exports, feature wiring, the heavier-dependency algorithms |
| `crates/atune_cli` | The `atune` binary |
| `crates/atune_derive` | `#[derive(Space)]` — a typed config struct as a search space |
| `crates/atune_py` | The Python package, built with PyO3 |

## Versioning

[`docs/project/versioning-and-stability.md`](docs/project/versioning-and-stability.md)
states what "stable" will mean. [`CHANGELOG.md`](CHANGELOG.md) is what a first
release would contain.

## License

Licensed under either of [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at
your option.
