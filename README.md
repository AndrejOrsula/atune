# atune

**Rust-native hyperparameter optimization, built for reinforcement learning.**

atune searches for the configuration that makes a program do better. You
describe the knobs — a learning rate, a batch size, a network width — and atune
proposes values, watches the results, and spends the remaining budget where the
results are best. It runs as a Rust library, as a Python package, and as a
command-line tool that can tune a program it knows nothing about.

[The guide's front page](docs/index.md) lists what it does,
[Why atune](docs/explanation/why-atune.md) argues for it, and
[Prior art](docs/explanation/prior-art.md) says where another tool is the
better answer.

## Quickstart

Three statements — create, optimize, read the best trial — minimise the 2-D
Rastrigin function on four threads, reproducibly:

```rust
use atune::space::Scale;
use atune::study::{Budget, Study, StudyConfig};

let study = Study::builder()
    .parallelism(4)
    .budget(Budget::new_with_trials(256))
    .create(StudyConfig::new("rastrigin").with_seed(42))?;

study.optimize(|ctx| {
    let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
    let bowl = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
    Ok((20.0 + bowl(x) + bowl(y)).into())
})?;

let best = study.best_trial()?.expect("256 trials were evaluated");
```

The runnable files are [`examples/rust/rastrigin.rs`](examples/rust/rastrigin.rs)
and, from Python, [`examples/python/rastrigin.py`](examples/python/rastrigin.py);
`cargo dev check-parity` checks that both find the same trial, bit for bit.

**From a shell**, with nothing linked against atune, `atune run` spawns your
program once per trial, substitutes the sampled values into its arguments, and
reads the objective off its last line of standard output:

```sh
atune run --study thermostat.atj --trials 12 --seed 7 --param 'kp=uniform(0.05, 1.0)' \
    --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
```

That command comes from
[`examples/cli/tune_a_script.md`](examples/cli/tune_a_script.md), which
`cargo test -p atune_cli --test cli_docs` executes.

## Documentation

A development snapshot of the guide is published at
<https://andrejorsula.github.io/atune/>; the same pages start at
[`docs/index.md`](docs/index.md).

## Repository layout

| Path | Contents |
|---|---|
| [`docs/`](docs/index.md) | The guide |
| [`examples/`](examples/) | Every listing the guide shows — Rust, Python, CLI — each gated by a test |
| `crates/atune_core` | Model, the four plugin seams, samplers, schedulers, storage — `wasm32`-clean |
| `crates/atune` | The facade: re-exports, feature wiring, the heavier-dependency algorithms |
| `crates/atune_cli` | The `atune` binary |
| `crates/atune_derive` | `#[derive(Space)]` — a typed config struct as a search space |
| `crates/atune_py` | The Python package, built with PyO3 |

## Versioning

See [versioning](docs/project/versioning-and-stability.md) and
[`CHANGELOG.md`](CHANGELOG.md).

## License

Licensed under either of [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at
your option.
