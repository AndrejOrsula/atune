# atune

Tune hyperparameters from Rust, Python, or the command line. Give atune a search
space and an objective, such as a training score. It proposes configurations
and records the result of each trial.

[Try the browser demo](https://andrejorsula.github.io/atune/latest/demo/)
or [build from a source checkout](docs/tutorial/install.md).
atune is pre-release. Crates.io and PyPI packages are pending.

## Quickstart

From a source checkout, run a seeded, 256-trial search:

```sh
cargo run -p atune --example rastrigin
```

The output gives the best trial, its value, and its parameters. Compare the
[Rust](examples/rust/rastrigin.rs) and [Python](examples/python/rastrigin.py)
examples, or [tune a shell command](examples/cli/tune_a_script.md).

## Documentation

Read the [guide](https://andrejorsula.github.io/atune/) or its
[Markdown source](docs/index.md). See [Why atune](docs/explanation/why-atune.md)
and [Prior art](docs/explanation/prior-art.md) for trade-offs.

## Repository layout

- [`atune`](crates/atune/) provides the Rust API. [`atune_core`](crates/atune_core/) holds the model and traits. [`atune_derive`](crates/atune_derive/) implements `#[derive(Space)]`.
- [`atune_py`](crates/atune_py/) and [`atune_cli`](crates/atune_cli/) provide Python and CLI access. [Examples](examples/) cover all three interfaces.
- [Other crates](crates/) provide the viewer, demo, benchmarks, documentation tools, and example plugin.

## Versioning

Read the [stability policy](docs/project/versioning-and-stability.md) or the [changelog](CHANGELOG.md).

## License

Choose [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
