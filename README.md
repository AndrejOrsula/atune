# atune

Tune hyperparameters in Rust or Python. The CLI passes parameters to your program and reads its score.

[Try the browser demo](https://andrejorsula.github.io/atune/latest/demo/)

<img src="docs/assets/rastrigin-search.png" width="600" alt="Across 256 trials, the best Rastrigin score drops from 23.37 to 1.865 at trial 151 and stays there.">

## Quickstart

Run the 256-trial search from the root of a source checkout. The crates.io and PyPI releases are pending.

**[Rust](examples/rust/rastrigin.rs)** (1.92 or newer)

```sh
cargo run -p atune --example rastrigin
```

**[Python](examples/python/rastrigin.py)** · [Install the bindings](docs/tutorial/install.md#the-python-package)

```sh
python examples/python/rastrigin.py
```

Both examples use seed `42` and print `best trial #151: f = 1.865055`.

## Documentation

- [Change the search space or trial budget](https://andrejorsula.github.io/atune/latest/tutorial/first-study/).
- [Run a CLI study](examples/cli/tune_a_script.md#one-command) on the [thermostat script](examples/cli/tune_a_script.in/thermostat.sh).
- [Read the user guide](https://andrejorsula.github.io/atune/).

<details>
<summary>More guides and project links</summary>

[Build from source](docs/tutorial/install.md) ·
[Multi-seed evaluation](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/) ·
[Why atune](https://andrejorsula.github.io/atune/latest/explanation/why-atune/) ·
[Prior art](https://andrejorsula.github.io/atune/latest/explanation/prior-art/)

### Repository layout

[Crates](crates/) · [Examples](examples/) · [Guide source](docs/index.md)

### Versioning

[Stability policy](docs/project/versioning-and-stability.md) · [Changelog](CHANGELOG.md)

</details>

## License

Licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
