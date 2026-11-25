# Install atune

atune provides a Rust library, Python package and `atune` command-line tool.
None requires the others. Version 0.1.0 is not published yet, so index installs
are future routes; build from a clone to use atune now.

## What you need

| Form | Requirements |
|---|---|
| Rust library or CLI | Rust 1.92 or newer. The CLI also needs a C compiler to build bundled SQLite. |
| Python | GIL-enabled CPython 3.10 or newer. Building from source needs Rust, maturin and a C compiler. `trials_dataframe()` additionally needs `numpy` 1.21 or newer from `atune[dataframe]`. |

Published Python wheels use `abi3-py310`; installing one will not need Rust.
Free-threaded CPython builds, including `cp314t`, are not shipped.

## Get the source

Run the commands below from an existing source checkout. Until the first
release, readers without a checkout can [try the browser demo](https://andrejorsula.github.io/atune/latest/demo/).

## The Rust library

After release: `cargo add atune`.

Now, add the clone's `crates/atune` as a path dependency:

```toml
atune = { path = "/path/to/atune/crates/atune" }
```

Replace `/path/to/atune` with the clone's path. The default `system` feature
enables OS facilities; other features are opt-in. See the
[feature reference](../reference/features.md).

## The Python package

After release: `pip install atune`.

Now, from an authorized source checkout, create and activate a virtual
environment, then build into it:

```sh
python -m venv .venv
# Activate .venv for your shell before continuing.
pip install maturin
maturin develop --release -m crates/atune_py/Cargo.toml
```

Python remote storage is client-only; run its server with the CLI's
`atune serve`. See the [Python API](../api/python.md).

## The command-line tool

After release: `cargo install atune_cli` (the crate is `atune_cli`; its binary
is `atune`).

Now, from the clone:

```sh
cargo install --path crates/atune_cli
```

Use the CLI to tune another program from its arguments or environment. Follow
[Tune any program](../howto/tune-any-program.md); see the [CLI reference](../reference/cli.md).

## Check that it works

Run these from the clone:

| Form | Command | Expected result |
|---|---|---|
| Rust | `cargo run -p atune --example rastrigin` | Best trial `#151`, `f = 1.865055`, then an `atune-parity/1` block |
| Python | `python examples/python/rastrigin.py` | Same trial and value; first build the wheel above |
| CLI | `atune --version` | `atune 0.1.0` |

The Rust example needs only Cargo. Rust and Python print bit-identical results
on the same machine; [Determinism](../concepts/determinism.md) explains the
limit.

## Building this documentation

See the [documentation gate](../project/contributing.md#the-gates).

## Where to go next

| If you want to | Go to |
|---|---|
| Run one study | **[Your first study](first-study.md)** |
| Tune a program you did not write | [Tune any program](../howto/tune-any-program.md) |
| Learn study and trial basics | [Studies and trials](../concepts/study-and-trial.md) |
| Choose an algorithm feature | [Feature reference](../reference/features.md) |
