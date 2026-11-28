# Install atune

Use the Rust library, Python package, or `atune` CLI independently. The Rust
crates are on crates.io and the CLI has prebuilt binaries. The Python package
is not on PyPI yet, so pip builds it from source.

## What you need

| Form | Requirements |
|---|---|
| Rust library | Rust 1.92 or newer. |
| CLI | Nothing for the prebuilt binary. Building it needs Rust 1.92 or newer and a C compiler for the bundled SQLite. |
| Python | GIL-enabled CPython 3.10 or newer. Building from source needs Rust, maturin and a C compiler. `trials_dataframe()` additionally needs `numpy` 1.21 or newer from `atune[dataframe]`. |

Published Python wheels use `abi3-py310`; installing one will not need Rust.
Free-threaded CPython builds, including `cp314t`, are not shipped.

## Get the source

Run these commands from a source checkout. Without one, [try the browser
demo](https://andrejorsula.github.io/atune/latest/demo/).

## The Rust library

Run `cargo add atune`, or add a clone's `crates/atune` as a path dependency:

```toml
atune = { path = "/path/to/atune/crates/atune" }
```

Replace `/path/to/atune` with the clone's path. The default `system` feature
enables OS facilities; other features are opt-in. See the
[feature reference](../reference/features.md).

## The Python package

Until the PyPI release, let pip build the package from the repository. This
needs Rust and a C compiler; pip fetches maturin itself:

```sh
pip install "atune @ git+https://github.com/AndrejOrsula/atune#subdirectory=crates/atune_py"
```

To work on atune itself, create and activate a virtual environment, then build into
it:

```sh
python -m venv .venv
# Activate .venv for your shell before continuing.
pip install maturin
maturin develop --release -m crates/atune_py/Cargo.toml
```

Python remote storage is client-only; run its server with the CLI's
`atune serve`. See the [Python API](../api/python.md).

## The command-line tool

Install the prebuilt binary on Linux or macOS:

```sh
curl -LsSf https://github.com/AndrejOrsula/atune/releases/latest/download/install.sh | sh
```

The script downloads the archive for your machine from the
[latest release](https://github.com/AndrejOrsula/atune/releases/latest), checks
its SHA-256 digest and copies `atune` into `~/.local/bin`. Set `ATUNE_VERSION`
(such as `0.2.0`) to install another release or `ATUNE_INSTALL_DIR` to choose
the directory. The Linux binaries are statically linked and run on any
distribution.

On Windows, run this in PowerShell:

```powershell
irm https://github.com/AndrejOrsula/atune/releases/latest/download/install.ps1 | iex
```

It installs `atune.exe` into `~\.local\bin` the same way, reads the same two
variables and adds the directory to your user `PATH`; open a new terminal
afterwards. `cargo install atune_cli` builds the same binary from crates.io.

From the clone, install the CLI (`atune_cli` crate, `atune` binary):

```sh
cargo install --path crates/atune_cli
```

Use the CLI to tune another program from its arguments or environment. Follow
[Tune any program](../howto/tune-any-program.md); see the [CLI reference](../reference/cli.md).

## Check that it works

Run from the clone:

| Form | Command | Expected result |
|---|---|---|
| Rust | `cargo run -p atune --example rastrigin` | Best trial `#151`, `f = 1.865055`, then an `atune-parity/1` block |
| Python | `python examples/python/rastrigin.py` | Same trial and value; first build the wheel above |
| CLI | `atune --version` | `atune 0.2.0` |

The Rust example needs only Cargo. Rust and Python print bit-identical results
on the same machine; [Determinism](../concepts/determinism.md) explains the
limit.

<a id="building-this-documentation"></a>

## Where to go next

[Run your first study](first-study.md) or read about [studies and trials](../concepts/study-and-trial.md).
