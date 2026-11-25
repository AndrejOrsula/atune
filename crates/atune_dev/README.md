# `atune_dev`

The repository's unpublished developer tool, invoked as `cargo dev` through
`.cargo/config.toml`. It generates reference outputs from code and declared
data; `--mode check` detects drift. It is not a shipped dependency.

## Commands

| Command | What it asserts | Needs |
|---|---|---|
| `cargo dev generate-all --mode {write,check,dry-run}` | Checks or writes the twelve generated outputs: seven reference pages, four Python stubs, and `docs/api_links.yml` | the workspace |
| `cargo dev check-parity` | Both arms of every `examples/parity.toml` pair print bit-identical `atune-parity/1` blocks | the Python wheel installed |
| `cargo dev check-parity --rust-golden` | Each Rust arm matches its committed golden under `goldens/parity/`; no Python needed | the workspace |
| `cargo dev run-examples` | Every example under `examples/rust/` runs | the workspace |
| `cargo dev check-api-links` | API-map Rust paths resolve in rustdoc; facade pages are claimed; Python and CLI anchors exist | a fresh `cargo doc` and built `site/` |
| `cargo dev check-guide-links` | Each prose citation of the guide names an existing `docs/**/*.md` page | nothing |
| `cargo dev check-lints` | `atune_py`'s lint table mirrors the workspace table, its `unsafe` matches the recorded inventory, and source suppression counts stay at or below ceilings that only go down | nothing |

See [`src/main.rs`](src/main.rs) or `cargo dev <command> --help` for flags and
failure behavior.

## Where the sources of truth live

Generators in `src/generate_all.rs` read code registries,
`pystub_types.toml`, and `env_public.toml`. Edit their source, then run
`cargo dev generate-all --mode write`; do not hand-edit outputs. Gates are
documented in [Contributing](../../docs/project/contributing.md).

The optional Python Optuna adapter keeps annotations in shipped `.py` source.
`pystub` checks its exports and parameters against `pystub_types.toml`; API
link generation uses the same surface. Generation needs no installed Optuna.

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
