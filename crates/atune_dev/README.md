# `atune_dev`

The repository's internal developer tool, invoked as `cargo dev` through the
alias in `.cargo/config.toml`. It owns generated reference outputs and
cross-cutting repository checks. Generated pages derive from code and declared
data; `--mode check` detects drift. The crate is unpublished and is not a
dependency of shipped packages.

## Commands

| Command | What it asserts | Needs |
|---|---|---|
| `cargo dev generate-all --mode {write,check,dry-run}` | The twelve generated outputs are current: seven pages under `docs/reference/` (`cli`, `catalog`, `features`, `errors`, `space-dsl`, `journal-format`, `environment`), four Python stubs under `crates/atune_py/python/atune/`, and `docs/api_links.yml` | the workspace |
| `cargo dev check-parity` | Both arms of every `examples/parity.toml` pair print bit-identical `atune-parity/1` blocks | the Python wheel installed |
| `cargo dev check-parity --rust-golden` | Each Rust arm matches its committed golden under `goldens/parity/`; no Python needed | the workspace |
| `cargo dev run-examples` | Every example under `examples/rust/` runs | the workspace |
| `cargo dev check-api-links` | API-map Rust paths resolve in rustdoc; facade pages are claimed; Python and CLI anchors exist | a fresh `cargo doc` and built `site/` |
| `cargo dev check-guide-links` | Each prose citation of the guide names an existing `docs/**/*.md` page | nothing |
| `cargo dev check-lints` | `atune_py`'s lint table mirrors the workspace table, its `unsafe` matches the recorded inventory, and source suppression counts stay at or below ceilings that only go down | nothing |

Command flags and failure behavior are documented by the command definitions in
[`src/main.rs`](src/main.rs); `cargo dev <command> --help` prints them.

## Where the sources of truth live

The generators are registered in `src/generate_all.rs` and read existing code
registries plus `pystub_types.toml` and `env_public.toml`. Update a generator or
its source data, then run `cargo dev generate-all --mode write`; generated
outputs are never hand-edited. The implementation and repository gates are
maintained in code and [Contributing](../../docs/project/contributing.md).

The optional Python Optuna adapter keeps annotations in its shipped `.py`
source. `pystub` loads that source beside the embedded native API and checks
its exports and parameters against `pystub_types.toml`; `api-links` uses the
same surface. No fifth stub or installed Optuna is needed for generation.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
