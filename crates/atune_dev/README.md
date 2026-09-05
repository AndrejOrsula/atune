# `atune_dev`


`publish = false`, never a dependency of anything shipped.

## Commands

| Command | What it asserts | Needs |
|---|---|---|
| `cargo dev generate-all --mode {write,check,dry-run}` | The eleven generated outputs are current: the seven pages under `docs/reference/` (`cli`, `catalog`, `features`, `errors`, `space-dsl`, `journal-format`, `environment`), the three Python stubs under `crates/atune_py/python/atune/`, and the link map `docs/api_links.yml` | the workspace |
| `cargo dev check-parity` | Both arms of every `examples/parity.toml` pair print bit-identical `atune-parity/1` blocks | the Python wheel installed (see below) |
| `cargo dev check-parity --rust-golden` | Each Rust arm matches its committed golden under `goldens/parity/` — no Python needed, so this form belongs in the fast gate | the workspace |
| `cargo dev run-examples` | Every example under `examples/rust/` runs — every one, not only the paired ones | the workspace |
| `cargo dev check-api-links` | Every `rust:` path in the API map is a file in the rustdoc tree, every facade page is claimed, every `python:`/`cli:` anchor exists on its page | a fresh `cargo doc` and a built `site/` |
| `cargo dev check-guide-links` | Every prose citation of the guide — in doc comments, READMEs, runtime messages — names a `docs/**.md` page that exists | nothing |
| `cargo dev check-lints` | `atune_py`'s hand-copied lint table still mirrors the workspace's, and its `unsafe` is exactly the recorded inventory | nothing |

The command doc comments in [`src/main.rs`](src/main.rs) are the authority on
each command's flags and failure modes; `cargo dev <command> --help` prints
them.

## Two traps

- **`check-parity` dying with `error while loading shared libraries: libpython3.NN.so.1.0`** is the loader, not the tool: the binary embeds a
  Python interpreter and needs `libpython` at load time. Point
  `LD_LIBRARY_PATH` at the interpreter's `LIBDIR` (the full incantation is in
  `src/main.rs`'s doc comment), and run inside the venv maturin installed the
  wheel into.
- **`check-api-links` reads a shared rustdoc tree.** If `CARGO_TARGET_DIR` is
  shared across repositories, a sibling's `cargo doc` leaves it stale and the
  check reports missing pages that are not missing. Rebuild before believing
  it.

## Where the sources of truth live

Generators read the code's own registries — clap's `CommandFactory`, the
facade's re-export lists, `Cargo.toml` feature tables, the error definitions —
plus two data files in this crate: `pystub_types.toml` (the annotation table
the Python stubs merge over the live module) and `env_public.toml` (the
fail-closed allow/internal lists for the environment-variable reference).
Adding a generated page is one `GeneratedDoc` impl plus one line in
`generate_all.rs`.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
