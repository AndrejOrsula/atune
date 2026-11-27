# `atune_dev`

Repository tool invoked as `cargo dev` through `.cargo/config.toml`. It
generates reference outputs; `--mode check` reports drift. It is not a runtime
dependency.

## Commands

| Command | What it checks | Prerequisites |
|---|---|---|
| `cargo dev generate-all --mode {write,check,dry-run}` | Generated reference pages, Python stubs, and API map | Workspace |
| `cargo dev check-parity` | Rust and Python `atune-parity/1` outputs | Python wheel installed |
| `cargo dev check-parity --rust-golden` | Rust examples against saved reference output | Workspace |
| `cargo dev run-examples` | Rust examples | Workspace |
| `cargo dev check-api-links` | Rust, Python, and CLI API links | Fresh `cargo doc` and built `site/` |
| `cargo dev check-guide-links` | Prose links to guide pages | None |
| `cargo dev check-lints` | Python lint settings, unsafe inventory, suppression limits | None |

See [`src/main.rs`](src/main.rs) or `cargo dev <command> --help` for options;
the [contributor guide](../../docs/project/contributing.md#checks) lists
repository checks.

<a id="where-the-sources-of-truth-live"></a>

## Generator inputs

Generators read code registries, `pystub_types.toml`, and `env_public.toml`.
Edit those inputs, then run `cargo dev generate-all --mode write`; do not edit
generated files by hand.

The Python Optuna adapter's annotations live in shipped `.py` source.
`pystub` checks its exports and parameters against `pystub_types.toml`. API link
generation needs no installed Optuna.

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
