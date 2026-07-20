# `atune_cli`

The `atune` binary — intended to be the zero-code path for tuning any program
that reads a config file or command-line flags.

## Implementation status

**A stub with no subcommands.** The binary builds, runs, and prints what the
`atune` library can already do and lists the planned subcommands. It exists so that the workspace layout, the binary name and the
release gate are real. Nothing here parses arguments yet, and nothing here
pretends to.

To tune something today, use the [`atune`](https://crates.io/crates/atune)
library directly; `cargo run -p atune --example rastrigin` is a working study
in about twenty lines.

## Planned subcommands (not available yet)

| Status | Subcommand | Purpose |
|---|---|---|
| Planned | `run` | tune any program through its flags or config file |
| Planned | `ask` / `tell` | shell-worker handshake against a study |
| Planned | `best` / `trials` | inspect a study |
| Planned | `top` | watch a running study in a terminal UI |
| Planned | `report` | render a static HTML report |
| Planned | `serve` | expose a study to remote workers over the network |


## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
