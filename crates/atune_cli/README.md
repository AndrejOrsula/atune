# `atune_cli`

The `atune` binary — intended to be the zero-code path for tuning any program
that reads a config file or command-line flags.

## Implementation status

A thin shell over the [`atune`](https://crates.io/crates/atune) library: the
study lives in a single [`JournalStorage`](https://crates.io/crates/atune) file
(the `--study` path), and the CLI is the zero-code path onto it — no daemon, no
server, the file *is* the coordination point.

```console
# Tune any program through its flags: 30 subprocess trials, 2 at a time, TPE.
# {x} is replaced argv-level (never a shell) by each trial's sampled value.
$ atune run --study s.atj --trials 30 --parallel 2 \
        --param x='uniform(0,1)' -- ./train --x={x}

$ atune best   --study s.atj          # the best trial (value + params)
$ atune trials --study s.atj --format json

# Or the scripted handshake, from any language:
$ lr=$(atune ask --study s.atj lr 'loguniform(1e-4,1e-1)')
$ atune tell --study s.atj "$score"
```

A trial's exit status maps to its state (0 → complete with the last stdout
line as the objective; the sentinel `42` → pruned; other nonzero → failed).
`--seed`, `--sampler {random|tpe|qmc|grid}`, `--retry`, `--timeout` and
`--maximize` wire the core policies through. A `--timeout` kills the child's
whole process group, so a wrapper script's grandchildren die with it.

## Subcommands

| Status | Subcommand | Purpose |
|---|---|---|
| Implemented | `run` | tune any program through its flags or config file |
| Implemented | `ask` / `tell` | shell-worker handshake against a study |
| Implemented | `best` / `trials` | inspect a study |
| Implemented | `export` | export to an Optuna journal (for optuna-dashboard) |
| Implemented | `top` | watch a study live in a terminal UI (read-only, no server) |
| Implemented | `report` | write a self-contained static HTML report of a study |
| Planned | `serve` | expose a study to remote workers over the network |


## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
