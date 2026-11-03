# `atune_cli`

The `atune` binary — the zero-code path for tuning any program that takes its
knobs as command-line flags or environment variables and prints a number.

## What this crate is

A thin shell over the [`atune`](https://crates.io/crates/atune) library.
`run`, `ask` and `tell` coordinate through a journal head (the `--study`
path) and immutable records in its `.d` directory. Workers share those paths
with no daemon in the middle. The read commands (`best`, `trials`, `top`,
`report`, `importance`, `doctor`, `export`, `recipe`) open that path read-only and also
accept a SQLite file or an `atune://host:port` server. `import` and `serve` take
a `--storage` spec instead — `:memory:`, a journal, or a SQLite database.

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

A trial’s exit status maps to its state (0 → complete with the objective parsed
from the last non-empty stdout line, either a bare number or a JSON object with
a `value` or `values` field; the sentinel `42`, changeable with
`--prune-exit-code`, → pruned; other nonzero → failed). `--seed`,
`--sampler {random|tpe|qmc|grid|gp|cmaes}`, `--retry`, `--timeout` and `--maximize` wire
the core policies through, and `--seeds`/`--test-seeds`/`--aggregate`/`--pairing`
wire the multi-seed protocol. A `--param` range may end in the growth grammar —
`uniform(0, 10, open=up, limit=..=200)` — declaring a bound that grows while
the run goes, one printed line per decision. On Unix, `--timeout` kills the
child's whole process group, so a wrapper script's grandchildren die with it.
On other platforms, timeout cleanup kills only the direct child. If a surviving
descendant inherited stdout or stderr, joining its pipe reader can keep the run
waiting indefinitely after the timeout.

## Subcommands

Thirteen, paired below where they are two halves of one job:

| Subcommand | Purpose |
|---|---|
| `run` | tune any program through its argument list |
| `ask` / `tell` | shell-worker handshake against a study |
| `best` / `trials` | inspect a study |
| `top` | watch a study live in a terminal UI (read-only, no server) |
| `report` | write a self-contained static HTML report of a study |
| `importance` | rank the parameters by PED-ANOVA importance |
| `doctor` | report findings that likely cost you budget, each with a fix — `--format json` for scripts, exit `3` on findings so CI can gate on it |
| `export` | export to an Optuna journal or RDB-SQLite (for optuna-dashboard) |
| `import` | import an Optuna journal into a backend that supports atomic imports |
| `recipe` | export a population-trained trial's root-to-leaf schedule as JSON |
| `serve` | expose a study to remote workers over the network |

Every flag of every one of them, with its default and its allowed values, is on
the [CLI reference](https://andrejorsula.github.io/atune/latest/reference/cli/),
which is generated from the argument parser and so cannot fall behind it.

## Compatibility

Pre-release; the CLI may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
