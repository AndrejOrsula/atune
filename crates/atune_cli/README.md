# `atune_cli`

The `atune` command-line tool tunes programs that accept flags or environment
variables and print an objective value.

## What this crate is

The [`atune`](https://crates.io/crates/atune) facade CLI. Local workers share a
journal head and its immutable `.d` records. Read commands open studies
read-only; they accept journal, SQLite, and `atune://host:port` storage.
`import` and `serve` accept `:memory:`, journal, or SQLite storage specs.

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

Exit code 0 completes a trial using its last non-empty stdout line (a number or
JSON `value`/`values`); the configured prune code (default `42`) prunes it, and
other nonzero codes fail it. `--seed`, `--sampler`, `--retry`, `--timeout`,
`--maximize`, and multi-seed flags configure core policies. Open ranges such as
`uniform(0, 10, open=up, limit=..=200)` can grow during a run.

On Unix, `--timeout` kills the child's process group. Elsewhere it kills only
the direct child; a surviving descendant that inherited stdout or stderr can
keep the run waiting while the CLI joins its pipe reader.

## Subcommands

Thirteen subcommands:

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

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
