# `atune_cli`

Builds `atune`, which tunes programs through flags or environment variables
and reads their objective value from stdout.

## What this crate is

Workers share a journal. `best`, `trials`, `top`, `report`, `importance`,
`doctor`, `export`, and `recipe` read journal, SQLite, or
`atune://host:port` storage without creating or locking journals. `import` and
`serve` also accept `:memory:`.

In the scripted example, `ask` prints `lr` and starts a trial. Set `score` to
its objective value before calling `tell`.

```console
# Tune a program through its flags: 30 trials, 2 at a time, TPE.
# {x} is replaced as one argument, never as shell text.
$ atune run --study s.atj --trials 30 --parallel 2 \
        --param x='uniform(0,1)' -- ./train --x={x}

$ atune best   --study s.atj          # the best trial (value + params)
$ atune trials --study s.atj --format json

# Or drive trials from a script:
$ lr=$(atune ask --study s.atj lr 'loguniform(1e-4,1e-1)')
$ atune tell --study s.atj "$score"
```

Exit code 0 completes a trial using the last non-empty stdout line: a number
or JSON `value`/`values`. `--prune-exit-code` sets the pruning code (default
42); other nonzero codes fail. Use `--seed`, `--sampler`, `--retry`,
`--timeout`, `--maximize`, and multi-seed flags to configure policies. Open
ranges such as `uniform(0, 10, open=up, limit=..=200)` can grow during a run.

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
| `doctor` | report budget-wasting findings; JSON output and exit code `3` support CI |
| `export` | export to an Optuna journal or RDB-SQLite (for optuna-dashboard) |
| `import` | import an Optuna journal into a backend that supports atomic imports |
| `recipe` | export a population-trained trial's root-to-leaf schedule as JSON |
| `serve` | expose a study to remote workers over the network |

See the [CLI reference](https://andrejorsula.github.io/atune/latest/reference/cli/)
for flags, defaults, and allowed values.

## Compatibility

Pre-release; the CLI may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
