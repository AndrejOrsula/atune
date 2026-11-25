# Tune any program

Tune a command-line program with the `atune` binary. Use `atune run` to spawn it, or call `atune ask` and `atune tell` from your own script. The program can use any language; it must accept settings through arguments or environment variables and print its result to standard output for the spawned route.

Install the CLI with `cargo install --path crates/atune_cli` from a clone; nothing is published yet. See [Install](../tutorial/install.md).

## Safety and data handling

`atune run` executes the objective directly; it is not a sandbox. Run untrusted objectives with least privilege inside an OS or container sandbox.

Journal (`*.atj`) and SQLite (`*.db`, `*.sqlite`, `*.sqlite3`) data are plaintext. Protect study files, backups, exports, logs, and output from `best`, `trials`, `top`, `report`, `doctor`, and `importance` accordingly.

--8\<-- "examples/cli/tune_a_script.md"

--8\<-- "examples/cli/ask_tell_handshake.md"

## Where to go next

| To | Read |
|---|---|
| Look up flags and output formats | [CLI reference](../reference/cli.md) |
| Write a larger search space | [Search spaces](../concepts/search-spaces.md) and [DSL reference](../reference/space-dsl.md) |
| Resume or distribute a study | [Resume and scale](resume-and-scale.md) |
| Run trials through spacedeck | [Spacedeck executor](spacedeck-executor.md) |
| Stop trials early | [Prune and schedule](prune-and-schedule.md) |
| Inspect results | [Inspect a study](inspect-a-study.md) |
| Review a search space | [Read a doctor report](read-a-doctor-report.md) |
| Understand reproducibility | [Determinism](../concepts/determinism.md) |
