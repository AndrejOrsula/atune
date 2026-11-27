# Tune any program

Use `atune run` with a program that accepts arguments or environment variables and prints its objective to stdout. To drive trials yourself, use `atune ask` and `atune tell`.

Install the CLI with `cargo install --path crates/atune_cli` from a clone; nothing is published yet. See [Install](../tutorial/install.md).

## Safety and data handling

`atune run` runs the objective with the current user's permissions; it does not sandbox it. Run untrusted programs with least privilege inside an OS or container sandbox.

Journal (`*.atj`) and SQLite (`*.db`, `*.sqlite`, `*.sqlite3`) files are plaintext. Protect them, backups, exports, and logs or output from `best`, `trials`, `top`, `report`, `doctor`, and `importance`.

--8<-- "examples/cli/tune_a_script.md"

--8<-- "examples/cli/ask_tell_handshake.md"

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
