# Inspect a study

A run is over, or is still going, and you want to know what it found: the best
configuration, every trial behind it, which parameter did the work, and something
to show a colleague. This page does all of that from the shell, against a study
file, with the `atune` binary alone — no server to start, no notebook, no browser
required.

The commands are read-only. Pointing them at a study that four workers are
currently writing to is safe and is the intended use of `atune top`.

The transcript below is a file in
[`examples/cli/`](https://github.com/AndrejOrsula/atune/tree/main/examples/cli)
that the test suite runs, command by command, against the study file committed
beside it — the very study that
[Tune any program](tune-any-program.md#tune-a-program-that-knows-nothing-about-atune)
produces. Its outputs are therefore what the CLI prints today, not what it printed
when the page was written.

--8<-- "examples/cli/inspect_a_study.md"

## Where to go next

| To | Read |
|---|---|
| Look up a flag, a default or an output format | [CLI reference](../reference/cli.md) |
| Understand what a trial's state and number mean | [Study and trial](../concepts/study-and-trial.md) |
| Read the study file yourself, or write your own reader | [Journal format](../reference/journal-format.md) |
| Open the study in Optuna's dashboard | [Optuna interop](optuna-interop.md) |
| Produce a study to inspect in the first place | [Tune any program](tune-any-program.md) |
| Read a study from Rust or Python instead of the shell | [Rust API](../api/rust.md), [Python API](../api/python.md) |
