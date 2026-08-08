# Tune any program

You have a program. It takes settings, it produces a number you would like to be
smaller (or larger), and it was written without a thought for hyperparameter
search. This page tunes it from the shell, twice over: once with atune spawning
the program, and once with your own script staying in charge and asking atune for
the values.

Nothing here needs a Rust or Python integration, and the program's language does
not matter. What it does need is the `atune` binary — `cargo install atune_cli`
builds it, or see [Install](../tutorial/install.md) for working from a clone — and
a program that follows two conventions: it takes its settings from its command
line or its environment, and it prints its result on standard output.

Everything below is a transcript of commands that really ran, in the order shown.
The two sections are files in
[`examples/cli/`](https://github.com/AndrejOrsula/atune/tree/main/examples/cli)
that the test suite executes, comparing each command's real output against what
you are reading; the script being tuned is included from that same directory. If
the CLI's output stopped matching this page, the build would fail rather than the
page going quietly stale.

--8\<-- "examples/cli/tune_a_script.md"

--8\<-- "examples/cli/ask_tell_handshake.md"

## Where to go next

| To | Read |
|---|---|
| Look up a flag, a default or an exit code | [CLI reference](../reference/cli.md) |
| Write a search space that is more than two float ranges | [Search spaces](../concepts/search-spaces.md), and the [DSL reference](../reference/space-dsl.md) for the grammar |
| Add trials to yesterday's study, or spread them over machines | [Resume and scale](resume-and-scale.md) |
| Stop a hopeless trial early instead of running it to the end | [Prune and schedule](prune-and-schedule.md) |
| Read the study once the run is over | [Inspect a study](inspect-a-study.md) |
| Understand exactly what "same seed, same answer" promises | [Determinism](../concepts/determinism.md) |
