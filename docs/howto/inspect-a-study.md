# Inspect a study

Use the CLI to read a study file while a run is active or after it ends. The commands below are read-only, including `atune top` while workers write to the same study.

--8\<-- "examples/cli/inspect_a_study.md"

## The same study, in a DataFrame

In Python, `study.trials_dataframe()` returns a dict of columns (`number`, `state`, `value` or `values_0`…, and `param_<name>`). Numeric columns are NumPy arrays; states and categorical values are Python lists. Convert it with `pandas.DataFrame(study.trials_dataframe())` if needed; atune does not depend on pandas.

For details not represented by columns, inspect each `FrozenTrial` in `study.trials`. Use `study.get_trials(states=["complete"])` to filter by state.

## Where to go next

| To | Read |
|---|---|
| Look up CLI flags and output formats | [CLI reference](../reference/cli.md) |
| Understand trial states and numbers | [Study and trial](../concepts/study-and-trial.md) |
| Read the journal format | [Journal format](../reference/journal-format.md) |
| Use Optuna's dashboard | [Optuna interop](optuna-interop.md) |
| Review the search space | [Read a doctor report](read-a-doctor-report.md) |
| Produce a study | [Tune any program](tune-any-program.md) |
| Read through an API | [Rust API](../api/rust.md), [Python API](../api/python.md) |
