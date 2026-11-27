# Inspect a study

Run these CLI commands while workers are writing or after they finish. They only read the study; `atune top` refreshes without changing it.

--8<-- "examples/cli/inspect_a_study.md"

## The same study, in a DataFrame

In Python, `study.trials_dataframe()` returns `number`, `state`, `value` (or
`values_0`…) and `param_<name>` columns. Numeric columns are NumPy arrays;
states and categorical values are Python lists. Wrap the result in
`pandas.DataFrame(...)` if needed. atune itself does not require pandas.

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
