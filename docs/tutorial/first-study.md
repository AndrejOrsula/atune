# Your first study

Run the Rastrigin example from a clone: Rust needs Cargo; Python needs the
wheel built as shown in [Install](install.md). The study writes no file and
opens no socket.

## The problem

Rastrigin is a multimodal function with a global minimum of 0 at the origin.
This example searches two dimensions for 256 trials. Its runtime depends on
your machine and build profile.

The objective below comes directly from the example; the listing and the full
program stay in sync:

{{ code_block("rastrigin", section="objective") }}

## The study

A study runs an objective over trials, each evaluating one configuration. This
example uses a fixed seed, minimizes the objective, and suggests two values
without declaring the search space separately:

{{ code_block("rastrigin", section="study") }}

Both programs run 256 trials with seed 42 and four workers. Rust sets the
budget on the study; Python passes it to `optimize`. Rust's float range is
inclusive and takes an explicit `Scale`; Python takes `low` and `high`, with
linear scale by default. See [Search spaces](../concepts/search-spaces.md).

## Run it

From the repository root:

```sh
cargo run -p atune --example rastrigin
```

For Python, activate the virtual environment from [Install](install.md), then
run `maturin develop --release -m crates/atune_py/Cargo.toml` and:

```sh
python examples/python/rastrigin.py
```

Both print best trial `#151`, value `1.865055`, and an `atune-parity/1` block.
The seed gives the same trial across runs and worker counts. This random
baseline does not reach the global minimum; change the sampler to search more
efficiently within the same budget. See [samplers and schedulers](../concepts/samplers-and-schedulers.md).

## Reading the result

Rust's `best_trial()?` returns `Option<FrozenTrial>` (`None` if no trial
completed); `single_objective_value()` returns a value only for a
single-objective study. Python's `best_trial` is `FrozenTrial | None`, with
`best.value` and `best.params` holding the result.

## The same answer, in both languages

{{ code_block("rastrigin", section="parity") }}

`cargo dev check-parity` compares the Rust and Python blocks field by field,
including float bits. See the [parity gate](../project/contributing.md#the-parity-gate)
and [Determinism](../concepts/determinism.md).

## What to change next

| Goal | Change |
|---|---|
| Try more configurations | Change `TRIALS` in both examples |
| Use another sampler | Pass one from the [catalog](../reference/catalog.md) |
| Add a parameter | Add a `suggest_*` call |
| Tune a learning rate | Use `Scale::Log` in Rust or `log=True` in Python |
| Keep the study after exit | Set storage; see [Storage](../concepts/storage.md) |
| Stop weak trials early | Add a scheduler; see [Prune and schedule](../howto/prune-and-schedule.md) |

## Where to go next

| If you want to | Go to |
|---|---|
| Tune a noisy workload | **[Tuning an RL agent](tuning-an-rl-agent.md)** |
| Learn the study and trial model | [Studies and trials](../concepts/study-and-trial.md) |
| Understand search spaces | [Search spaces](../concepts/search-spaces.md) |
| Learn seeded repeatability | [Determinism](../concepts/determinism.md) |
| Look up a method | [Python API](../api/python.md), [Rust API](../api/rust.md) |
