# Your first study

Run the Rust or Python example from a source checkout. Rust needs Cargo; Python
needs the wheel from [Install](install.md). To tune another program, use the
[CLI guide](../howto/tune-any-program.md). This study writes no file or opens a
socket.

## The problem

Rastrigin has many local minima and a global minimum of 0 at the origin. The
study searches two dimensions for 256 trials.

{{ code_block("rastrigin", section="objective") }}

## The study

The study minimizes the objective with a fixed seed. Its two parameters are
suggested in the objective, without a separate search-space declaration:

{{ code_block("rastrigin", section="study") }}

Both examples run 256 trials with seed 42 and four workers. Rust sets the
budget and inclusive float bounds with an explicit `Scale`; Python passes the
budget to `optimize` and uses `low` and `high`, which are linear by default. See
[Search spaces](../concepts/search-spaces.md).

## Run it

From the repository root:

```sh
cargo run -p atune --example rastrigin
```

For Python, activate the environment from [Install](install.md), build with
`maturin develop --release -m crates/atune_py/Cargo.toml`, then run:

```sh
python examples/python/rastrigin.py
```

Both print best trial `#151`, value `1.865055`, and an `atune-parity/1` block.
This seed gives the same result at any worker count, though the random search
misses the global minimum. Compare another sampler at the same budget in
[Samplers and schedulers](../concepts/samplers-and-schedulers.md).

## Reading the result

Rust's `best_trial()?` returns `Option<FrozenTrial>` (`None` if no trial
completed); `single_objective_value()` returns a value only for a
single-objective study. Python's `best_trial` is `FrozenTrial | None`, with
`best.value` and `best.params` holding the result.

<a id="the-same-answer-in-both-languages"></a>

## Compare the Rust and Python output

{{ code_block("rastrigin", section="parity") }}

`cargo dev check-parity` compares the Rust and Python blocks field by field,
including float bits. See the
[parity check details](../project/contributing.md#the-parity-gate) and
[Determinism](../concepts/determinism.md).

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

Try [tuning an RL agent](tuning-an-rl-agent.md), read about [studies and trials](../concepts/study-and-trial.md),
or look up a method in the [Python](../api/python.md) or [Rust](../api/rust.md) reference.
