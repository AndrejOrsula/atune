# Report training metrics from Python

The seam is {{ api("atune.Trial.report") }} and
{{ api("atune.Trial.should_prune") }}. Report a validation or evaluation metric
at comparable resource boundaries. Let `report`'s `atune.Pruned` escape so
`Study.optimize` records the trial and last intermediate value. Close
environments in `finally` so pruning also cleans them up.

Examples use a fixed seed, one CPU worker, small budgets, and no downloads or
display. Each takes an [Optuna snapshot](optuna-interop.md#in-python-an-in-memory-reading-snapshot)
and checks a temporary HTML history plot.

## Install and run

Install the wheel as described in [Install](../tutorial/install.md). Run in a
Linux x86_64 virtual environment with CPython 3.12.16.

```sh
python -m pip install --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r .github/release/python-callback-requirements.txt
python examples/python/lightning_callback.py
python examples/python/sb3_callback.py
python examples/python/cleanrl_loop.py
```

The hash lock selects CPU PyTorch and includes Optuna and Plotly. Requires
glibc 2.28 or newer.

## Lightning validation callback

Reports epoch `val_loss` for a one-layer model trained on 64 synthetic rows;
the callback skips sanity validation. Median compares three learning rates.

{{ code_block("lightning_callback", section="callback", languages=["python"]) }}

## Stable-Baselines3 evaluation callback

PPO runs four trials of at most 512 `CartPole-v1` steps. Every 256 steps, the
callback reports mean reward over two episodes in a separate seeded environment
(100-step episode cap); environments close on completion or pruning.

{{ code_block("sb3_callback", section="callback", languages=["python"]) }}

## CleanRL-style single-file loop

This REINFORCE loop runs three trials of six CartPole episodes. It uses PyTorch
and Gymnasium, not CleanRL. Greedy evaluation uses a separate, consistently
seeded environment; episodes are the resource unit so varying episode lengths
do not change comparison boundaries.

{{ code_block("cleanrl_loop", section="report", languages=["python"]) }}

## Evidence

Linux X64 CI runs the examples with the installed wheel and CPython 3.12 CPU
lock. Optuna adapter and facade tests use CPython 3.10.
