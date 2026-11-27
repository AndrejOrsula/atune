# Report training metrics from Python

Report validation or evaluation metrics at comparable resource boundaries
with {{ api("atune.Trial.report") }} and
{{ api("atune.Trial.should_prune") }}. Let `report`'s `atune.Pruned` escape so
`Study.optimize` records the trial and last intermediate value. Close
environments in `finally`, including when pruning interrupts a trial.

Examples use fixed seeds, one CPU worker, small budgets, no downloads, and no
display. Each checks a temporary HTML history plot through an
[Optuna snapshot](optuna-interop.md#in-python-an-in-memory-reading-snapshot).

## Install and run

Install the wheel as described in [Install](../tutorial/install.md) in a Linux
x86_64 virtual environment with CPython 3.12.16. From the repository root, run:

```sh
python -m pip install --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r .github/release/python-callback-requirements.txt
python examples/python/lightning_callback.py
python examples/python/sb3_callback.py
python examples/python/cleanrl_loop.py
```

The lock selects CPU PyTorch, Optuna, and Plotly. Requires glibc 2.28 or newer.

## Lightning validation callback

Reports epoch `val_loss` for a one-layer model trained on 64 synthetic rows.
The callback skips sanity validation. Median compares three learning rates.

{{ code_block("lightning_callback", section="callback", languages=["python"]) }}

## Stable-Baselines3 evaluation callback

PPO runs four trials of at most 512 `CartPole-v1` steps. Every 256 steps, the
callback reports mean reward over two episodes in a separate seeded
environment (100-step episode cap). Environments close on completion or prune.

{{ code_block("sb3_callback", section="callback", languages=["python"]) }}

## CleanRL-style single-file loop

This standalone REINFORCE loop runs three trials of six CartPole episodes and
uses only PyTorch and Gymnasium for training. Greedy evaluation uses a separate
seeded environment. Episodes are the resource unit, so varying episode lengths
do not change comparison boundaries.

{{ code_block("cleanrl_loop", section="report", languages=["python"]) }}

<a id="evidence"></a>
