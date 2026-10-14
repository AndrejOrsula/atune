# Report training metrics from Python

**Goal: let atune schedule a training loop owned by another library.**

The seam is {{ api("atune.Trial.report") }} and
{{ api("atune.Trial.should_prune") }}. Report a validation or evaluation metric
at comparable resource boundaries. `report` itself raises `atune.Pruned` when
the scheduler prunes; let it leave the objective so `Study.optimize` records
the trial's state and last intermediate value. Close environments in `finally`
blocks so pruning cleans up too.

These executable examples use a fixed study seed, one worker, CPU execution,
small budgets, and no downloads or display. They demonstrate integration;
they make no learning-quality claim. Each finishes by taking an
[Optuna reading snapshot](optuna-interop.md#in-python-an-in-memory-reading-snapshot)
and serializing a temporary HTML optimization-history plot. The temporary
directory is removed after the file is checked.

## Install and run

Build and install the wheel as described in [Install](../tutorial/install.md).
For the reproducible Linux x86_64, CPython 3.10 example environment:

```sh
python -m pip install --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r .github/release/python-adoption-requirements.txt -r .github/release/python-callback-requirements.txt
python examples/python/lightning_callback.py
python examples/python/sb3_callback.py
python examples/python/cleanrl_loop.py
```

The callback lock selects `torch==2.7.1+cpu` from the PyTorch CPU index, with
hashes for torch and every transitive dependency. It targets the private
self-hosted Linux/X64 runner (glibc 2.28 or newer), not the wheel's full
platform matrix. Other environments may install Lightning, Stable-Baselines3,
Gymnasium, CPU PyTorch, and `atune[optuna]` with Plotly independently.

## Lightning validation callback

A one-layer regression model trains for three epochs on 64 synthetic rows.
The callback ignores sanity validation and reports epoch-level `val_loss`.
Three learning rates are tried, with the Median scheduler comparing losses.

{{ code_block("lightning_callback", section="callback", languages=["python"]) }}

## Stable-Baselines3 evaluation callback

PPO trains on `CartPole-v1` for at most 512 steps per trial, four trials total.
Every 256 training steps, the callback evaluates two episodes on a separate
seeded environment and reports mean reward. Environments cap episodes at 100
steps and close on completion or pruning.

{{ code_block("sb3_callback", section="callback", languages=["python"]) }}

## CleanRL-style single-file loop

A small REINFORCE loop trains six short CartPole episodes per trial, three
trials total. This example needs PyTorch and Gymnasium, without importing
CleanRL. Greedy evaluation uses a separate environment with the same seed
at each boundary. Reports use episodes as their resource unit so the scheduler
compares the same progress boundary despite varying episode lengths.

{{ code_block("cleanrl_loop", section="report", languages=["python"]) }}

## Evidence

The Rust workflow's installed-wheel adoption gate requires Optuna 5.0.0 and
CPU torch, runs the adapter tests, and executes all three files end to end.
The documentation workflow's Python example gate discovers and runs them too.
Both environments use the committed hash locks. No GPU execution, hosted CI
run, or public deployment is implied by a local pass.
