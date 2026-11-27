# The reinforcement-learning evidence

Published RL-tuning findings inform atune's design. See
[Benchmarks](benchmarks.md) for measurements and [Prior art](prior-art.md) for
capability citations.

## Why RL is a different problem

RL evaluations are noisy and costly. Settings can change during training, and
divergence or NaNs are common. One score per configuration can mislead search.

## What the literature establishes

Eimer, Lindauer and Raileanu, *Hyperparameters in Reinforcement Learning and
How To Tune Them* (ICML 2023), report 64-run DEHB beating an 810-run grid,
support multi-fidelity and population methods under RL noise, and find seed
overfitting. This motivates separate tuning seeds and held-out evaluation
([multi-seed protocol](../howto/multi-seed-rl-protocol.md)). Agarwal et al.'s
*rliable* recommends IQM over fragile point estimates. With at most three
seeds, atune's IQM trims nothing and equals the mean.

Population-based training (Jaderberg et al., 2017) and PB2 (Parker-Holder et
al., NeurIPS 2020) adapt settings during runs. FIRE-PBT (Dalibard & Jaderberg,
2021) warns against greedy exploitation. Successive halving (Li et al., 2020)
and BOHB (Falkner et al., 2018) establish multi-fidelity search, though noisy
RL curves make early stopping error-prone. See [scheduling and noise-aware
pruning](../howto/prune-and-schedule.md).

ARLBench ([arXiv:2409.18827](https://arxiv.org/abs/2409.18827)) finds a few
hyperparameters carry much of the variance, supporting importance analysis.
ULTHO ([arXiv:2503.06101](https://arxiv.org/abs/2503.06101)) adapts parameters
within a run, where low-cost decisions matter. DyHPO (2022) and ifBO (ICML
2024) resume paused trials when predicted curves improve. atune's
{{ api("atune::OnlineTuner") }} supports low-cost in-run adaptation.

<a id="one-number-and-what-it-is-not"></a>

## What has *not* been measured here

This repository has no reproducible RL benchmark. Current measurements cover
synthetic single-objective problems ([Benchmarks](benchmarks.md)). Cited work
supports the methods but does not evaluate atune's implementation. The runnable
protocol demonstrates the machinery without measuring seed overfitting.

## Where to go next

| If you want to | Go to |
|---|---|
| The protocol as a lesson, on a runnable example | [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md) |
| The protocol as a recipe | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
| Schedules rather than constants | [Population-based training](../howto/population-based-training.md) |
| Pruning that survives noise | [Prune and schedule](../howto/prune-and-schedule.md) |
| What ships, and behind which feature | [Catalog](../reference/catalog.md) |
| Measurements with reproduction commands | [Benchmarks](benchmarks.md) |
