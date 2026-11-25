# The reinforcement-learning evidence

Published RL-tuning findings motivate atune's design; they do not establish its
quality. See [Benchmarks](benchmarks.md) for measurements and [Prior art](prior-art.md)
for capability citations.

## Why RL is a different problem

RL tuning has noisy, costly evaluations, settings that may change during
training, and ordinary divergence or NaN outcomes. One score per configuration
can therefore mislead search.

## What the literature establishes

Eimer, Lindauer and Raileanu, *Hyperparameters in Reinforcement Learning and
How To Tune Them* (ICML 2023), report 64-run DEHB beating an 810-run grid,
support multi-fidelity and population methods under RL noise, and find seed
overfitting. The latter motivates separate tuning seeds and held-out evaluation
([multi-seed protocol](../howto/multi-seed-rl-protocol.md)). Agarwal et al.'s
*rliable* recommends IQM over fragile point estimates; with at most three
seeds, atune's IQM trims nothing and equals the mean.

Population-based training (Jaderberg et al., 2017) and PB2 (Parker-Holder et
al., NeurIPS 2020) adapt settings during runs; FIRE-PBT (Dalibard & Jaderberg,
2021) warns of greedy exploitation. Successive halving (Li et al., 2020) and
BOHB (Falkner et al., 2018) establish multi-fidelity search, though noisy RL
curves make early stopping error-prone. These findings motivate [scheduling
and noise-aware pruning](../howto/prune-and-schedule.md).

ARLBench ([arXiv:2409.18827](https://arxiv.org/abs/2409.18827)) finds a few
hyperparameters carry much of the variance, supporting importance analysis.
ULTHO ([arXiv:2503.06101](https://arxiv.org/abs/2503.06101)) adapts parameters
within a run, where low-cost decisions matter. DyHPO (2022) and ifBO (ICML
2024) resume paused trials when predicted curves improve; pause/resume enables
that method class. atune's {{ api("atune::OnlineTuner") }} is the decision
seam for low-cost in-run adaptation.

## One number, and what it is not

!!! note "Illustrative, and not reproducible from this repository"
    A cheap soft actor-critic CartPole recipe returned mean scores of roughly
    **183, 86 and 119** on seeds 0, 1 and 2 at a fixed budget, with identical
    code and configuration.

    An internal harness drove an external RL implementation; this cannot be
    reproduced here. It illustrates seed-effect size, not atune quality or a
    comparison. Comparative numbers and commands are on [Benchmarks](benchmarks.md).

Comparing configurations on one seed each at that budget compares noise; this
is the multi-seed protocol's rationale.

## What has *not* been measured here

This repository publishes no reproducible RL benchmark; current measurements
cover synthetic single-objective problems ([Benchmarks](benchmarks.md)). Cited
work supports methods, not atune's implementation. The runnable protocol shows
the machinery; it does not re-measure seed overfitting.

## Where to go next

| If you want to | Go to |
|---|---|
| The protocol as a lesson, on a runnable example | [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md) |
| The protocol as a recipe | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
| Schedules rather than constants | [Population-based training](../howto/population-based-training.md) |
| Pruning that survives noise | [Prune and schedule](../howto/prune-and-schedule.md) |
| What ships, and behind which feature | [Catalog](../reference/catalog.md) |
| Measurements with reproduction commands | [Benchmarks](benchmarks.md) |
