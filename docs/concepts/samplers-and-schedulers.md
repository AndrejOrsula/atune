# Samplers and schedulers

A **sampler** proposes parameters before a trial. A **scheduler** acts on
intermediate reports. Studies use one of each; defaults are `Random` and
`NopScheduler`.

## The sampler

Samplers use different information to choose parameters:

| Type | What it uses | Samplers |
|---|---|---|
| Stateless | Study seed, trial number and space | `Random`, `Grid`, `Qmc` |
| History-dependent | Completed and pruned trials on each ask | `Tpe`, `GpEi`, `Carbs` |
| Stateful | Persisted population or bracket state | `Dehb`, `Nsga2`, `Nsga3`, `Cmaes` |

Use `Random` as a baseline. `Grid` visits each point in a finite space once,
then stops with a
[space-exhausted error](../reference/errors.md#errorspaceexhausted). `Qmc`
chooses its *n*th Sobol point deterministically from *n* and its scramble seed;
the sequence is designed for low-discrepancy coverage. Find descriptions and
feature requirements in the [sampler catalogue](../reference/catalog.md#samplers).

Open spaces reject `Grid`, `Cmaes`, `Dehb`, `Nsga2` and `Nsga3`: they enumerate
a fixed space or model a fixed box. `Random`, `Qmc`, `Tpe`, `GpEi` and `Carbs`
can sample the changing bounds. Open growth is single-objective, so every
multi-objective study rejects it. An opt-in helper can recommend a sampler from
the space, budget and objective directions; it does not change the `Random`
default.

## The scheduler

On eligible reports, schedulers return one of these decisions:

| Decision | Effect |
|---|---|
| `Continue` | Keep evaluating the trial. |
| `Prune` | Stop it and record a pruned trial. |
| `Pause` | Suspend it with a checkpoint reference for possible resumption. |
| `Fork` | Start a new trial from its parameters and checkpoint; the original continues. |
| `Restart` | Start a child from scratch (`Fresh`, parameters may change) or from its checkpoint (`ShrinkPerturb`, scalar perturbations only); the original continues. |

Choose a scheduler by how you want to use progress:

| Family | Schedulers | Use when |
|---|---|---|
| Comparative stopping | `MedianPruner`, `AshaPruner`, `HyperbandPruner` | Trials can be compared at the same step. Median pruning needs no rung ladder; ASHA and Hyperband use rungs and a reduction factor. |
| Paired statistical stopping | `WilcoxonPruner` | Reports are independent paired results, such as seeds or folds. Do not use it on successive points of one learning curve. |
| Population search | `Pbt`, `Pb2` | Reallocate budget by forking better trials' parameters and checkpoint; use enough trials to form a meaningful population. |
| Curve extrapolation | `FreezeThaw` | Pause curves with weak predicted asymptotes and resume promising ones later. |
| No intervention or decorator | `NopScheduler`, `Patient` | `NopScheduler` never intervenes. `Patient` wraps another scheduler and delays pruning until a trial has gone *n* reports without improving. |

See the [scheduler catalogue](../reference/catalog.md#schedulers) and
[feature reference](../reference/features.md) for descriptions and feature
requirements.

## What a scheduler can and cannot see

The scheduler's snapshot is taken when the trial starts, before its later
reports. Schedulers that need those reports keep their own bookkeeping.

In a multi-seed fan, reports are captured until every required replicate reaches
the same step. Atune aggregates that step and makes one decision for the whole
trial; it does not prune individual replicates. See
[Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md).

<a id="determinism-honestly"></a>

## Parallel execution and determinism

See [Determinism](determinism.md) for sampler and worker-count guarantees.

## Where to go next

[Pruning](../howto/prune-and-schedule.md) · [Population-based training](../howto/population-based-training.md) ·
[Multi-objective optimization](../howto/multi-objective-and-constraints.md).
Implement a [sampler](../extending/sampler.md) or [scheduler](../extending/scheduler.md) to add an algorithm.
