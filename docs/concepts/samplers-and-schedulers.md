# Samplers and schedulers

A **sampler** proposes parameters before a trial starts. A **scheduler** acts
while it runs, after intermediate reports. A study uses one of each; defaults
are `Random` and `NopScheduler`.

## The sampler

Samplers differ in what they use to choose the next parameters:

| Type | What it uses | Samplers |
|---|---|---|
| Stateless | Study seed, trial number and space | `Random`, `Grid`, `Qmc` |
| History-dependent | Completed and pruned trials on each ask | `Tpe`, `GpEi`, `Carbs` |
| Stateful | Persisted population or bracket state | `Dehb`, `Nsga2`, `Nsga3`, `Cmaes` |

Use `Random` as the simple baseline. `Grid` visits each point of a finite
space once, then stops with a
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

On each eligible report, a scheduler returns one of these decisions:

| Decision | Effect |
|---|---|
| `Continue` | Keep evaluating the trial. |
| `Prune` | Stop it and record a pruned trial. |
| `Pause` | Suspend it with a checkpoint reference for possible resumption. |
| `Fork` | Start a new trial from its parameters and checkpoint; the original continues. |
| `Restart` | Start a child from scratch (`Fresh`, parameters may change) or from its checkpoint (`ShrinkPerturb`, scalar perturbations only); the original continues. |

Choose by how progress should be used:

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

The scheduler's snapshot was taken when the trial started, so it does not
include that trial's own later reports. Schedulers that need those reports
maintain their own bookkeeping.

In a multi-seed fan, reports are captured until every required replicate reaches
the same step. Atune aggregates that step and makes one decision for the whole
trial; it does not prune individual replicates. See
[Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md).

## Determinism, honestly

Stateless samplers over a fixed space produce trial parameters from the seed,
trial number and space alone. History-dependent samplers and real schedulers
depend on completed work: one worker with a fixed seed is reproducible, while
multiple workers are replayable because completion order can change what each
decision sees. Examples using pruning, populations or model-based samplers use
one worker for this reason. See [Determinism](determinism.md).

## Where to go next

| If you want to | Go to |
|---|---|
| Stop losing trials early, as a recipe | [Prune and schedule](../howto/prune-and-schedule.md) |
| Fork the winners mid-run | [Population-based training](../howto/population-based-training.md) |
| Optimise two things at once | [Multi-objective and constraints](../howto/multi-objective-and-constraints.md) |
| Write your own sampler or scheduler | [Extending: sampler](../extending/sampler.md), [scheduler](../extending/scheduler.md) |
| Look one up by name, with its own description | [Catalog: samplers](../reference/catalog.md#samplers), [schedulers](../reference/catalog.md#schedulers) |
| Find the feature flag one of these needs | [Feature reference](../reference/features.md) |
