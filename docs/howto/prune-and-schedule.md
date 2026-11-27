# Prune and schedule trials

Schedulers compare intermediate reports across trials and can stop trials
early. The objective must report while it runs.

## Report intermediate values

{{ code_block("pruning", section="objective") }}

Report increasing steps for the same resource (epoch, batch, fold, or
simulated time) in every trial. Pruning cannot compare an objective that never
reports.

In Rust, `ctx.report(step, &values)?` propagates the pruned sentinel. In Python,
`trial.report(value, step)` raises `atune.Pruned`. The trial ends as pruned.
Its last intermediate value becomes its objective value.

## Attach a scheduler

{{ code_block("pruning", section="study") }}

`AshaPruner::try_new(1, 27, 3)?` uses asynchronous successive halving: at each
rung, a trial must rank in the top third of trials already there. Other
schedulers compare as follows:

| Scheduler | Decision |
|---|---|
| `MedianPruner` | Compare with the running median at the same step |
| `AshaPruner` | Keep the top fraction at each rung |
| `HyperbandPruner` | Compare within one of several ladder brackets |
| `WilcoxonPruner` | Paired signed-rank test against the incumbent. Use independent sub-evaluations, not learning curves. |
| `Patient` | Prune only after no improvement for the configured reports |

`Pbt` and `FreezeThaw` fork or revive trials instead of stopping them. See
[Population-based training](population-based-training.md).

## The curve must improve with the resource

A pruned trial's objective is its last report. Report a metric that improves
with resource, such as decreasing loss or increasing accuracy. If loss or
score worsens over time, pruned trials can look better than completed ones and
mislead the sampler. Report best-so-far when the metric does not improve
naturally.

## Check what actually happened

{{ code_block("pruning", section="counts") }}

Check complete and pruned counts. Zero pruned trials usually means no trial
reached a rung or reports used different steps. If most trials are pruned, use
a gentler ladder, `MedianPruner`, or `Patient`. Inspect states with the CLI's
[trials command](../reference/cli.md).

## What this costs you

Pruning can discard the winner when early performance does not predict later
performance, such as when a configuration needs warm-up. Each prune changes
the sampler's history. With parallel workers, arrival order affects rung
comparisons, so trial-for-trial reproducibility may not hold. See
[Determinism](../concepts/determinism.md).

## Next

- [Samplers and schedulers](../concepts/samplers-and-schedulers.md): component interactions.
- [Population-based training](population-based-training.md): fork promising trials.
- [Errors](../reference/errors.md): `TrialPruned` and `TrialPaused` are sentinels, not failures.
