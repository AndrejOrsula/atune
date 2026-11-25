# Prune and schedule trials

A scheduler can stop a trial before it finishes by comparing intermediate reports with other trials. The objective must report as it runs, and the study must use a scheduler.

## Report intermediate values

{{ code_block("pruning", section="objective") }}

Report a resource such as epoch, batch, fold, or simulated time. Steps must increase and mean the same thing for every trial. An objective that never reports cannot be pruned.

In Rust, `ctx.report(step, &values)?` propagates the pruned sentinel. In Python, `trial.report(value, step)` raises `atune.Pruned`. The trial ends as pruned, with its last intermediate value recorded as its objective value.

## Attach a scheduler

{{ code_block("pruning", section="study") }}

`AshaPruner::try_new(1, 27, 3)?` uses asynchronous successive halving: at each rung, a trial must rank in the top third of those already there. Other schedulers use different comparisons:

| Scheduler | Decision |
|---|---|
| `MedianPruner` | Compare with the running median at the same step |
| `AshaPruner` | Keep the top fraction at each rung |
| `HyperbandPruner` | Compare within one of several ladder brackets |
| `WilcoxonPruner` | Paired signed-rank test against the incumbent; use independent sub-evaluations, not learning curves |
| `Patient` | Prune only after no improvement for the configured reports |

`Pbt` and `FreezeThaw` fork or revive trials rather than just stopping them; see [Population-based training](population-based-training.md).

## The curve must improve with the resource

A pruned trial's objective value is its last report. Report a metric that improves as resource grows, such as decreasing loss or increasing accuracy. If a cumulative loss or score gets worse over time, early-pruned trials can look better than completed ones and mislead the sampler. For metrics that do not improve naturally, report best-so-far.

## Check what actually happened

{{ code_block("pruning", section="counts") }}

Check the complete/pruned counts. Zero pruned trials usually means no trial reached a rung or reports used different steps. If almost all trials are pruned, use a gentler ladder, `MedianPruner`, or `Patient`. The CLI's [trials command](../reference/cli.md) also shows trial states.

## What this costs you

Pruning can discard the eventual winner if early performance does not predict later performance, for example when a configuration needs warm-up. Each prune also changes the history seen by the sampler. With parallel workers, arrival order affects rung comparisons, so trial-for-trial reproducibility may not hold; see [Determinism](../concepts/determinism.md).

## Next

- [Samplers and schedulers](../concepts/samplers-and-schedulers.md) — how the components interact.
- [Population-based training](population-based-training.md) — fork promising trials.
- [Errors](../reference/errors.md) — `TrialPruned` and `TrialPaused` are sentinels, not failures.
