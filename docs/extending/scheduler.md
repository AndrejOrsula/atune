# Write a scheduler

A scheduler handles intermediate reports. Pruners only continue or prune;
`Pbt` and `FreezeThaw` can fork or revive trials.

## The four decisions

| Decision | What the study loop does | Stops the trial |
|---|---|---|
| `Continue` | The trial runs on. | no |
| `Prune` | The trial stops now and is recorded as **pruned**, keeping its last intermediate value as its objective value. | yes |
| `Pause` | The trial transitions to a resumable, non-terminal `Paused` state that keeps its checkpoint reference. It may be woken later. | yes |
| `Fork` | A **new** trial is created from the named parent's parameters and checkpoint, with a mutation applied. The trial that reported is *not* stopped. | no |

`Fork` mutations are restricted to scalars so the parent's checkpoint remains
loadable. `Pause` is non-terminal and does not call the end hook; implement
`resume_candidates` to wake paused trials when a work slot opens.

## What the trait asks for

Nine methods, of which **one** is required:

| Method | Required | What it does |
|---|---|---|
| `on_report` | yes | The decision. Receives the study view, the reporting trial, the `step`, and **a slice** of values — pruning is multi-objective-aware from the start, and a scheduler is entitled to look at every objective. |
| `on_trial_end` | no | Returns commands when a trial reaches a terminal state. Update rung tables or promote paused trials here. |
| `resume_candidates` | no | Paused trials to wake, in priority order, when a work slot opens. Called before fresh work is created. |
| `state` | no | Persistable typed, versioned state, or `None`. |
| `restore_state` | no | Called once, before any decision, when a study is created or resumed. |
| `scripted_capability` | no | Actions supported by scripted `ask`/`tell`. The default declines them. |
| `fan_report_mode` | no | How multi-seed fans report to `on_report`. The default rejects a fan before trial creation. |
| `population_report_mode` | no | Whether shared report batches from population members are accepted. The default rejects them. |
| `on_population_report` | no | Decides a population batch from one shared study snapshot; the default returns `Unsupported`. |

`step` uses the study's declared resource unit.

`on_report` runs inside the objective on every worker:

- **It must be cheap.** Every report pays for it.
- **It must not go back to storage** beyond the view it was handed.
- **An error is not a trial failure.** The loop reads an error from a scheduler as
  "no decision" and lets the trial continue. Return
  [`Error::Scheduler`](../reference/errors.md#errorscheduler) rather than
  panicking, and never rely on an error to stop a trial.

## What you can and cannot see

The study snapshot predates the reporting trial. Store needed report history
with interior mutability, as `Patient`, `WilcoxonPruner`, and `FreezeThaw` do.

For multi-seed fans, per-replicate reports are captured. Equal step sets and
arities are checked before `on_report` receives one aggregate per step; its
decision applies to the whole trial. Opt in with
`fan_report_mode() == FanReportMode::AlignedAggregate`; the default rejects a
fan before trial creation. When the trial ends, `on_trial_end` receives it with
its per-seed fan filled in — but the *other* trials reachable through the study
view carry an empty fan, deliberately. A comparison against an incumbent's fan
therefore remains caller-side.

## Registering it

Pass an `Arc<dyn Scheduler>` to the builder:

{{ code_block("pbt", section="study", languages=["rust"]) }}

The example uses fork-capable `Pbt`. Implement schedulers in Rust. Python can
use Rust-built scheduler handles.

## If you keep state

Return state that cannot be recomputed from history as a typed, versioned blob
from `state`. Restore it in `restore_state`. The framework stores it under the
study's scheduler scope and returns it on resume.

Not everything needs it. Every built-in pruner is *stateless by recomputation* — it
rebuilds what it needs from the study view — and so persists nothing, which is why
the default implementations of both methods are inert. `Pbt` keeps no scheduler
state either: the fork tree in storage **is** the record. `FreezeThaw` is the one
built-in that does persist, because the partial learning curves it fits cannot be
recovered from the view. Reach for a blob when a decision genuinely cannot be
recomputed from history, not by reflex.

## Determinism, honestly

History-dependent decisions depend on completion order under parallelism. Such a
study is **replayable** from its recorded history, but its seed does not
pre-determine results. With one worker and a fixed seed it is reproducible. State
your scheduler's guarantee; [Determinism](../concepts/determinism.md) defines
these terms.

## One trap that is not yours to fix

A pruned trial's objective value is **its last intermediate report**. If the
metric worsens as resources grow, pruned trials can outscore completed trials
and steer a history-dependent sampler away from good configurations.

[Prune and schedule](../howto/prune-and-schedule.md) explains the objective-side
fix and the measurement behind it.

## Where to go next

| If you want to | Go to |
|---|---|
| See fork and revive in a real study | [Population-based training](../howto/population-based-training.md) |
| Understand how samplers and schedulers relate | [Samplers and schedulers](../concepts/samplers-and-schedulers.md) |
| Choose a trial's parameters instead | [Write a sampler](sampler.md) |
| Ship it as a crate someone can depend on | [Publish a plugin crate](publishing-a-plugin-crate.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
