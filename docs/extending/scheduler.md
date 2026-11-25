# Write a scheduler

A scheduler decides what happens when a running trial reports an intermediate
result. It can prune, pause, or fork as well as continue; a pruner is a scheduler
that only continues or prunes. `Pbt` and `FreezeThaw` use the same trait to fork
and revive trials.

## The four decisions

| Decision | What the study loop does | Stops the trial |
|---|---|---|
| `Continue` | Nothing. The trial runs on. | no |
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
| `on_trial_end` | no | Called when a trial reaches a terminal state; returns commands. Where rung tables are updated and where a promotion decides to wake a paused trial. |
| `resume_candidates` | no | Paused trials worth waking on a **freed work slot**, in priority order. Consulted before the loop creates fresh work. |
| `state` | no | Persistable state as a typed, versioned blob, or `None`. |
| `restore_state` | no | Called once, before any decision, when a study is created or resumed. |
| `scripted_capability` | no | What the scripted `ask`/`tell` path may do with this scheduler; the default declines it. |
| `fan_report_mode` | no | How multi-seed fans report to `on_report`; the default rejects a fan before trial creation (see below). |
| `population_report_mode` | no | Whether the scheduler accepts one shared report batch from population members; the default rejects it. |
| `on_population_report` | no | Decides a population batch from one shared study snapshot; the default returns `Unsupported`. |

`step` uses the study's declared resource unit.

`on_report` runs in the objective's inner loop, on every worker:

- **It must be cheap.** Every report pays for it.
- **It must not go back to storage** beyond the view it was handed.
- **An error is not a trial failure.** The loop reads an error from a scheduler as
  "no decision" and lets the trial continue. Return
  [`Error::Scheduler`](../reference/errors.md#errorscheduler) rather than
  panicking, and never rely on an error to stop a trial.

## What you can and cannot see

The study snapshot predates the reporting trial. Keep any reporting-trial history
you need (as `Patient`, `WilcoxonPruner`, and `FreezeThaw` do), using interior
mutability because the trait methods take `&self`.

For multi-seed fans, per-replicate reports are captured. Equal step sets and
arities are checked before `on_report` receives one aggregate per step; its
decision applies to the whole trial. Opt in with
`fan_report_mode() == FanReportMode::AlignedAggregate`; the default rejects a
fan before trial creation. When the trial ends, `on_trial_end` receives it with
its per-seed fan filled in — but the *other* trials reachable through the study
view carry an empty fan, deliberately. A comparison against an incumbent's fan
therefore remains caller-side.

## Registering it

The builder takes an `Arc<dyn Scheduler>`:

{{ code_block("pbt", section="study", languages=["rust"]) }}

That block is `Pbt`, a fork-capable scheduler, shown Rust-only for the same reason
[Write a sampler](sampler.md) is: the Python bindings hand out scheduler
*handles* built in Rust, so the trait is implemented in Rust and then used from
either language.

## If you keep state

Rung tables, populations, promotion ladders: return them from `state` as a typed,
versioned blob and take them back in `restore_state`. The framework stores it
under the study's scheduler scope and hands it back on resume, so a study
continues where the previous handle left off instead of restarting its
bookkeeping.

Not everything needs it. Every built-in pruner is *stateless by recomputation* — it
rebuilds what it needs from the study view — and so persists nothing, which is why
the default implementations of both methods are inert. `Pbt` keeps no scheduler
state either: the fork tree in storage **is** the record. `FreezeThaw` is the one
built-in that does persist, because the partial learning curves it fits cannot be
recovered from the view. Reach for a blob when a decision genuinely cannot be
recomputed from history, not by reflex.

## Determinism, honestly

History-dependent decisions depend on completion order under parallelism. Such a
study is **replayable** from its recorded history, not **pre-determined** from its
seed. With one worker and a fixed seed it is reproducible.

Say which of those your scheduler offers, in its own documentation. Every built-in
does, and [Determinism](../concepts/determinism.md) is the contract those words
refer to.

## One trap that is not yours to fix

A pruned trial's objective value is **its last intermediate report**. If a study's
reported metric gets worse as the resource grows, the trials your scheduler
stopped early will beat the ones that ran to completion, and any sampler learning
from that history is steered away from the good region.

[Prune and schedule](../howto/prune-and-schedule.md) explains the objective-side
fix and the measurement behind it.

## Where to go next

| If you want to | Go to |
|---|---|
| See the seam from the user's side | [Prune and schedule](../howto/prune-and-schedule.md) |
| See fork and revive in a real study | [Population-based training](../howto/population-based-training.md) |
| Understand how the two seams relate | [Samplers and schedulers](../concepts/samplers-and-schedulers.md) |
| Choose a trial's parameters instead | [Write a sampler](sampler.md) |
| Ship it as a crate someone can depend on | [Publish a plugin crate](publishing-a-plugin-crate.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
