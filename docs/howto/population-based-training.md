# Run population-based training

**Goal: let good configurations copy themselves mid-run, instead of running every
configuration to completion in isolation.**

Ordinary tuning treats a trial as atomic: pick a configuration, run it, score it,
pick the next. Population-based training breaks that. Trials run concurrently as a
*population*; periodically each is ranked against the others, and an
underperformer **exploits** a winner — copying its hyperparameters *and its
checkpoint* — then **explores** by perturbing what it copied.

The consequence worth understanding before you use it: the answer PBT gives you is
usually a fork of a fork, and the hyperparameters that produced it were never a
single fixed configuration. They are a *schedule*, discovered while training.

## Attach the scheduler

{{ code_block("pbt", section="study") }}

`Pbt::new(interval)` ranks the population every `interval` resource units. The
rest are Jaderberg's defaults: the bottom fifth exploits a random member of the
top fifth, and perturbation multiplies a copied scalar by 0.8 or 1.2.

Nothing else about the study changes. PBT is a `Scheduler`, so it attaches exactly
where a pruner would — the difference is what it may return. A pruner can say
*stop*; PBT can also say *fork*, and the study loop then materialises a new trial
whose parameters and checkpoint come from another one.

## The objective has to be resumable

This is the requirement that makes PBT different to configure. The scheduler
forks with or without a checkpoint, so nothing enforces it. Exploit copies a trial's **state**, not just its numbers. If your
objective cannot start from another trial's checkpoint, exploiting a winner gives
you its learning rate and none of its progress: the child starts cold and spends
its budget relearning what the winner already knew.

So an objective under PBT does three things a plain objective does not:

{{ code_block("pbt", section="objective") }}

It looks for an inherited checkpoint and warm-starts from it; it reports at
intervals, so the scheduler has something to rank; and it writes a checkpoint the
next generation can inherit. In a real trainer that reference is a path to model
weights. In the example it is deliberately small enough to read, so the mechanism
is visible rather than buried in a framework.

## Read the genealogy

A flat list of trials is the wrong shape for a PBT study — it hides the only
structure that matters. `study.lineage()` rebuilds the tree from storage: who
forked from whom, and — on the Rust side — with which perturbation; the Python
view carries each node's parent, fork flag and value.

PBT persists no scheduler state of its own. The tree **is** the record, which is
also why a PBT study resumes correctly: reopen the storage and the population's
history is all there.

## Make the population actually pay

Two ways a PBT study can run, report success, and demonstrate nothing.

**The segment must be short enough that a warm start still matters.** If every
trial reaches its floor before the first ranking, exploiting a winner inherits a
finished job, and a fork becomes indistinguishable from a fresh trial with the
same parameters. Measured on the example above: at eight steps with decay 0.6,
about 1.7% of the initial gap survives to the ranking — which is exactly what makes
a fork measurably better than a cold trial that drew the same learning rate.
Longer segments erase the effect, not because PBT stopped working but because
there was nothing left to inherit.

**The population must be large enough to have a top and a bottom fifth.** The
population at a decision is every trial that has reported at that step and is
still rankable — running and paused trials *and* finished ones alike — so it
accumulates over the study rather than being capped by `parallelism` (the
example runs single-threaded and still forks). What matters is that enough
trials report at the *same* aligned steps: with only a handful having reached
a step, "the bottom 20%" is less than one trial and no exploit fires there
yet.

**Declare where trials end.** Without a horizon PBT cannot tell a trial's final
report from an interior one, so a worst-ranked final report forks a child with
nothing left to train. `Pbt::with_horizon(final_step)` makes a report at or past
that step terminal: it is recorded and ranked by the members that report there,
but never forks. Python passes `Pbt(interval, horizon=final_step)`.

**Ties never count against a trial by default.** A population that reports one
shared value — a sparse reward still at zero — has no underperformer, so it does
not exploit. `Pbt::with_tie_break(TieBreak::Seeded)` places each reporter at a
reproducible random position inside its tie group, so a tied population exploits
its bottom fifth in expectation. Python passes `tie_break="seeded"`. `Pb2` takes
the same `with_horizon` and `with_tie_break`.

## PB2, and when to reach for it

`Pb2` replaces PBT's random perturbation with one chosen by a time-varying
GP-bandit: instead of multiplying by 0.8 or 1.2, it proposes the perturbation its
model expects to help most given what the population has done so far. It is behind
the `pb2` feature, which implies `gp` — see the
[feature reference](../reference/features.md).

Reach for it when perturbation is the bottleneck: a population that exploits
correctly but explores badly. It is not a drop-in improvement, because it adds a
model whose own assumptions can be wrong.

## Populations inside one run

Everything above treats each member as a trial: its own process, its own
environment interaction, and a checkpoint through storage at every fork. When
the members can live in one process instead — off-policy learners sharing one
replay buffer, PPO members owning disjoint blocks of one vectorized
environment, or model-based agents sharing one world model — the population
costs gradient compute rather than environment steps, and an exploit is an
in-memory weight copy.

`atune::pb2::InRunPopulation` (the `pb2` feature) is the controller for that
case. It holds no learners and touches no storage. Your loop asks it for each
member's parameters, reports every member's progress, fitness and health at an
iteration boundary, calls `decide`, and applies the returned exploits: copy the
donor's learner into the recipient, then set the recipient's new parameters.
`Explore::Pb2` proposes them with a time-varying GP-UCB that treats every
interval as an observation, takes the starting fitness as an input, estimates
its noise, keeps one round's proposals apart, and stays within a trust region
around the donor (`trust_region`, half-width 0.2 of each unit axis by default,
because GP-UCB over the whole space chases its corners); `Explore::Perturb` is
plain PBT. An unhealthy member is never copied, and is replaced whenever a healthy
member can donate. `lineage(member)`
is the schedule that produced a member, and `snapshot`/`restore` checkpoint the
controller with your population.

Shared substrate is not free: members sharing replay learn from each other's
data, which helps off-policy learners and can mislead on-policy ones, and a
shared world model is tuned by none of them. Tune its own hyperparameters on a
slower timescale.

## What this costs you

- **The result is a schedule, not a configuration.** You cannot hand someone "the
  best hyperparameters" from a PBT study and expect them to reproduce your number
  — they need the trajectory. Report the lineage alongside the winner.
- **Forking is history-dependent.** Which trial sits in the bottom fifth at a
  ranking depends on what has finished, so a PBT study with several workers is not
  reproducible trial-for-trial. [Determinism](../concepts/determinism.md) states
  what does still hold.
- **Checkpoints cost storage.** A population that forks every interval writes a
  checkpoint per trial per interval. That is a real disk budget, and the reason
  checkpoint references are references rather than payloads.

## Next

- [Prune and schedule trials](prune-and-schedule.md) — the same seam, stopping
  rather than forking.
- [Samplers and schedulers](../concepts/samplers-and-schedulers.md) — what a
  scheduler is allowed to decide.
- [Storage](../concepts/storage.md) — where checkpoints and lineage live.
