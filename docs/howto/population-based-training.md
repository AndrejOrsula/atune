# Run population-based training

PBT periodically ranks trials. An underperformer copies a winner's parameters
and checkpoint, then perturbs the parameters. These configurations form a
schedule.

## Attach the scheduler

{{ code_block("pbt", section="study") }}

`Pbt::try_new(interval)?` ranks every `interval` resource units. By default,
the bottom fifth copies a random top-fifth member and multiplies copied scalars
by 0.8 or 1.2. As a `Scheduler`, PBT stops or forks trials using another
member's parameters and checkpoint.

## The objective has to be resumable

Resume the objective from its inherited checkpoint:

{{ code_block("pbt", section="objective") }}

Read the checkpoint, report progress, and save the next one.

## Read the genealogy

`study.lineage()` rebuilds the trial tree from storage. Rust nodes include the
parent, fork or restart mode, checkpoint step, and perturbation. Python nodes
include the parent, fork/restart flags, mode, step, and value. When a child
starts, the loop stores its donor, checkpoint step, restart mode, and seed in
`atune.lineage`. Older records without this entry are treated as forks from
parent links. Reopening storage restores PBT history. Scheduler state is not
stored separately.

## Export the schedule that produced a trial

`study.recipe(leaf)` returns the ancestry segments that produced a trial's
weights: each trial, step range, configuration, and starting fork or restart.
It stops at a root, fresh restart, or child whose donor had no checkpoint.

Python returns a dict. To export JSON, create the study with
`storage="pbt.atj"` and run this command for the target trial.

```console
$ atune recipe --study pbt.atj --trial 17 --out recipe.json
```

JSON uses deterministic, versioned `atune.recipe` schema version 1. Recipes
read lineage records, not reports. A fork without a record or a missing donor
fails with the trial named in the error.

<a id="make-the-population-actually-pay"></a>
## Conditions for useful exploits

Keep segments short enough for warm starts to help. A fork gains little after
trials reach their floor. In the example, eight steps at decay 0.6 leave about
1.7% of the initial gap.

The population includes every rankable trial reported at a step, including
finished trials, regardless of `parallelism`. Quantiles round down, so default
fifths need at least five trials reporting at the same step before exploitation.
Smaller fractions need more trials. A zero fraction disables that side. Set
fractions with `Pbt::with_bottom_fraction` / `with_top_fraction` or Python's
`bottom_fraction` / `top_fraction`.

A pruned trial can donate, and PB2 can use its latest report like a completed
trial's. Failed trials and waiting trials without reports are excluded.

Set `Pbt::with_horizon(final_step)` to record and rank reports at or past the
horizon without forking. Python: `Pbt(interval, horizon=final_step)`. Without
a horizon, a final report can trigger an unnecessary fork.

Ties do not trigger exploits by default. Use
`Pbt::with_tie_break(TieBreak::Seeded)` or Python `tie_break="seeded"` to
randomize tied ranks reproducibly. PB2 also supports horizons and tie breaking.

## Restart instead of fork

Exploits fork from the donor's checkpoint by default. To address collapsed
lineage or stalled inherited weights, use `Pbt::with_restart(mode)`. Donor
selection and mutation stay the same. PB2 also supports restarts.

- `RestartMode::Fresh` gives the child the donor's mutated configuration but no
  checkpoint. It starts with fresh weights, has no parent link, and records the
  donor in lineage.
- `RestartMode::try_new_with_shrink_perturb(shrink, noise)?` loads the donor's
  checkpoint, scales weights by `shrink` in `(0, 1]`, and adds finite,
  non-negative noise.

Apply restarts in the objective. Atune does not modify weights. Rust reads the
mode and reproducible seed from `ctx.restart()` or the documented
`ATUNE_RESTART_*` subprocess variables. Python sets `restart="fresh"` or
`restart="shrink_perturb"` and reads `trial.restart`. Unset `restart` forks.
Passing `shrink` or `noise` without shrink-and-perturb raises. See the
[environment reference](../reference/environment.md).

## Evaluate what the population produced

These methods select the same top *k* by tuning value, evaluate them on test
seeds, and report tuning, test, and gap values:

- `study.reevaluate(objective, k)` — retrain with each trial's parameters.
- `study.evaluate_checkpoints(objective, k)` — evaluate the latest checkpoint
  without training. `ctx.evaluation()` is `Evaluation::Checkpoint`.
  `ctx.parent_checkpoint()` is that checkpoint. A trial that never checkpointed
  scores NaN.
- `study.replay_recipes(objective, k)` — train afresh from the trial's recipe.
  `ctx.evaluation()` is `Evaluation::Recipe`. `ctx.recipe()` is the schedule.
  Sampled parameters are for the first segment. `recipe.params_at(step)` gives
  each later segment's configuration. If a recipe cannot be built, the call
  fails before running anything.

Python exposes `trial.evaluation` and `trial.recipe`. Subprocesses receive
`ATUNE_EVALUATE` and the checkpoint or recipe variable. Reuse replicates only
while test seeds and checkpoint or recipe stay unchanged. Tuning values and
`reevaluate` replicates stay separate.

## Account for the resource

Use `study.resource_ledger()` to inspect trained and lineage resources, age
since initialization or the last shrink-and-perturb restart, and evaluation
replicate counts. Its total is the study charge. Compare methods at equal
trained resource because a fork's lineage includes inherited work.

Choose `Steps` (default), `Episodes`, `Walltime`, or a custom resource unit at
study creation with Rust `StudyConfig::with_resource_unit` or Python
`create_study(resource_unit="steps")`. Cap charge with
`Budget::with_fidelity_units(n)` or `study.optimize(..., max_resource=n)`. Rust
caps total study charge. Python adds `n` to charge at call start. The
cooperative budget blocks new trials, but queued or requested resumes and
durable replacements run first. Trials that cross the limit finish. Unreported
work is not charged.

<a id="pb2-and-when-to-reach-for-it"></a>
## PB2

`Pb2` replaces random perturbations with proposals from a time-varying GP
bandit. Each decision fits at most the newest 512 improvement rows by report
step. Gathering them reads every trial. It requires the `pb2` feature, which
implies `gp`. See the
[feature reference](../reference/features.md).

PB2 may help when exploration is the bottleneck. Its model assumptions may be
wrong.

These six settings are off by default:

- `with_estimated_noise` fits observation noise.
- `with_round_time` counts model time in rounds.
- `with_segments` uses per-interval rather than fork-only improvement.
- `with_start_fitness` requires segments and supplies each segment's starting
  fitness.
- `with_sibling_diversity` steers away from siblings' boundary configurations.
- `with_trust_region(r)` keeps proposals near the parent.

None is measured to help on a real learner.

## Populations inside one run

Trial-based PBT uses separate processes and environment interactions, storing
a checkpoint at each fork. `InRunPopulation` fits members in one process:
off-policy learners can share replay, PPO members can use disjoint blocks of a
vectorized environment, and model-based agents can share a world model. Its
cost is gradient compute. Exploits copy weights in memory.

`atune::pb2::InRunPopulation` (feature `pb2`) controls the population without
holding learners or accessing storage. Each iteration, get member parameters,
report progress, fitness, and health, call `decide`, then copy each donor
before setting recipient parameters. `Explore::Pb2` uses time-varying GP-UCB:
each interval is an observation, starting fitness is an input, noise is
estimated, proposals are separated by round, and a donor-centered trust region
limits proposals. `trust_region` defaults to half-width 0.2 per unit axis.
Whole-space GP-UCB tends to chase corners. `Explore::Perturb` is plain PBT.
Unhealthy members are never copied and are replaced if a healthy donor exists.
`lineage(member)` returns the schedule. `snapshot`/`restore` checkpoint the
controller with the population.

Python provides `atune.pb2.InRunPopulation(search_space, members, seed=...)`
with `create_study` distribution dicts. Choose `explore="pb2"` (default) or
`"perturb"`. `initial` maps member indices to complete parameter dicts. Report
each member with `report(member, progress, fitness, feasible=True)`, then call
`decide()` and apply each `{recipient, donor, params}` by copying the donor
first. `members`, `observations`, `params(member)`, `lineage(member)`, and
`best()` inspect state. Save host learners with `snapshot()` bytes. Restore
with matching settings.

Shared replay helps off-policy learners but can mislead on-policy ones. No
member tunes a shared world model, so tune it on a slower timescale.

### IPBT

`atune::pb2::Ipbt` (feature `pb2`) synchronously controls iterated PBT. Build
it with `Ipbt::builder(space, members, budget, initial_step).seed(seed).build()`.
The authors' defaults start eight target members in sixteen slots. The best
eight survive the first interval. Set `members` explicitly. Oversampling
defaults to two.

For each `round()`, evaluate listed slots first when `evaluate_start` is true.
Call `report_start(slot, fitness)` (pass NaN for an infeasible start). Train
each slot for `round.step` with `params(slot)`, then call
`report(slot, fitness, Feasibility::Feasible)` or
`report(slot, fitness, Feasibility::Infeasible)`. After all active slots
report, call `decide()` and apply actions in order: `Archive` saves a
checkpoint, `Copy` replaces a learner, `Reinit` computes
`w = shrink*w + perturb*w_fresh`, and `Retire` stops a slot. Install parameters
before the next round. The host supplies fresh initial weights. Process drivers
use the same protocol. Shared replay is optional.

On stagnation, IPBT archives the best checkpoint, reactivates oversampled
slots, doubles the interval, replaces parameters (half uniform, half
restart-level BO), and resets half the weights. Others use shrink 0.2 and
perturb 0.1. Each oversampled round charges oversampling multiplier × per-slot
interval to the campaign clock. `round()` returns `None` at budget exhaustion.
`best()` identifies a live or archived winner. Save host learners and archives
with `snapshot()` for `restore()`. Snapshot before `decide()` or after applying
its actions. Snapshots contain no pending actions.

Python uses `atune.pb2.Ipbt(search_space, members, budget, initial_step,
seed=...)`. `round()` returns `slots`, `step`, and `evaluate_start`. Report and
parameter methods use fixed slot indices. `decide()` returns ordered actions:
`archive` (slot/restart), `copy` (recipient/donor), `reinit` (slot/shrink/perturb),
or `retire` (slot). Apply them before installing parameters. `best()` returns
`kind="member"` with slot/fitness or `kind="archived"` with restart/fitness.
`members`, `slots`, `restarts`, and `clock` are properties. Both controllers
serialize Rust `StateBlob` (kind, version, data) as compact UTF-8 JSON bytes
and reject foreign or mismatched snapshots with `atune.AtuneError`. Snapshot
timing and host-checkpoint rules match Rust.

The implementation uses deterministic exact GP fits and clipped proposal
starts; it does not reproduce optimized GP fitting or gradient search. Trust
region labels can remain unchanged, and late restarts may be suppressed. See
the Rust module documentation for implementation details. Deliver the winning
checkpoint and measure schedule replay separately from the tuning score. A
trial-level adapter waits with fixed slots. Sibling forks cannot retire
oversampled members or double intervals.

<a id="what-this-costs-you"></a>
## Resource and reproducibility costs

Fork decisions depend on finished trials, so multiple workers are not
reproducible trial-for-trial. See [Determinism](../concepts/determinism.md).
The fidelity budget charges each trial's highest reported step minus its
starting checkpoint step. Charge an inherited prefix once to the trial that
trained it. Charge a fresh restart in full. `study.resource_ledger()` shows
each charge. Forking every interval writes one checkpoint per trial per
interval. Include checkpoint storage in the disk budget.

## Next

- [Prune and schedule trials](prune-and-schedule.md)
- [Samplers and schedulers](../concepts/samplers-and-schedulers.md)
- [Storage](../concepts/storage.md)
