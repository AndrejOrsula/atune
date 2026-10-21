# Use a multi-seed evaluation protocol

**Goal: stop a lucky seed from winning your search.**

Reinforcement learning — and anything else with a noisy objective — has a failure
mode that looks like success. Score each configuration on one seed, take the best,
and what you have found is partly the configuration and partly a favourable
random draw. Re-run the winner on a fresh seed and some of your improvement
evaporates.

The fix is standard practice: evaluate each configuration on several seeds,
aggregate robustly, and hold out seeds you never tuned on. atune makes it a
property of the study rather than something you build around it.

## Declare the protocol

{{ code_block("multiseed", section="study") }}

Four decisions, all on the study rather than in your objective. Rust spells
all four on the `SeedProtocol` builder, as the listing shows; Python takes
them as `create_study` keywords with lowercase string values:

- **`n_seeds`** — how many tuning replicates each trial runs. Each replicate gets
  its own seed, derived from the study seed so the whole thing stays reproducible.
- **`n_test_seeds`** — validation seeds, disjoint from the tuning ones. The
  objective does not tune directly on them, but if you choose or retune a
  candidate after inspecting these results, they have become selection data.
- **the aggregator** (`aggregate=`) — how replicates collapse to one number:
  `"iqm"` (interquartile mean, `Iqm` in Rust) trims the outer quarter on each
  side when enough replicates are available; with three seeds, it equals the
  mean under atune's current trimming rule;
  `"mean_minus_std"` (`MeanMinusStd`) computes `mean - risk_lambda * std`,
  using the population standard deviation. A positive `risk_lambda` penalizes
  spread when maximizing; use a negative value when minimizing. `"mean"`
  and `"median"` are also available. (The CLI flag spells the risk-adjusted
  aggregate `mean-minus-std`.)
- **the pairing** (`pairing=`) — whether trials share tuning seeds
  (`"paired"`/`Paired`, the default) or draw independent ones. Paired is a
  common-random-numbers design: it controls seed effects shared across
  configurations and can reduce comparison variance. Configuration-by-seed
  interactions remain, so the variance reduction depends on the objective.

Your objective does not change shape. It is called once per replicate and returns
one number; the fan and the aggregation happen around it.

## Prune a fan at its rungs

A pruner sees a fan's per-step aggregate only once every replicate has reported
that step. By default the replicates run one after another, so that happens when
the last replicate finishes: every replicate trains to the end before the pruner
can cut the trial. `StudyBuilder::fan_sync_steps` in Rust, or
`create_study(..., fan_sync_steps=[...])` in Python, runs the fan in segments
instead. Each replicate runs to the first sync step, the pruner decides
on the aggregates reported so far, and only then do the replicates continue to
the next step. Pass the pruner's rung steps, for example
`.fan_sync_steps(asha.ladder().rungs().to_vec())`.

A replicate stops at a sync step when its `report` returns the pause error, so
the objective must be resumable. Record a checkpoint before reporting, return
the error (in Python, let `atune.Paused` propagate), and start the next run from
`ctx.parent_checkpoint()` at `ctx.parent_step()` (`trial.parent_checkpoint` and
`trial.parent_step` in Python). Inside a fan each replicate keeps its own checkpoint
references, so `parent_checkpoint()` is always that replicate's latest. An
objective without checkpoints still gets the same reports, but repeats its
earlier work in each segment, and a fidelity budget counts only each
replicate's highest step, not the repeated work. An objective that never
reports, such as a `Subprocess` objective, runs each replicate to completion in
its first segment, exactly as without sync steps. The sync steps belong to the handle and are not
stored, so a resumed study must pass them again, to `load_study` in Python.

The fidelity budget charges a fan for every replicate's own steps. For a forked
fan, with or without sync steps, that is each replicate's highest step minus
the checkpoint step it started from, so the inherited prefix is excluded once
per replicate, matching the resource ledger's per-trial charge. A paused fan
that resumes is charged for its runs before the pause too, but until it resumes
it is charged only its highest aggregate step, as if it had one replicate. When
a fork's parent replicates checkpointed at different steps, a resumed child
counts each replicate from the fork step, not from where that replicate began.

## Re-evaluate on validation seeds

Tuning-set performance is optimistic by construction — you selected on it.
Re-evaluation on disjoint validation seeds gives a useful check on that
selection. The listing above ends with the call:
`study.reevaluate(objective, k)`.

`reevaluate` takes the top *k* trials by tuning score, runs them on the validation
seeds, and reports both aggregates and their **gap**. Treat the gap as a
diagnostic, not a guarantee that the ranking generalises. The test replicates
are stored on the trials while their tuning objectives remain unchanged. A later
`reevaluate` reuses a candidate's complete stored test set instead of rerunning
it, and reruns any set left partial or failed by an interruption. Candidates
are ranked feasibility-first on the constraints their test replicates record,
so a configuration that is feasible while tuning but violates on validation
seeds is not reported as the validation winner.

A population-based study produces trained weights and schedules rather than
fixed configurations, so it has two more estimands beside `reevaluate`:
`evaluate_checkpoints` scores each top trial's latest checkpoint and
`replay_recipes` retrains its schedule, both on the same test seeds (see
[population-based training](population-based-training.md#evaluate-what-the-population-produced)).

The validation ranking can differ from the tuning ranking. If you use it to
choose a winner, report that choice as validation-selected; do not present the
same validation results as an untouched final test. For an unbiased final
performance claim after candidate selection or retuning, evaluate the chosen
configuration on a separate seed set that has not informed any decision.

Keep the paired per-seed outcomes as well as aggregates. Paired seeds make
configuration comparisons on shared seeds possible; showing those raw outcomes
and their variation makes it easier to see whether an aggregate hides an
unstable result.

Before spending a large budget, check that the objective uses the intended
units and direction, and sanity-check a few outcomes against the environment or
learner's expected scale. Track quality and compute cost separately. If you
combine them into a penalized objective, document the penalty: it changes which
configuration is optimal.

## Keep experiment provenance

For each tuning run, each decision that selects or retunes a candidate, and the
final evaluation, keep a consumer-owned record of the source revision and dirty
patch identity; the resolved configuration and objective definition, including
the metric window and transformations, units, direction, and any penalty; the
named seeds and stage; backend, runtime, dependency versions, and relevant
hardware; checkpoint artifact identity or digest and what resume restores; and
raw per-seed objective and compute outcomes with their units. Atune provides
generic user-owned study and trial attributes, but does not automatically
capture this provenance. See [Study and trial](../concepts/study-and-trial.md)
for those attribute locations.

## What it costs

Multiplicatively more compute: `n_seeds` replicates per trial, plus
`n_test_seeds × k` for the re-evaluation. Three tuning seeds turn a 100-trial study
into 300 evaluations.

Report the seed count and per-seed variation with the aggregate.

## Next

- [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md) — the tutorial walk
  through this protocol.
- [Determinism](../concepts/determinism.md) — how replicate seeds are derived, and
  why each stream is independent.
- [Population-based training](population-based-training.md) — the other RL-shaped
  feature, and a different answer to the same noise.
