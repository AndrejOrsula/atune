# Use a multi-seed evaluation protocol

Noisy objectives can make a lucky seed look like a good configuration. Evaluate
each configuration on several seeds, aggregate the results, and reserve seeds
for validation. atune makes this part of the study.

## Declare the protocol

{{ code_block("multiseed", section="study") }}

Configure four study-level choices in Rust's `SeedProtocol` builder or Python's
`create_study` keywords:

- **`n_seeds`**: tuning replicates per trial, each with a reproducible seed
  derived from the study seed.
- **`n_test_seeds`**: disjoint validation seeds. Selecting or retuning after
  inspecting them makes them selection data.
- **`aggregate=`**: `"iqm"` (`Iqm`) trims the outer quarter when enough samples
  exist; with three seeds it equals the mean. `"mean_minus_std"` computes
  `mean - risk_lambda * std` using population standard deviation; positive
  `risk_lambda` penalizes spread when maximizing, negative when minimizing.
  `"mean"` and `"median"` are also available. The CLI spells this
  `mean-minus-std`.
- **`pairing=`**: `"paired"`/`Paired` (default) shares tuning seeds across
  trials; independent pairing draws separate seeds. Pairing can reduce shared
  seed effects, but not configuration-by-seed interactions.

The objective runs once per replicate and returns one value; atune handles the
fan and aggregation.

## Prune a fan at its rungs

A pruner sees an aggregate only after every replicate reports that step. By
default replicates run sequentially, so pruning waits until the last finishes.
Set Rust `StudyBuilder::fan_sync_steps` or Python `fan_sync_steps=[...]` to run
replicates in segments, commonly at the ASHA rung steps.

At a sync step, `report` may pause the replicate. The objective must be
resumable: checkpoint before reporting, propagate the pause (`atune.Paused` in
Python), then resume from `ctx.parent_checkpoint()` at `ctx.parent_step()` (the
corresponding Python trial properties). Each fan replicate keeps its own latest
checkpoint. Without checkpoints, earlier work repeats in later segments; the
budget still charges only each replicate's highest step. An objective that does
not report runs to completion in its first segment. Sync steps belong to the
study handle, not storage, so pass them again when resuming.

The fidelity budget charges each replicate's steps. A forked fan excludes the
inherited checkpoint prefix per replicate. Before a paused fan resumes, it is
charged only its highest aggregate step; after resume, its runs before the pause
are included. If parent replicates checkpoint at different steps, a child is
charged from the fork step for each replicate.

## Re-evaluate on validation seeds

`study.reevaluate(objective, k)` evaluates the top *k* by tuning score on test
seeds and reports tuning, test, and gap aggregates. Stored test replicates are
reused when complete; partial or failed sets rerun. Test constraints determine
the feasibility-first validation ranking. Tuning values remain unchanged.

Population studies also offer `evaluate_checkpoints` and `replay_recipes`, which
evaluate checkpoints or retrain schedules on those same seeds (see
[population-based training](population-based-training.md#evaluate-what-the-population-produced)).

Validation results help diagnose selection optimism; they do not guarantee a
generalizing ranking. If they choose a winner, report it as validation-selected.
For an unbiased final claim after selection or retuning, use a separate,
untouched seed set.

Keep per-seed outcomes as well as aggregates. Before a large run, check units,
direction, metric scale, and compute cost. A penalty combining quality and cost
changes which configuration is optimal; document it.

## Keep experiment provenance

For each tuning run, selection or retuning decision, and final evaluation,
record source revision and dirty patch; resolved configuration and objective
(metric window, transformations, units, direction, penalties); named seeds and
stage; backend, runtime, dependencies and relevant hardware; checkpoint identity
and resume semantics; and raw per-seed objective and compute outcomes. Atune
does not capture this automatically; use user-owned study or trial attributes
(see [Study and trial](../concepts/study-and-trial.md)).

## What it costs

Compute scales with `n_seeds` per trial plus `n_test_seeds × k` for validation.
Report seed count and per-seed variation with the aggregate.

## Next

- [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md) — the tutorial uses
  this protocol.
- [Determinism](../concepts/determinism.md) — replicate seed derivation.
- [Population-based training](population-based-training.md) — a different
  approach to noisy RL objectives.
