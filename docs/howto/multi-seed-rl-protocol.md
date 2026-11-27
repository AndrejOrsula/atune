# Use a multi-seed evaluation protocol

Run each configuration on multiple tuning seeds. Aggregate the results and
reserve disjoint seeds for validation.

## Declare the protocol

{{ code_block("multiseed", section="study") }}

Set four study-level options with Rust's `SeedProtocol` builder or Python's
`create_study` keywords:

- **`n_seeds`**: tuning replicates per trial, with reproducible seeds derived
  from the study seed.
- **`n_test_seeds`**: disjoint validation seeds. Selecting or retuning on them
  turns them into selection data.
- **`aggregate=`**: `"iqm"` (`Iqm`) trims the outer quarter when enough samples
  exist. With three seeds it equals the mean. `"mean_minus_std"` computes
  `mean - risk_lambda * std` using population standard deviation. Positive
  `risk_lambda` penalizes spread when maximizing, negative when minimizing.
  `"mean"` and `"median"` are also available. The CLI spells this
  `mean-minus-std`.
- **`pairing=`**: `"paired"`/`Paired` (default) shares tuning seeds across
  trials. Independent pairing draws separate seeds. Pairing can reduce shared
  seed effects, but not configuration-by-seed interactions.

The objective runs once per replicate and returns one value.

## Prune a fan at its rungs

A pruner sees an aggregate after every replicate reports that step. Replicates
run sequentially by default, so pruning waits for the last. Set Rust
`StudyBuilder::fan_sync_steps` or Python `fan_sync_steps=[...]` to run segments,
often at ASHA rung steps.

At a sync step, `report` may pause the replicate. Make the objective resumable:
checkpoint before reporting, propagate the pause (`atune.Paused` in Python),
then resume from `ctx.parent_checkpoint()` at `ctx.parent_step()` (or the
corresponding Python trial properties). Each fan replicate keeps its latest
checkpoint. Without checkpoints, later segments repeat earlier work. The
budget still charges each replicate's highest step. An objective that does not
report completes in its first segment. Sync steps belong to the study handle,
not storage. Pass them again when resuming.

The fidelity budget charges each replicate's steps, excluding inherited
checkpoint prefixes in a fork. Before a paused fan resumes, it is charged only
its highest aggregate step. After resume, pre-pause work is included. If parent
replicates checkpoint at different steps, each child replicate is charged from
its fork step.

## Re-evaluate on validation seeds

`study.reevaluate(objective, k)` tests the top *k* by tuning score and reports
tuning, test, and gap aggregates. It reuses complete test replicates and reruns
partial or failed sets. Test constraints determine feasibility-first ranking.
Tuning values stay unchanged.

Population studies also offer `evaluate_checkpoints` and `replay_recipes`, which
evaluate checkpoints or retrain schedules on those same seeds (see
[population-based training](population-based-training.md#evaluate-what-the-population-produced)).

Validation can reveal selection optimism but cannot guarantee a generalizing
ranking. Label a winner it selects validation-selected. For an unbiased final
claim after selection or retuning, use untouched seeds.

Keep per-seed outcomes with aggregates. Before a large run, check units,
direction, metric scale, and compute cost. Document quality/cost penalties.
They change the optimum.

<a id="keep-experiment-provenance"></a>

## Record experiment details

For every tuning run, selection or retuning decision, and final evaluation,
record:

- Source revision and dirty patch, resolved configuration, metric window and
  transforms, units, direction, and penalties.
- Named seeds and stage, backend and runtime, dependencies and hardware.
- Checkpoint and resume behavior, plus raw per-seed objective and compute
  results.

Atune does not capture these details. Store them in study or trial attributes (see
[Study and trial](../concepts/study-and-trial.md)).

<a id="what-it-costs"></a>
## Compute cost

Compute scales with `n_seeds` per trial plus `n_test_seeds × k` for validation.
Report seed count and per-seed variation alongside aggregates.

## Next

- [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md)
- [Determinism](../concepts/determinism.md)
- [Population-based training](population-based-training.md)
