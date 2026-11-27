# Determinism

Seeded results depend on the sampler, search space, objective, and worker
count.

## The contract

For stateless samplers (`Random`, `Grid`, `Qmc`), parameters depend on the
study seed, trial number, and search space. A deterministic objective then
produces the same results. An `open` space also depends on history: one worker
is reproducible, while several may widen bounds at different trials and
evaluate different configurations. Its `limit` and expansion cap bound growth.

## How a seed becomes a draw

Atune derives seeds from the study seed, trial number, and stream tag, then
seeds each parameter draw by name. Separate sampler, objective, scheduler, and
replicate streams mean adding a parameter does not shift existing draws. Draws
use pinned ChaCha8; parameter maps are ordered by name.

The trial **number**, contiguous within a study, is the seed key; the storage
**id** is opaque and may have gaps. See [Studies and trials](study-and-trial.md).

<a id="the-same-answer-in-two-languages"></a>

<a id="two-preconditions-both-found-by-running-the-gate"></a>

## Parity between Rust and Python

Paired Rust and Python examples print study, seed, trial count, sampler and
best-trial data in a canonical block. `cargo dev check-parity` compares strings
as bytes and floats as bits:

{{ code_block("rastrigin", section="parity") }}

The check runs `rastrigin`, `pruning`, `multiseed`, `pbt`, `multiobjective`,
`open_range`, and `resume` on the same machine. Both implementations must use
the same operation order and avoid fused multiply-add; platform math libraries
can differ. See the
[parity check details](../project/contributing.md#the-parity-gate).

## Where determinism stops

| Component | Guarantee and limit |
|---|---|
| History-dependent samplers (`Tpe`, `Dehb`, `Nsga2`, `Nsga3`, `Cmaes`, `GpEi`, `Carbs`) and real schedulers | Reproducible with one worker and a fixed seed. With several workers, decisions depend on which trials have finished; the history makes a run replayable, not predictable from its seed. |
| Enqueued trials | Values are fixed, but the worker that claims one determines its trial number. |
| Retried trials | Runs preserve the multiset of retried configurations; their trial numbers may differ. |
| Wall-clock budgets | The deadline, machine and load determine how many trials fit. |
| Objectives using ambient randomness or time | Not reproducible. Use the objective seed supplied for the trial. |
| Open spaces (`open`, `around`) | One worker is reproducible; several are replayable. A recorded trial keeps the bounds it actually used. A later dense replay may infer wider bounds from history; the record is authoritative for that trial. |
| Floating-point math across platforms | Bit equality is promised only on the same platform. Continuous open-range expansion also uses platform `ln`; integer and stepped choices and default-factor bounds are exact. |

Examples with a pruner, population or model-based sampler use one worker; see
[Samplers and schedulers](samplers-and-schedulers.md).

## Writing an objective that keeps the promise

Use the objective seed for each replicate. Rust and Python random generators
can differ, so parity examples derive noise from the seed. Atune passes
`ATUNE_SEED` and `ATUNE_TRIAL_NUMBER` to spawned programs (see the
[environment reference](../reference/environment.md)). Avoid process-global
random generators and the clock when reproducibility matters.

## Where to go next

[First study](../tutorial/first-study.md) · [Storage](storage.md) ·
[Resume a run](../howto/resume-and-scale.md) · [Multi-seed protocol for noisy
objectives](../howto/multi-seed-rl-protocol.md).
