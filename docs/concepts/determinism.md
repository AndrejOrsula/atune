# Determinism

With a fixed seed, a **stateless sampler** over a fixed search space assigns
trial *n* the same parameters regardless of worker count or completion order.
This does not promise that trials finish in the same order, or that a deadline
allows the same number of trials. History-dependent samplers, schedulers and
open spaces have narrower guarantees below.

## The contract

For stateless samplers (`Random`, `Grid`, `Qmc`), trial parameters are a
function of the study seed, trial number and search space. With a deterministic
objective, the same configurations therefore produce the same final results.
An `open` space depends on recorded history: one worker is reproducible, while
several workers may widen bounds at different trials and evaluate different
configurations. Its policy `limit` and expansion cap bound growth.

## How a seed becomes a draw

Atune derives independent seeds from the study seed, trial number and stream
tag, then derives each parameter's seed from its name. Sampler, objective,
scheduler and multi-seed replicate randomness use separate streams. A named
parameter's draw does not shift when another parameter is added. Draws use the
pinned ChaCha8 generator; parameter maps are ordered by name.

The trial **number**, contiguous within a study, is the seed key; the storage
**id** is opaque and may have gaps. See [Studies and trials](study-and-trial.md).

## The same answer in two languages

Paired Rust and Python examples print a canonical block with study, seed, trial
count, sampler and best-trial data. The parity gate compares strings as bytes
and float values as bits, so formatting differences do not hide arithmetic
differences. Here is the shared printer:

{{ code_block("rastrigin", section="parity") }}

The seven gated pairs are `rastrigin`, `pruning`, `multiseed`, `pbt`,
`multiobjective`, `open_range` and `resume`. The remaining examples have
written reasons for being unpaired in `examples/parity.toml`. Both arms must
run on the same machine: platform math libraries can differ. They must also
use the same operation order and avoid fused multiply-add.

### Two preconditions, both found by running the gate

The same-machine, operation-order and no-fused-multiply-add requirements above
are enforced by the parity gate. Its exact checks are described in the
[contributing guide](../project/contributing.md#the-parity-gate).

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

This is why examples with a pruner, population or model-based sampler use one
worker. See [Samplers and schedulers](samplers-and-schedulers.md) for each
component's behavior.

## Writing an objective that keeps the promise

Use the objective seed, including the seed for each replicate in a multi-seed
fan. Rust and Python random-number generators can produce different draws from
the same seed, so cross-language parity examples derive noise with arithmetic
from that seed. For a spawned program, atune provides the objective seed as
`ATUNE_SEED`, alongside its trial number; see the
[environment reference](../reference/environment.md). Do not use a
process-global random generator or the clock if reproducibility matters.

## Where to go next

| If you want to | Go to |
|---|---|
| See the promise in a first program | [Your first study](../tutorial/first-study.md) |
| Know which sampler is stateless | [Samplers and schedulers](samplers-and-schedulers.md) |
| Know why the trial number is the key | [Studies and trials](study-and-trial.md) |
| Stop and resume without changing the answer | [Storage](storage.md), [Resume and scale](../howto/resume-and-scale.md) |
| Seed a program atune spawns, rather than a closure it calls | [Environment variables](../reference/environment.md) |
| Use seeds as an evaluation protocol, not just a knob | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
