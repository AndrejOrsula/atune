# Studies and trials

A **study** optimizes an objective and stores its trial history. A **trial**
evaluates one configuration. Samplers choose parameters; schedulers act on
intermediate results.

## A study

A study sets the objective, storage, sampler, scheduler, and stopping rules.
Defaults:

| Setting | Default |
|---|---|
| Name and seed | Name supplied by you; seed `0` |
| Objective direction | One `Minimize` direction |
| Search space | No predeclared space |
| Metrics and resource unit | Unnamed metrics; resources counted in steps |
| Storage | In memory; data disappears when the process ends |
| Sampler and scheduler | `Random`; `NopScheduler` |
| Clock, budget and parallelism | System clock (`system` feature) or manual clock at 0; no budget; one worker |

{{ code_block("rastrigin", section="study") }}

A handle connects one worker to a study. Multiple handles can share it through
storage, and durable storage lets a later process resume it. Studies can
optimize several objectives and return a Pareto front. See
[Resume and scale](../howto/resume-and-scale.md) and
[Multi-objective and constraints](../howto/multi-objective-and-constraints.md).

## A trial

A trial records one evaluation, its parameters, results, and lifecycle. Number
and id serve different purposes:

| Identifier | Scope and guarantee | Use |
|---|---|---|
| Trial **number** | Contiguous from 0 within a study; assigned safely by storage | Ordering and deterministic seeding |
| Trial **id** | Storage-global, opaque, may have gaps | Addressing a stored trial |

Seeds use the number, not the id. A finished trial is exposed as an immutable
`FrozenTrial` with its state, parameters and distributions, objective and
intermediate values, timestamps, and applicable parent or per-seed results.
User attributes are JSON; keys under `atune:` are reserved for interoperability
metadata.

## The states a trial moves through

| State | Meaning |
|---|---|
| `Waiting` | Created; no worker has started it. |
| `Running` | A worker is evaluating it. |
| `Paused` | Suspended with a checkpoint reference; may resume. |
| `Complete` | Finished successfully. |
| `Pruned` | Stopped early by a scheduler. |
| `Failed` | Stopped by an error, recorded on the trial. |

`Complete`, `Pruned` and `Failed` are terminal. A losing worker race is
reported as a lost race, not a storage error. Failover keeps the failed trial's
history and may enqueue a replacement with a new number. See journal
[transition records](../reference/journal-format.md#kind-transition).

- A pruned trial's value is its last intermediate value, unless imported or
  created with explicit values.
- A failed trial remains inspectable but is not used by samplers.
- A trial's number is never reused, even if it never started.

## The budget

A study can have three independent limits: trial count, total resource fidelity,
and wall-clock deadline. It stops asking for work when any limit binds.
The trial count is reserved atomically across handles and includes durable
records whose startup later fails. Fidelity is an ask-time signal based on
reported work, not an atomic reservation; in-flight trials can exceed it.
Deadlines use the study's configured clock.

`stop_handle()` (Python `study.stop()`) stops future asks from that handle; it is
not persisted. `target_value` stops a single-objective study when its feasible
best result reaches the target. Limits are checked when a trial is requested,
so running objectives finish unless they check the budget or stop flag.

## Reading a study back

| You want | Rust | Python |
|---|---|---|
| The best trial | `study.best_trial()?` | `study.best_trial` |
| Every trial | `study.view()?` and its filters | `study.trials` |
| Trials in a state | View filters | `study.get_trials(states=["complete"])` |
| Pareto front | `study.pareto_front()?` | `study.pareto_front()` or `study.best_trials` |
| Analysis table | View iterators | `study.trials_dataframe()` |

Multi-objective studies have no single best trial. Samplers use completed and
pruned trials, not failed ones.

## Where to go next

[First study](../tutorial/first-study.md) · [Search spaces](search-spaces.md) ·
[Samplers and schedulers](samplers-and-schedulers.md) · [Storage](storage.md).
For run details: [inspect a study](../howto/inspect-a-study.md) ·
[journal operations](../reference/journal-format.md#the-operations) ·
[errors](../reference/errors.md).
