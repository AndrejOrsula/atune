# Tuning an RL agent

Reinforcement learning breaks the assumption every hyperparameter optimiser is
built on: that evaluating a configuration tells you how good it is. Run the same
agent, the same configuration and the same budget under three different seeds
and you get three different answers, sometimes by a factor of two. A tuner that
takes one of those numbers at face value will confidently hand you the
configuration that got the luckiest seed.

This page is about the machinery atune has for that problem — a **multi-seed
evaluation protocol** with a held-out test stage — and about reading its output
honestly.

!!! note "What you will actually run here"
    The program on this page is not an agent. It is a small deterministic
    objective whose optimum *moves with the seed*, which is the property of an RL
    environment that matters here, making it a compact stand-in for this
    tutorial.

    This repository has no runnable RL example: the internal harness that drives
    a real agent is unpublished and needs a second project built alongside it.
    Rather than print a listing you cannot execute, this page teaches the
    protocol on something you can, and then says what changes when the objective
    is a real training run.

## Why one seed is not enough

The concrete version of the problem, from this project's own RL work: a
soft actor-critic recipe on CartPole, at a fixed budget, returned mean scores of
roughly **183, 86 and 119** on seeds 0, 1 and 2. Same code, same configuration,
same budget. Any two configurations compared on one seed apiece at that budget
are being compared on noise. [RL evidence](../explanation/rl-evidence.md#one-number-and-what-it-is-not)
says where that number comes from and what it does not show.

## The protocol

atune makes the fix a property of the study rather than something you build
around it. A study can declare:

| Setting | What it does |
|---|---|
| **Tune seeds**, *k* | Each trial is evaluated *k* times, once per seed. The trial's objective — the one number the sampler ranks — is an aggregate over those *k* results. Per-seed results are kept, never lost to the aggregate. |
| **Test seeds**, *m* | A disjoint set, used by nothing during the search. They exist for the final stage only, so a configuration is never tested on a seed it was tuned on. |
| **Pairing** | `paired` (the default) uses the *same* tune seeds for every trial — common random numbers, which removes seed luck from the comparison between trials. `independent` gives each trial its own. |
| **Aggregate** | `mean`, `median`, `iqm` (the interquartile mean, robust to one lucky or unlucky seed) or a mean penalised by the spread. |

One detail about the interquartile mean that is easy to trip over: it trims
`floor(k/4)` results from each end, so for *k* of 3 or fewer it trims nothing and
is exactly the mean. Asking for `iqm` with three tune seeds is not wrong, but it
is not yet robust either.

Then, after the search, a **re-evaluation** stage takes the best few trials by
their tune score and runs them again on the held-out seeds. Here is a study with
all of that switched on:

{{ code_block("multiseed", section="study") }}

## The objective

{{ code_block("multiseed", section="objective") }}

Two rules are baked into that function, and both are worth copying into your
own:

- **Derive the seed's effect arithmetically from the seed atune hands you.** Not
  from a language random-number generator: a process-global generator that
  nothing seeds is not reproducible even in one language, and two languages'
  generators never agree. Here the seed goes through an integer mixer and one
  exact division, so both arms of the example compute identical bits.
- **The seed must interact with the configuration.** Under paired seeding the
  tune seeds are common across trials, so noise that depended on the seed alone
  would add the *same* offset to every trial's aggregate — every overfit gap
  identical, and the test ranking a carbon copy of the tune ranking. Here each
  seed moves the *location* of the optimum, which is what an RL seed actually
  does: every seed's environment has its own best configuration.

## Run it, and read the gap table

`cargo run -p atune --example multiseed`, or `python examples/python/multiseed.py`.

Sixty trials, three tune seeds, two test seeds, aggregated with the
interquartile mean, and the top ten re-evaluated. The interesting part of the
output is the last column (abridged to six of the ten rows):

| Trial | Tune value | Test value | Gap |
|---|---|---|---|
| 0 | +0.514165 | +0.417570 | −0.096594 |
| 20 | +0.537388 | +0.403819 | −0.133568 |
| **56** | +0.538159 | **+0.403503** | −0.134656 |
| 30 | +0.581906 | +0.835213 | +0.253307 |
| 36 | +0.583446 | +0.838390 | +0.254944 |
| 9 | +0.626486 | +0.923125 | +0.296639 |

Trial 0 won the search. Trial 56 — third by tune score, and within a thousandth
of the runner-up — is the best configuration on seeds it had never seen. Trials
30, 36 and 9 all looked competitive during tuning and lost a quarter of a point
or more when tested; that positive gap is overfitting to the tuning seeds,
measured rather than suspected.

With one seed per trial none of this column exists, and trial 0 is simply "the
answer".

## Reading the answer

There is a trap here, and it is deliberate rather than accidental:

**After re-evaluation, the study's `best_trial` is still the tune-ranked best.**
The re-evaluation does not overwrite any trial's objective — doing so would
corrupt the history the sampler learned from. The test-ranked winner is on the
report the re-evaluation returns, and *that* is the study's honest answer. When
the two disagree — as they do above — the search overfit its tuning seeds, and
that disagreement is the signal the whole protocol exists to produce.

So: read `best_trial` if you want to know what the search converged on, and read
the report's best if you want to know what to ship. Choosing by test-seed score
spends those seeds on selection; for an unbiased estimate of the shipped
configuration, evaluate it once more on seeds neither stage used.

## What changes with a real agent

The protocol is the same. Three things around it are different:

- **The objective is a subprocess, not a function.** A training run is another
  program, and atune drives it by substituting parameters into its command line
  or environment and reading its output. [Tune any program](../howto/tune-any-program.md)
  is that mechanism, and it does not care what language the agent is in.
- **Fidelity is measured in environment steps.** Declare the resource unit, and
  a successive-halving ladder's rungs mean what an RL practitioner expects them
  to mean rather than "however many times the objective happened to report".
- **Pruning has to survive the noise.** An early prune on a noisy curve throws
  away good configurations. The remedies in the catalogue are a patience
  decorator that suppresses pruning until a trial has genuinely stopped
  improving, and a median pruner that only prunes when the gap exceeds the
  spread of its competitors. Pruning saves no compute inside a multi-seed
  fan: every replicate runs first, then atune reports the per-step aggregate of
  the steps all replicates reached, and the scheduler's decision applies to the
  whole trial.

## Where to go next

| If you want to | Go to |
|---|---|
| The protocol as a recipe rather than a lesson | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
| Stop weak trials early without being fooled by noise | [Prune and schedule](../howto/prune-and-schedule.md) |
| Evolve hyperparameters during training | [Population-based training](../howto/population-based-training.md) |
| Tune an agent written in another language | [Tune any program](../howto/tune-any-program.md) |
| The evidence behind atune's RL choices | [RL evidence](../explanation/rl-evidence.md) |
| Understand what the seeds guarantee | [Determinism](../concepts/determinism.md) |
