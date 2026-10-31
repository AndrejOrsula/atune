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

    The repository's RL examples (`examples/python/sb3_callback.py` and
    `cleanrl_loop.py`, described in [Training callbacks](../howto/training-callbacks.md))
    need Gymnasium, PyTorch and their training libraries, so this page teaches
    the protocol on something that runs with atune alone, and then says what
    changes when the objective is a real training run.

## Why one seed is not enough

The same code and configuration, trained at the same budget on three seeds,
can return mean scores that differ by a factor of two ([RL evidence](../explanation/rl-evidence.md#one-number-and-what-it-is-not)
has this project's CartPole numbers and their limits). Any two configurations
compared on one seed apiece at that budget are being compared on noise.

## The protocol

atune makes the fix a property of the study rather than something you build
around it. A study declares tune seeds (each trial runs once per seed, and the
sampler ranks an aggregate of the results), disjoint test seeds that the search
never touches, whether trials share their seeds, and the aggregate;
[Use a multi-seed evaluation protocol](../howto/multi-seed-rl-protocol.md#declare-the-protocol)
covers each choice. After the search, a re-evaluation stage runs the best few
trials again on the test seeds. Here is a study with all of that switched on:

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
  improving, and a variance-aware median pruner that only prunes when the gap exceeds the
  spread of its competitors.

## Where to go next

| If you want to | Go to |
|---|---|
| The protocol as a recipe rather than a lesson | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
| Stop weak trials early without being fooled by noise | [Prune and schedule](../howto/prune-and-schedule.md) |
| Evolve hyperparameters during training | [Population-based training](../howto/population-based-training.md) |
| Tune an agent written in another language | [Tune any program](../howto/tune-any-program.md) |
| The evidence behind atune's RL choices | [RL evidence](../explanation/rl-evidence.md) |
| Understand what the seeds guarantee | [Determinism](../concepts/determinism.md) |
