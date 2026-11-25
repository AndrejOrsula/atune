# Tuning an RL agent

Training results vary across random seeds, so a single-seed search can select a
configuration that was merely lucky. This tutorial demonstrates atune's
multi-seed protocol and held-out re-evaluation.

!!! note "The example is a stand-in"
    The runnable example is a deterministic objective whose optimum shifts by
    seed, not an RL agent. Real training examples use Gymnasium, PyTorch and
    training libraries; see [Training callbacks](../howto/training-callbacks.md).

## Why one seed is not enough

Scores can vary sharply across seeds. Comparing configurations on one seed
each confounds quality with noise. The project's [CartPole results](../explanation/rl-evidence.md#one-number-and-what-it-is-not)
show the measured variation and its limits.

## The protocol

Declare tune seeds, disjoint test seeds, a replicate aggregate and whether
trials share tune seeds. atune ranks trials by their tune aggregate, then
re-evaluates the best candidates on held-out test seeds. See the
[multi-seed protocol](../howto/multi-seed-rl-protocol.md#declare-the-protocol).

This example uses three tune seeds, two test seeds, the interquartile mean,
paired tune seeds and re-evaluates the top ten:

{{ code_block("multiseed", section="study") }}

## The objective

{{ code_block("multiseed", section="objective") }}

The objective derives variation from the replicate seed atune provides and
makes that seed shift the optimum. This keeps both language examples
reproducible and makes tune and test rankings meaningfully different.

## Run it, and read the gap table

From the repository root, run either:

```sh
cargo run -p atune --example multiseed
```

or, in the active virtual environment from [Install](install.md), after
building the Python wheel with
`maturin develop --release -m crates/atune_py/Cargo.toml`:

```sh
python examples/python/multiseed.py
```

The output reports both rankings and the tune-to-test gaps. In the sample run,
trial 0 ranks first on tune seeds, while trial 56 ranks best on held-out seeds.
The gap exposes configurations whose tune score did not carry over.

## Reading the answer

Re-evaluation does not replace the study's objective values, so `best_trial`
remains tune-ranked. Use the re-evaluation report's best entry for the
test-ranked choice. Because test seeds influence selection, evaluate the chosen
configuration on fresh seeds when estimating its final performance.

## What changes with a real agent

- **Objective:** run training as a subprocess, passing parameters and reading
  results; see [Tune any program](../howto/tune-any-program.md).
- **Fidelity:** report environment steps so scheduler rungs represent training
  progress.
- **Pruning:** delay decisions or account for variance; see
  [Prune and schedule](../howto/prune-and-schedule.md).

## Where to go next

| If you want to | Go to |
|---|---|
| Use the protocol as a recipe | [Multi-seed RL protocol](../howto/multi-seed-rl-protocol.md) |
| Stop weak trials early | [Prune and schedule](../howto/prune-and-schedule.md) |
| Evolve parameters during training | [Population-based training](../howto/population-based-training.md) |
| Tune an agent in another language | [Tune any program](../howto/tune-any-program.md) |
| Read the evidence | [RL evidence](../explanation/rl-evidence.md) |
| Understand seed guarantees | [Determinism](../concepts/determinism.md) |
