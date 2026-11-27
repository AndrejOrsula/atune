# Tuning an RL agent

Use multiple seeds to tune, then re-evaluate candidates on held-out seeds.

!!! note "The example is a stand-in"
    The runnable example is a deterministic objective whose optimum shifts by
    seed, not an RL agent. Real training examples use Gymnasium, PyTorch and
    training libraries; see [Training callbacks](../howto/training-callbacks.md).

<a id="why-one-seed-is-not-enough"></a>

## Why use multiple seeds

Two runs with the same settings can score differently. Compare configurations
across several seeds. [RL research](../explanation/rl-evidence.md#what-the-literature-establishes)
explains how seed selection affects the result.

## The protocol

Declare tune and disjoint test seeds, a replicate aggregate, and whether trials
share tune seeds. atune ranks trials by their tune aggregate, then re-evaluates
the best candidates on held-out test seeds. See the
[multi-seed protocol](../howto/multi-seed-rl-protocol.md#declare-the-protocol).

The example uses three tune seeds, two test seeds, the interquartile mean,
paired tune seeds and re-evaluates the top ten:

{{ code_block("multiseed", section="study") }}

## The objective

{{ code_block("multiseed", section="objective") }}

The replicate seed shifts the optimum. Both language examples are reproducible,
but tune and test rankings differ.

## Run it and read the gap table

Run from the repository root:

```sh
cargo run -p atune --example multiseed
```

or, in the active virtual environment from [Install](install.md), after
building the Python wheel with
`maturin develop --release -m crates/atune_py/Cargo.toml`:

```sh
python examples/python/multiseed.py
```

The output shows both rankings and the tune-to-test gaps. Trial 0 ranks first on
tune seeds; trial 56 ranks best on held-out seeds. The gap shows which tune
scores did not carry over.

<a id="reading-the-answer"></a>

## Choose from the result

Re-evaluation leaves the study's objective values unchanged, so `best_trial`
remains tune-ranked. Use the report's best entry for the test-ranked choice.
Since test seeds influence selection, evaluate that configuration on fresh
seeds to estimate final performance.

## What changes with a real agent

- **Objective:** run training as a subprocess, passing parameters and reading
  results; see [Tune any program](../howto/tune-any-program.md).
- **Fidelity:** report environment steps so scheduler rungs represent training
  progress.
- **Pruning:** delay decisions or account for variance; see
  [Prune and schedule](../howto/prune-and-schedule.md).

## Where to go next

For mid-run parameter changes, try [population-based training](../howto/population-based-training.md).
For repeatability across workers, see [Determinism](../concepts/determinism.md).
