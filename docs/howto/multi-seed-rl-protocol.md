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
- **`n_test_seeds`** — held-out seeds, disjoint from the tuning ones. Nothing tunes
  on these.
- **the aggregator** (`aggregate=`) — how replicates collapse to one number:
  `"iqm"` (interquartile mean, `Iqm` in Rust) discards the extremes;
  `"mean_minus_std"` (`MeanMinusStd`) penalises variance directly; `"mean"`
  and `"median"` are the obvious ones. (The CLI flag spells the second
  `mean-minus-std`.)
- **the pairing** (`pairing=`) — whether trials share tuning seeds
  (`"paired"`/`Paired`, the default) or draw independent ones. Paired is a
  variance-reduction trick: comparing two configurations on the *same* seeds
  removes the seed's contribution from the comparison.

Your objective does not change shape. It is called once per replicate and returns
one number; the fan and the aggregation happen around it.

## Re-evaluate on held-out seeds

Tuning-set performance is optimistic by construction — you selected on it. The
held-out seeds are what tell you how much of your improvement was real — the
listing above already ends with the call: `study.reevaluate(objective, k)`.

`reevaluate` takes the top *k* trials by tuning score, runs them on the test
seeds, and reports both numbers. The **gap** between them is the interesting
output. A small gap means the tuning ranking generalises. A large one means you
overfit the tuning seeds, and the honest response is more seeds per trial rather
than a different sampler.

Re-ranking on the test seeds can change the winner — in the example it does. That
is the protocol working: the tuning-best and the held-out-best are different
trials, and the second is the one you should report.

## Make the example actually show something

Two ways to build a multi-seed setup that runs correctly and demonstrates nothing.
Both were hit while writing this project's own example.

**The seed must interact with the configuration.** Under paired seeding the tuning
seeds are common across trials, so noise that depends on the seed *alone* adds the
same offset to every trial's aggregate — every overfit gap identical, and the
held-out ranking a carbon copy of the tuning ranking. Measured: all ten
re-evaluation entries reported the same gap to the last digit. Real noise interacts
with the configuration — a learning rate that is good on one initialisation and bad
on another — so a demonstration has to as well.

**Derive the noise from the seed atune hands you, not from a global generator.** A
process-global random number generator that nothing seeds is not reproducible even
in one language, and two languages' generators never agree. The example mixes the
replicate seed arithmetically, which is why its Rust and Python arms agree
bit-for-bit.

## What it costs

Multiplicatively more compute: `n_seeds` replicates per trial, plus
`n_test_seeds × k` for the re-evaluation. Three tuning seeds turn a 100-trial study
into 300 evaluations.

That is the price of a comparison that means something, and it is cheaper than the
alternative — which is not "one seed per trial" but "one seed per trial, plus
however long you spend chasing an improvement that was noise". If the budget is
genuinely fixed, fewer trials with three seeds beats more trials with one on a
noisy objective.

## Next

- [Tuning an RL agent](../tutorial/tuning-an-rl-agent.md) — the tutorial walk
  through this protocol.
- [Determinism](../concepts/determinism.md) — how replicate seeds are derived, and
  why each stream is independent.
- [Population-based training](population-based-training.md) — the other RL-shaped
  feature, and a different answer to the same noise.
