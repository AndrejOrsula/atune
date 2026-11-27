# Sampler, scheduler and storage catalog

A sampler chooses what to try. An optional scheduler manages running trials.
Storage keeps the results. Each study uses one sampler and one storage backend.
You can also [write your own sampler](../extending/sampler.md).

Entries marked **always** need no extra feature. Enable other features in your
dependency declaration.

```toml
[dependencies]
atune = { version = "0.1", features = ["gp", "sqlite"] }
```

<!-- Begin auto-generated catalog -->

## Samplers

A sampler chooses the next point. The default is `Random`.

| Type | Path | Feature | What it does |
|---|---|---|---|
| `Carbs` | `atune::sampler::Carbs` | `carbs` | CARBS — a cost-aware Bayesian-optimization `Sampler`. |
| `Cmaes` | `atune::sampler::Cmaes` | `cmaes` | The Covariance Matrix Adaptation Evolution Strategy. |
| `Dehb` | `atune::sampler::Dehb` | always | Differential-Evolution Hyperband: a stateful DE sampler over a Hyperband fidelity schedule. |
| `GpEi` | `atune::sampler::GpEi` | `gp` | The Gaussian-process sampler with the numerically-stable logEI acquisition. |
| `Grid` | `atune::sampler::Grid` | always | Walks every point of a finite space, once each, in a fixed order. |
| `Nsga2` | `atune::sampler::Nsga2` | always | The elitist non-dominated sorting genetic algorithm (NSGA-II) as a `Sampler`. |
| `Nsga3` | `atune::sampler::Nsga3` | always | The reference-point-based many-objective genetic algorithm (NSGA-III) as a `Sampler`. |
| `Qmc` | `atune::sampler::Qmc` | always | A quasi-random Sobol or Halton sampler. |
| `Random` | `atune::sampler::Random` | always | Samples every parameter independently and uniformly over its support. |
| `Tpe` | `atune::sampler::Tpe` | always | A Tree-structured Parzen Estimator sampler. |

## Schedulers

A scheduler decides whether a trial continues, is pruned or paused, or forks. The default is `NopScheduler`, which never stops a trial.

| Type | Path | Feature | What it does |
|---|---|---|---|
| `AshaPruner` | `atune::scheduler::AshaPruner` | always | The asynchronous successive-halving pruner. |
| `FreezeThaw` | `atune::scheduler::FreezeThaw` | always | The freeze-thaw scheduler: pause many, extrapolate, resume the promising few. |
| `HyperbandPruner` | `atune::scheduler::HyperbandPruner` | always | Asynchronous Hyperband: a fan of `AshaPruner` brackets over one ladder. |
| `MedianPruner` | `atune::scheduler::MedianPruner` | always | Median / percentile stopping. |
| `NopScheduler` | `atune::scheduler::NopScheduler` | always | Lets every trial run to completion. |
| `Patient` | `atune::scheduler::Patient` | always | A decorator that delays an inner scheduler's prune until a trial has stopped improving. |
| `Pb2` | `atune::scheduler::Pb2` | `pb2` | PB2: population-based training with a **time-varying GP-UCB** explore step. |
| `Pbt` | `atune::scheduler::Pbt` | always | Population-based training: exploit-and-explore at a fixed interval — the guide's [population-based training](../howto/population-based-training.md) runs one end to end. |
| `WilcoxonPruner` | `atune::scheduler::WilcoxonPruner` | always | A statistical pruner: prune a trial that is significantly worse than the incumbent under a paired Wilcoxon signed-rank test. |

## Storage backends

Use memory for one process, SQLite for durable local studies, JournalStorage to share across processes, or RemoteStorage with `atune serve`.

| Type | Path | Feature | What it does |
|---|---|---|---|
| `JournalStorage` | `atune::storage::JournalStorage` | `system` | A resumable study shared between processes without a server. |
| `MemStorage` | `atune::storage::MemStorage` | always | The reference in-memory `crate::storage::Storage` backend, with `RwLock`-guarded state and copy-on-write reads. |
| `RemoteStorage` | `atune::storage::RemoteStorage` | `remote` | A network `atune_core::storage::Storage` that talks to an `atune serve` process. |
| `SqliteStorage` | `atune::storage::SqliteStorage` | `sqlite` | A `atune_core::storage::Storage` backend over a single `SQLite` database. |

<!-- End auto-generated catalog -->
