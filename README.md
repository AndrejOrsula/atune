<div align="center">

# atune

**Hyperparameter optimization for Rust, Python and any program.**

<img src="docs/assets/hyperparameter-search.svg" width="100%" alt="atune tuning the thermostat example: eight trials run at a time, samples gather where the loss is low, and the room settles at 21 °C as the best loss falls.">

[Browser demo](https://andrejorsula.github.io/atune/latest/demo/) · [User guide](https://andrejorsula.github.io/atune/) · [Examples](examples/)

</div>

## Install

Python 3.10+, built from source with Rust until the PyPI release:

```sh
pip install "atune @ git+https://github.com/AndrejOrsula/atune#subdirectory=crates/atune_py"
```

Rust 1.92+:

```sh
cargo add atune
```

The `atune` command on Linux and macOS:

```sh
curl -LsSf https://github.com/AndrejOrsula/atune/releases/latest/download/install.sh | sh
```

The `atune` command on Windows (PowerShell):

```powershell
irm https://github.com/AndrejOrsula/atune/releases/latest/download/install.ps1 | iex
```

## Python

```python
import math

import atune


def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    layers = trial.suggest_int("layers", 1, 8)
    return (math.log10(lr) + 3) ** 2 + (layers - 4) ** 2  # your validation loss


study = atune.create_study(sampler=atune.samplers.Tpe(), seed=42)
study.optimize(objective, n_trials=50)
print(study.best_params)  # {'layers': 4, 'lr': 0.000997...}
```

### Coming from Optuna?

Change one import and your Optuna code runs on atune, no Optuna install needed:

```python
import atune.optuna as optuna  # instead of: import optuna

study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=50)  # same objective, same result as above
```

Unsupported calls fall back to Optuna when installed ([migration guide](https://andrejorsula.github.io/atune/latest/howto/migrate-from-optuna/)).

## Rust

```rust
use std::sync::Arc;

use atune::{Budget, Result, Scale, Study, StudyConfig, Tpe};

fn main() -> Result<()> {
    let study = Study::builder()
        .sampler(Arc::new(Tpe::default()))
        .budget(Budget::new_with_trials(50))
        .create(StudyConfig::new("demo").with_seed(42))?;

    study.optimize(|trial| {
        let lr = trial.suggest_f64("lr", 1e-5..=1e-1, Scale::Log)?;
        let layers = trial.suggest_int("layers", 1..=8, Scale::Linear)?;
        let loss = (lr.log10() + 3.0).powi(2) + (layers as f64 - 4.0).powi(2); // your validation loss
        Ok(loss.into())
    })?;

    for (name, value) in &study.best_trial()?.expect("a completed trial").params {
        println!("{name} = {value}"); // layers = 4, lr = 0.000997...
    }
    Ok(())
}
```

## Command line

Tune any program that prints its score last, like this
[thermostat simulation](examples/cli/thermostat.sh):

```sh
atune run --study thermostat.atj --trials 100 --parallel 8 \
  --param 'kp=uniform(0.05, 1.0)' --param 'ki=loguniform(1e-4, 1e-1)' \
  -- ./examples/cli/thermostat.sh --kp={kp} --ki={ki}
atune best --study thermostat.atj
```

More in the [CLI examples](examples/cli/tune_a_script.md).
