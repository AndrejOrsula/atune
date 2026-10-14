"""Tiny CPU Lightning regression study with an atune validation callback.

Install the wheel and the adoption/callback requirement locks; run this file.
No logger, checkpoint, GPU, network dataset, or active display is used.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import lightning.pytorch as pl
import optuna
import torch
from atune.optuna import to_optuna_study
from torch.utils.data import DataLoader, TensorDataset

import atune


# --8<-- [start:callback]
class AtuneValidation(pl.Callback):
    """Report validation loss at epoch boundaries; propagate pruning."""

    def __init__(self, trial: atune.Trial) -> None:
        self.trial = trial
        self.value = float("inf")

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, module: pl.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        self.value = float(trainer.callback_metrics["val_loss"].item())
        # report itself raises atune.Pruned when the scheduler stops the trial.
        self.trial.report(self.value, step=trainer.current_epoch + 1)
        if self.trial.should_prune():
            raise atune.Pruned()


# --8<-- [end:callback]
class Regression(pl.LightningModule):
    """One linear layer, trained on a deterministic synthetic dataset."""

    def __init__(self, learning_rate: float) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.learning_rate = learning_rate

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        return torch.nn.functional.mse_loss(self.layer(x), y)

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        x, y = batch
        self.log("val_loss", torch.nn.functional.mse_loss(self.layer(x), y))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=self.learning_rate)


def main() -> None:
    """Run three small trials and serialize an Optuna history plot."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.linspace(-1.0, 1.0, 64).reshape(-1, 1)
    data = TensorDataset(x, 2.0 * x + 0.5)
    loader = DataLoader(data, batch_size=16, shuffle=False, num_workers=0)
    study = atune.create_study(
        name="lightning-callback",
        seed=42,
        direction="minimize",
        sampler=atune.samplers.Grid({"learning_rate": [0.1, 0.001, 0.01]}),
        scheduler=atune.schedulers.Median(n_startup_trials=1, n_min_trials=1),
        resource_unit="epochs",
    )

    def objective(trial: atune.Trial) -> float:
        pl.seed_everything(trial.replicate_seed % (2**32), workers=True)
        callback = AtuneValidation(trial)
        model = Regression(
            trial.suggest_categorical("learning_rate", [0.1, 0.001, 0.01])
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=3,
            deterministic=True,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            callbacks=[callback],
        )
        trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
        return callback.value

    study.optimize(objective, n_trials=3)
    copied = to_optuna_study(study)
    assert len(copied.trials) == 3
    assert study.best_trial is not None
    assert all(
        trial.intermediates and trial.state != "failed" for trial in study.trials
    )
    with tempfile.TemporaryDirectory(prefix="atune-lightning-") as directory:
        path = Path(directory) / "history.html"
        optuna.visualization.plot_optimization_history(copied).write_html(path)
        assert path.stat().st_size > 1000
    pruned = sum(trial.state == "pruned" for trial in study.trials)
    assert pruned > 0, "the callback must exercise scheduler pruning"
    print(
        f"lightning: trials=3 complete={3 - pruned} pruned={pruned} reports=ok plot=ok backend=cpu"
    )


if __name__ == "__main__":
    main()
