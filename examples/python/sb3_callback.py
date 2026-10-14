"""Tiny CPU Stable-Baselines3 PPO study on CartPole-v1, with atune pruning."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gymnasium as gym
import optuna
import torch
from atune.optuna import to_optuna_study
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

import atune


# --8<-- [start:callback]
class AtuneEvaluation(BaseCallback):
    """Evaluate a separate, seeded environment every 256 training steps."""

    def __init__(self, trial: atune.Trial, evaluation: gym.Env, seed: int) -> None:
        super().__init__()
        self.trial = trial
        self.evaluation = evaluation
        self.seed = seed
        self.reward = 0.0

    def _on_step(self) -> bool:
        if self.num_timesteps % 256 == 0:
            self.evaluation.reset(seed=self.seed)
            self.reward, _ = evaluate_policy(
                self.model,
                self.evaluation,
                n_eval_episodes=2,
                deterministic=True,
            )
            self.trial.report(self.reward, step=self.num_timesteps)
            if self.trial.should_prune():
                raise atune.Pruned()
        return True


# --8<-- [end:callback]
def main() -> None:
    """Run a 2,048-step maximum budget and save a temporary history plot."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study = atune.create_study(
        name="sb3-callback",
        direction="maximize",
        seed=42,
        sampler=atune.samplers.Grid({"learning_rate": [0.001, 0.003, 0.01, 0.03]}),
        scheduler=atune.schedulers.Median(n_startup_trials=1, n_min_trials=1),
    )

    def objective(trial: atune.Trial) -> float:
        seed = trial.replicate_seed % (2**32)
        training = Monitor(gym.make("CartPole-v1", max_episode_steps=100))
        evaluation = Monitor(gym.make("CartPole-v1", max_episode_steps=100))
        try:
            callback = AtuneEvaluation(trial, evaluation, seed)
            model = PPO(
                "MlpPolicy",
                training,
                device="cpu",
                seed=seed,
                verbose=0,
                learning_rate=trial.suggest_categorical(
                    "learning_rate", [0.001, 0.003, 0.01, 0.03]
                ),
                n_steps=64,
                batch_size=64,
                n_epochs=2,
                policy_kwargs={"net_arch": [16]},
            )
            model.learn(total_timesteps=512, callback=callback)
            return callback.reward
        finally:
            evaluation.close()
            training.close()

    study.optimize(objective, n_trials=4)
    copied = to_optuna_study(study)
    assert len(copied.trials) == 4
    assert study.best_trial is not None
    assert all(
        trial.intermediates and trial.state != "failed" for trial in study.trials
    )
    with tempfile.TemporaryDirectory(prefix="atune-sb3-") as directory:
        path = Path(directory) / "history.html"
        optuna.visualization.plot_optimization_history(copied).write_html(path)
        assert path.stat().st_size > 1000
    pruned = sum(trial.state == "pruned" for trial in study.trials)
    assert pruned > 0, "the callback must exercise scheduler pruning"
    print(
        f"sb3: trials=4 complete={4 - pruned} pruned={pruned} reports=ok plot=ok backend=cpu"
    )


if __name__ == "__main__":
    main()
