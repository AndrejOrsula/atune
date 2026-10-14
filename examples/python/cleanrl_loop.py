"""CleanRL-style single-file CPU policy-gradient loop; no CleanRL dependency.

This is a small REINFORCE demonstration, not a CleanRL algorithm reproduction
or a learning-quality benchmark. Training and evaluation use separate seeds.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import optuna
import torch
from atune.optuna import to_optuna_study

import atune


def objective(trial: atune.Trial) -> float:
    """Train six short episodes, reporting fixed-seed evaluation returns."""
    seed = trial.replicate_seed % (2**32)
    torch.manual_seed(seed)
    policy = torch.nn.Sequential(
        torch.nn.Linear(4, 16), torch.nn.Tanh(), torch.nn.Linear(16, 2)
    )
    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=trial.suggest_float("learning_rate", 0.001, 0.03, log=True),
    )
    training = gym.make("CartPole-v1", max_episode_steps=100)
    evaluation = gym.make("CartPole-v1", max_episode_steps=100)
    steps = 0
    reward = 0.0
    try:
        for episode in range(6):
            observation, _ = training.reset(seed=(seed + episode) % (2**32))
            log_probs = []
            rewards = []
            done = False
            while not done:
                distribution = torch.distributions.Categorical(
                    logits=policy(torch.as_tensor(observation))
                )
                action = distribution.sample()
                observation, value, terminated, truncated, _ = training.step(
                    int(action.item())
                )
                log_probs.append(distribution.log_prob(action))
                rewards.append(value)
                steps += 1
                done = terminated or truncated
            returns = torch.as_tensor(
                np.cumsum(rewards[::-1])[::-1].copy(), dtype=torch.float32
            )
            loss = -(torch.stack(log_probs) * (returns - returns.mean())).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            observation, _ = evaluation.reset(seed=42)
            reward = 0.0
            done = False
            with torch.no_grad():
                while not done:
                    action = int(policy(torch.as_tensor(observation)).argmax().item())
                    observation, value, terminated, truncated, _ = evaluation.step(
                        action
                    )
                    reward += value
                    done = terminated or truncated
            # --8<-- [start:report]
            # The scheduler compares curves at the same resource boundary.
            # Episodes are the resource unit here; environment steps may differ.
            trial.report(reward, step=episode + 1)
            if trial.should_prune():
                raise atune.Pruned()
            # --8<-- [end:report]
        trial.set_user_attr("environment_steps", steps)
        return reward
    finally:
        evaluation.close()
        training.close()


def main() -> None:
    """Tune three configurations and serialize a temporary Optuna plot."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study = atune.create_study(
        name="cleanrl-loop",
        direction="maximize",
        seed=42,
        resource_unit="episodes",
        scheduler=atune.schedulers.Median(n_startup_trials=1, n_min_trials=1),
    )
    study.optimize(objective, n_trials=3)
    copied = to_optuna_study(study)
    assert len(copied.trials) == 3
    assert study.best_trial is not None
    assert all(
        trial.intermediates and trial.state != "failed" for trial in study.trials
    )
    with tempfile.TemporaryDirectory(prefix="atune-cleanrl-") as directory:
        path = Path(directory) / "history.html"
        optuna.visualization.plot_optimization_history(copied).write_html(path)
        assert path.stat().st_size > 1000
    pruned = sum(trial.state == "pruned" for trial in study.trials)
    assert pruned > 0, "the loop must exercise scheduler pruning"
    print(
        f"cleanrl: trials=3 complete={3 - pruned} pruned={pruned} reports=ok plot=ok backend=cpu"
    )


if __name__ == "__main__":
    main()
