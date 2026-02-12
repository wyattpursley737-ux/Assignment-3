import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym

from .config import settings
from .utils import (
    set_global_seeds,
    make_run_dir,
    write_run_config,
    epsilon_by_step,
    torch_device,
    moving_average,
)
from .replay_buffer import ReplayBuffer
from .agent_dqn import DQNAgent
from .evaluate import evaluate_and_save


def train(run_dir: str | None = None) -> str:
    if run_dir is None:
        run_dir = make_run_dir()

    write_run_config(run_dir, extra={"algorithm": "DQN"})
    set_global_seeds(settings.seed)

    device = torch_device()

    env = gym.make(settings.environment_id)
    obs, _ = env.reset(seed=settings.seed)

    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    agent = DQNAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        lr=settings.learning_rate,
        gamma=settings.gamma,
        device=device,
    )
    buffer = ReplayBuffer(capacity=settings.replay_capacity, obs_dim=obs_dim)

    rows = []
    episode_return = 0.0
    episode_len = 0
    episode_idx = 0

    t0 = time.time()

    for step in range(1, settings.total_env_steps + 1):
        epsilon = epsilon_by_step(step)

        action = agent.act(obs, epsilon=epsilon)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)

        buffer.add(obs, action, reward, next_obs, done)

        episode_return += float(reward)
        episode_len += 1
        obs = next_obs

        if done:
            episode_idx += 1
            rows.append({
                "episode": episode_idx,
                "env_step": step,
                "episode_return": episode_return,
                "episode_len": episode_len,
                "epsilon": epsilon,
                "loss": np.nan,
            })
            obs, _ = env.reset(seed=settings.seed + episode_idx)
            episode_return = 0.0
            episode_len = 0

        if buffer.size >= settings.min_replay_size and (step % settings.train_every_steps == 0):
            batch = buffer.sample(settings.batch_size)
            out = agent.update(batch, grad_clip_norm=settings.grad_clip_norm)

            if len(rows) > 0 and np.isnan(rows[-1]["loss"]):
                rows[-1]["loss"] = out.loss
            else:
                rows.append({
                    "episode": np.nan,
                    "env_step": step,
                    "episode_return": np.nan,
                    "episode_len": np.nan,
                    "epsilon": epsilon,
                    "loss": out.loss,
                })

        if step % settings.target_update_every_steps == 0:
            agent.sync_target()

        if step % settings.eval_every_steps == 0:
            evaluate_and_save(
                run_dir=run_dir,
                agent=agent,
                env_id=settings.environment_id,
                seed=settings.seed + 123,
                episodes=settings.eval_episodes,
                global_step=step,
                save_montage=(step == settings.eval_every_steps),
            )

    env.close()

    df = pd.DataFrame(rows)
    metrics_path = os.path.join(run_dir, "train_metrics.csv")
    df.to_csv(metrics_path, index=False)

    plot_dir = os.path.join(run_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    ep_df = df.dropna(subset=["episode_return"]).copy()
    returns = ep_df["episode_return"].to_numpy(dtype=float)
    ma = moving_average(returns, settings.moving_avg_window)

    plt.figure(figsize=(10, 4))
    plt.plot(ep_df["episode"].to_numpy(), returns, alpha=0.35, label="Episode return")
    if len(returns) >= settings.moving_avg_window and len(ma) > 1:
        plt.plot(
            ep_df["episode"].to_numpy()[settings.moving_avg_window - 1:],
            ma,
            linewidth=2.0,
            label=f"Moving avg ({settings.moving_avg_window})",
        )
    plt.title(f"{settings.app_name} (DQN) Training Episode Returns")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "training_return.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(10, 4))
    step_vals = df["env_step"].dropna().to_numpy(dtype=int)
    eps_vals = df["epsilon"].dropna().to_numpy(dtype=float)
    plt.plot(step_vals, eps_vals)
    plt.title("Exploration Schedule (Epsilon vs Env Steps)")
    plt.xlabel("Env step")
    plt.ylabel("Epsilon")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "epsilon.png"), dpi=160)
    plt.close()

    loss_df = df.dropna(subset=["loss"]).copy()
    plt.figure(figsize=(10, 4))
    plt.plot(loss_df["env_step"].to_numpy(dtype=int), loss_df["loss"].to_numpy(dtype=float))
    plt.title("DQN Training Loss (Huber)")
    plt.xlabel("Env step")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "loss.png"), dpi=160)
    plt.close()

    log_path = os.path.join(run_dir, "logs", "run_log.txt")
    elapsed = time.time() - t0
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=== RL Training Run Log ===\n")
        f.write(f"App: {settings.app_name}\n")
        f.write(f"Env: {settings.environment_id}\n")
        f.write("Algorithm: DQN\n")
        f.write(f"Seed: {settings.seed}\n")
        f.write(f"Total env steps: {settings.total_env_steps}\n")
        f.write(f"Replay capacity: {settings.replay_capacity}\n")
        f.write(f"Min replay size: {settings.min_replay_size}\n")
        f.write(f"Batch size: {settings.batch_size}\n")
        f.write(f"Gamma: {settings.gamma}\n")
        f.write(f"Learning rate: {settings.learning_rate}\n")
        f.write(f"Target update every (steps): {settings.target_update_every_steps}\n")
        f.write(f"Eval every (steps): {settings.eval_every_steps}\n")
        f.write(f"Elapsed seconds: {elapsed:.2f}\n")
        f.write("\nArtifacts:\n")
        f.write(f"- train_metrics.csv: {metrics_path}\n")
        f.write(f"- plots/: {plot_dir}\n")

    print("=== TRAIN COMPLETE ===")
    print(f"Run directory: {run_dir}")
    print(f"Training metrics: {metrics_path}")
    print(f"Plots: {plot_dir}")
    print(f"Run log: {log_path}")

    return run_dir


if __name__ == "__main__":
    train()
