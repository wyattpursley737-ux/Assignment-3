import os
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

from .utils import save_json

def _save_frame_montage(frames: list[np.ndarray], out_path: str, ncols: int = 4) -> None:
    if len(frames) == 0:
        return
    frames = frames[:16]
    n = len(frames)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))

    plt.figure(figsize=(ncols * 3, nrows * 3))
    for i, fr in enumerate(frames, start=1):
        ax = plt.subplot(nrows, ncols, i)
        ax.imshow(fr)
        ax.axis("off")
        ax.set_title(f"t={i}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def evaluate_and_save(
    run_dir: str,
    agent,
    env_id: str,
    seed: int,
    episodes: int,
    global_step: int,
    save_montage: bool = True,
) -> dict:
    try:
        env = gym.make(env_id, render_mode="rgb_array")
    except Exception as e:
        raise RuntimeError(
            "Failed to create the environment with render_mode='rgb_array'. "
            "Install pygame and retry: pip install pygame==2.5.2"
        ) from e

    returns = []
    lengths = []
    montage_frames: list[np.ndarray] = []

    for ep in range(int(episodes)):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        ep_len = 0

        while not done:
            action = agent.act(obs, epsilon=0.0)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            ep_ret += float(reward)
            ep_len += 1

            if save_montage and ep == 0 and len(montage_frames) < 16:
                frame = env.render()
                if frame is not None:
                    montage_frames.append(frame)

        returns.append(ep_ret)
        lengths.append(ep_len)

    env.close()

    metrics = {
        "global_step": int(global_step),
        "eval_episodes": int(episodes),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "episode_len_mean": float(np.mean(lengths)),
    }

    eval_path = os.path.join(run_dir, "eval_metrics.json")
    save_json(eval_path, metrics)

    if save_montage:
        media_dir = os.path.join(run_dir, "media")
        os.makedirs(media_dir, exist_ok=True)
        montage_path = os.path.join(media_dir, "eval_frames_montage.png")
        _save_frame_montage(montage_frames, montage_path, ncols=4)

    print("=== EVAL ===", metrics)
    return metrics
