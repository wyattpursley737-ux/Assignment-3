from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    app_name: str = "PoleMaster"
    environment_id: str = "CartPole-v1"

    seed: int = 42

    total_env_steps: int = 80_000
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    replay_capacity: int = 100_000
    min_replay_size: int = 2_000

    target_update_every_steps: int = 1_000
    train_every_steps: int = 1
    grad_clip_norm: float = 10.0

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 40_000

    eval_every_steps: int = 10_000
    eval_episodes: int = 20

    moving_avg_window: int = 50

settings = Settings()
