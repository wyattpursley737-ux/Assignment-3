import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Any

import numpy as np
import torch

from .config import settings

def set_global_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_run_dir(base: str = "runs") -> str:
    os.makedirs(base, exist_ok=True)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, run_id)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "media"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    return run_dir

def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) == 0:
        return x
    window = max(1, int(window))
    if len(x) < window:
        return np.array([np.mean(x)], dtype=float)
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="valid")

def epsilon_by_step(step: int) -> float:
    s = max(0, int(step))
    frac = min(1.0, s / float(settings.eps_decay_steps))
    return float(settings.eps_start + frac * (settings.eps_end - settings.eps_start))

def write_run_config(run_dir: str, extra: dict | None = None) -> None:
    cfg = asdict(settings)
    cfg["run_dir"] = run_dir
    if extra:
        cfg.update(extra)
    save_json(os.path.join(run_dir, "run_config.json"), cfg)

def torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
