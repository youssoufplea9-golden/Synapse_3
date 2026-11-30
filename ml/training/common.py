"""Shared training utilities: seeding, device, AMP, early stopping, batch-size probing."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        return f"cuda:{p.name} ({p.total_memory / 2**30:.1f} GiB)"
    return "cpu"


class EarlyStopping:
    def __init__(self, patience: int = 6, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad = -float("inf"), 0

    def step(self, metric: float) -> bool:
        """Returns True when `metric` is a new best."""
        if metric > self.best + self.min_delta:
            self.best, self.bad = metric, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience


def make_scaler(device):
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def auto_batch_size(step_fn, candidates, device, cpu_default=8, headroom=True):
    """Largest candidate whose full train step fits in GPU memory (one step of headroom kept)."""
    if device.type != "cuda":
        return cpu_default
    cands = sorted(candidates, reverse=True)
    for i, bs in enumerate(cands):
        try:
            step_fn(bs)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return cands[min(i + 1, len(cands) - 1)] if headroom and i + 1 < len(cands) else bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return cands[-1]


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def plot_history(history, keys, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for k in keys:
        ax.plot([h["epoch"] for h in history], [h[k] for h in history], label=k)
    ax.set_xlabel("epoch")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
