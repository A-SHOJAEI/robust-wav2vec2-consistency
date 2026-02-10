from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from robust_wav2vec2_consistency.utils.io import write_json


@dataclass(frozen=True)
class TrainConfig:
    device: str = "cpu"  # cpu|cuda
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 4
    num_workers: int = 0
    max_steps: int = 10
    grad_clip_norm: float = 1.0
    log_every: int = 1


def resolve_device(device: str) -> torch.device:
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(path: Path, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj: dict[str, Any] = {
        "model": model.state_dict(),
        "meta": meta,
    }
    if optimizer is not None:
        obj["optimizer"] = optimizer.state_dict()
    torch.save(obj, path)


def now_s() -> float:
    return time.time()


def write_run_config(run_dir: Path, cfg: dict[str, Any]) -> None:
    write_json(run_dir / "config.json", cfg)
