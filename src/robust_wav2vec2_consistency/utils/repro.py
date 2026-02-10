from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ReproConfig:
    seed: int = 0
    deterministic: bool = True
    cudnn_benchmark: bool = False


def seed_everything(cfg: ReproConfig) -> None:
    os.environ["PYTHONHASHSEED"] = str(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    # Determinism is best-effort: some ops are nondeterministic on some hardware.
    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Older torch or some backends can throw; keep going.
            pass
    else:
        torch.backends.cudnn.benchmark = bool(cfg.cudnn_benchmark)
