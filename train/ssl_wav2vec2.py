#!/usr/bin/env python3
"""Train Wav2Vec2-style SSL pretraining with optional consistency regularization."""

from __future__ import annotations

import argparse
from pathlib import Path

from robust_wav2vec2_consistency.data.manifest import read_manifest
from robust_wav2vec2_consistency.models.wav2vec2_ssl import ConsistencyConfig, W2v2Config
from robust_wav2vec2_consistency.train.common import TrainConfig
from robust_wav2vec2_consistency.train.ssl_pretrain import SslPretrainConfig, train_ssl_pretrain


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=1000)

    ap.add_argument("--consistency-lambda", type=float, default=0.0)
    ap.add_argument(
        "--view-mode",
        default="masking_plus_corruption",
        choices=["masking_only", "masking_plus_corruption", "corruption_only"],
    )
    ap.add_argument("--view-corruptions", action="store_true")
    ap.add_argument("--mask-schedule", default="fixed", choices=["fixed", "linear_warmup"])
    args = ap.parse_args()

    manifests = Path(args.manifests)
    items = read_manifest(manifests / f"{args.split}.jsonl")

    model_cfg = W2v2Config()
    cons_cfg = ConsistencyConfig(
        consistency_lambda=float(args.consistency_lambda),
        view_mode=str(args.view_mode),
        view_corruptions=bool(args.view_corruptions),
        mask_schedule=str(args.mask_schedule),
    )

    cfg = SslPretrainConfig(
        model=model_cfg,
        consistency=cons_cfg,
        train=TrainConfig(device=args.device, max_steps=int(args.max_steps)),
        max_seconds=10.0,
    )

    ckpt = train_ssl_pretrain(items=items, run_dir=Path(args.run_dir), cfg=cfg)
    print(str(ckpt))


if __name__ == "__main__":
    main()
