#!/usr/bin/env python3
"""Fine-tune a pretrained SSL encoder with a CTC head for ASR."""

from __future__ import annotations

import argparse
from pathlib import Path

from robust_wav2vec2_consistency.data.manifest import read_manifest
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer
from robust_wav2vec2_consistency.models.wav2vec2_ssl import W2v2Config
from robust_wav2vec2_consistency.train.common import TrainConfig
from robust_wav2vec2_consistency.train.finetune_ctc import FinetuneConfig, train_finetune_ctc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ssl-ckpt", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=1000)
    args = ap.parse_args()

    items = read_manifest(Path(args.manifests) / f"{args.split}.jsonl")
    tok = SentencePieceTokenizer(Path(args.tokenizer))

    cfg = FinetuneConfig(
        model=W2v2Config(),
        train=TrainConfig(device=args.device, max_steps=int(args.max_steps)),
        max_seconds=10.0,
    )

    ckpt = train_finetune_ctc(
        items=items,
        tokenizer=tok,
        ssl_ckpt=Path(args.ssl_ckpt),
        run_dir=Path(args.run_dir),
        cfg=cfg,
    )
    print(str(ckpt))


if __name__ == "__main__":
    main()
