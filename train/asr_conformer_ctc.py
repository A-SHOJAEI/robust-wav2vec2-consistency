#!/usr/bin/env python3
"""Train supervised log-mel Conformer-CTC baseline on a manifest split."""

from __future__ import annotations

import argparse
from pathlib import Path

from robust_wav2vec2_consistency.data.manifest import read_manifest
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer, train_sentencepiece
from robust_wav2vec2_consistency.models.conformer_ctc import ConformerCtcConfig
from robust_wav2vec2_consistency.train.common import TrainConfig
from robust_wav2vec2_consistency.train.supervised_conformer import SupervisedConfig, train_supervised_conformer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=1000)
    args = ap.parse_args()

    manifests = Path(args.manifests)
    items = read_manifest(manifests / f"{args.split}.jsonl")

    tok_dir = Path(args.tokenizer_dir)
    tok_model = tok_dir / "spm.model"
    if not tok_model.exists():
        train_sentencepiece(transcripts=[it.transcript for it in items], out_dir=tok_dir, vocab_size=args.vocab_size)
    tok = SentencePieceTokenizer(tok_model)

    cfg = SupervisedConfig(
        model=ConformerCtcConfig(sample_rate=16000),
        train=TrainConfig(device=args.device, max_steps=args.max_steps),
        sample_rate=16000,
        max_seconds=10.0,
    )

    ckpt = train_supervised_conformer(items=items, tokenizer=tok, run_dir=Path(args.run_dir), cfg=cfg)
    print(str(ckpt))


if __name__ == "__main__":
    main()
