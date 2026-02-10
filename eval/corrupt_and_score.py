#!/usr/bin/env python3
"""Corrupt audio at various SNR levels and compute WER for a CTC model checkpoint.

This mirrors the plan's robustness evaluation step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robust_wav2vec2_consistency.data.manifest import read_manifest
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer
from robust_wav2vec2_consistency.eval.asr_eval import EvalConfig, evaluate_ctc_model, load_w2v2_ctc_checkpoint
from robust_wav2vec2_consistency.models.wav2vec2_ssl import W2v2Config
from robust_wav2vec2_consistency.utils.io import write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--snr-levels", nargs="+", type=float, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    tok = SentencePieceTokenizer(Path(args.tokenizer))
    vocab_size_ctc = tok.vocab_size + 1

    model_cfg = W2v2Config()
    model = load_w2v2_ctc_checkpoint(Path(args.ckpt), model_cfg=model_cfg, vocab_size_ctc=vocab_size_ctc)

    out = {"ckpt": args.ckpt, "splits": {}, "snr_levels": args.snr_levels}

    for split in args.splits:
        items = read_manifest(Path(args.manifests) / f"{split}.jsonl")
        split_out = {}
        for snr in args.snr_levels:
            split_out[str(snr)] = evaluate_ctc_model(
                model=model,
                items=items,
                tokenizer=tok,
                sample_rate=model_cfg.sample_rate,
                cfg=EvalConfig(device=args.device),
                snr_db=float(snr),
            )
        out["splits"][split] = split_out

    write_json(Path(args.out), out)


if __name__ == "__main__":
    main()
