#!/usr/bin/env python3
"""Build simple WebDataset shards from JSONL manifests.

This is optional (training can read from manifests directly), but it provides a
high-throughput ingestion path for full experiments.

Each sample contains:
- __key__ = utt_id
- wav.pyd = float32 mono waveform @ 16 kHz
- txt = transcript
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torchaudio
import webdataset as wds
from tqdm import tqdm


def _load_audio(path: Path, target_sr: int = 16000) -> np.ndarray:
    import torch

    wav, sr = torchaudio.load(str(path))  # [C, T]
    wav = wav.mean(dim=0, keepdim=True).to(torch.float32)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0).cpu().numpy().astype(np.float32)


def build_shards(*, manifests_dir: Path, out_dir: Path, split: str, shard_size: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / f"{split}.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    samples = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    pattern = str(out_dir / f"{split}-%06d.tar")
    with wds.ShardWriter(pattern, maxcount=shard_size) as sink:
        for row in tqdm(samples, desc=f"wds:{split}"):
            wav = _load_audio(Path(row["path"]))
            sink.write(
                {
                    "__key__": row["utt_id"],
                    "wav.pyd": wav,
                    "txt": row["transcript"],
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard-size", type=int, default=512)
    args = ap.parse_args()

    build_shards(
        manifests_dir=Path(args.manifests),
        out_dir=Path(args.out),
        split=args.split,
        shard_size=args.shard_size,
    )


if __name__ == "__main__":
    main()
