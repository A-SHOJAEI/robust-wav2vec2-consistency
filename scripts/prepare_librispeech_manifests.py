#!/usr/bin/env python3
"""Build JSONL manifests from an extracted LibriSpeech tree.

Produces JSONL lines:
{utt_id, path, sr, n_samples, transcript, split}

LibriSpeech transcript files are `*.trans.txt` with lines:
<utt_id> <TRANSCRIPT...>

Audio files are FLAC: <utt_id>.flac
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
from tqdm import tqdm


_SPLIT_DIRS = {
    "train-clean-100": "train-clean-100",
    "dev-clean": "dev-clean",
    "dev-other": "dev-other",
    "test-clean": "test-clean",
    "test-other": "test-other",
}


def _iter_transcripts(split_root: Path):
    for p in split_root.rglob("*.trans.txt"):
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                yield parts[0], parts[1]


def build_manifests(*, root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, dirname in _SPLIT_DIRS.items():
        split_root = root / dirname
        if not split_root.exists():
            continue

        out_path = out_dir / f"{split}.jsonl"
        n = 0
        with out_path.open("w", encoding="utf-8") as out:
            items = list(_iter_transcripts(split_root))
            for utt_id, transcript in tqdm(items, desc=f"manifest:{split}"):
                flac_path = split_root / utt_id.split("-")[0] / utt_id.split("-")[1] / f"{utt_id}.flac"
                if not flac_path.exists():
                    # Fallback to a search (rare).
                    matches = list(split_root.rglob(f"{utt_id}.flac"))
                    if not matches:
                        continue
                    flac_path = matches[0]

                info = sf.info(str(flac_path))
                sr = int(info.samplerate)
                n_samples = int(info.frames)

                out.write(
                    json.dumps(
                        {
                            "utt_id": utt_id,
                            "path": str(flac_path.resolve()),
                            "sr": sr,
                            "n_samples": n_samples,
                            "transcript": transcript,
                            "split": split,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                n += 1

        if n == 0:
            out_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to extracted data/LibriSpeech")
    ap.add_argument("--out", required=True, help="Output dir for JSONL manifests")
    args = ap.parse_args()

    build_manifests(root=Path(args.root), out_dir=Path(args.out))


if __name__ == "__main__":
    main()
