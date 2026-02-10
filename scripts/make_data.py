#!/usr/bin/env python3
"""Entry-point for data preparation.

- dataset=smoke: generate a tiny synthetic dataset under data/smoke.
- dataset=librispeech: download OpenSLR LibriSpeech tarballs with checksum verification,
  extract, and build manifests.

This keeps `make all` fast while still implementing real LibriSpeech ingestion.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["smoke", "librispeech"], required=True)
    ap.add_argument("--root", default="data")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    if args.dataset == "smoke":
        from smoke_data import build_smoke_dataset

        build_smoke_dataset(root / "smoke")
        return

    if args.dataset == "librispeech":
        from download_openslr_librispeech import download_and_extract
        from prepare_librispeech_manifests import build_manifests

        ls_root = root / "LibriSpeech"
        download_and_extract(
            root=root,
            splits=["train-clean-100", "dev-clean", "dev-other", "test-clean", "test-other"],
            base_url="https://www.openslr.org/resources/12",
        )
        build_manifests(root=ls_root, out_dir=root / "manifests")
        return


if __name__ == "__main__":
    main()
