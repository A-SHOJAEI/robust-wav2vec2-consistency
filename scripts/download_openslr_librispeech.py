#!/usr/bin/env python3
"""Download LibriSpeech tarballs from OpenSLR with checksum verification.

OpenSLR provides `checksum.md5` listing expected MD5 hashes for each tarball.
We download that file first, then verify each downloaded archive.

Features:
- Single-stream downloads (OpenSLR can throttle parallelism)
- Resume support via HTTP Range when server supports it
- MD5 verification using OpenSLR checksum file
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm


@dataclass(frozen=True)
class FileSpec:
    name: str
    url: str
    md5: str | None


_SPLIT_TO_TARBALL = {
    "train-clean-100": "train-clean-100.tar.gz",
    "dev-clean": "dev-clean.tar.gz",
    "dev-other": "dev-other.tar.gz",
    "test-clean": "test-clean.tar.gz",
    "test-other": "test-other.tar.gz",
}


def _parse_checksum_md5(text: str) -> dict[str, str]:
    # checksum.md5 format typically: '<md5>  <filename>'
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{32})\s+\*?(.+)$", line)
        if not m:
            continue
        md5, fname = m.group(1).lower(), m.group(2).strip()
        out[os.path.basename(fname)] = md5
    return out


def _md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _download_with_resume(url: str, dst: Path, timeout_s: int = 30) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    headers = {}
    mode = "wb"
    existing = dst.stat().st_size if dst.exists() else 0
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, stream=True, headers=headers, timeout=timeout_s) as r:
        if r.status_code == 416:
            return
        r.raise_for_status()

        # If we attempted a ranged request but the server ignored it (200 OK),
        # restart from scratch to avoid corrupting the file via appending.
        if existing > 0 and mode == "ab" and r.status_code == 200 and "Content-Range" not in r.headers:
            existing = 0
            mode = "wb"

        total = r.headers.get("Content-Length")
        total_i = int(total) if total is not None else None
        if mode == "ab" and total_i is not None:
            total_i += existing

        pbar = tqdm(total=total_i, unit="B", unit_scale=True, desc=dst.name)
        if existing:
            pbar.update(existing)

        with dst.open(mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                pbar.update(len(chunk))
        pbar.close()


def download_and_extract(*, root: Path, splits: Iterable[str], base_url: str) -> None:
    root.mkdir(parents=True, exist_ok=True)

    checksum_url = f"{base_url.rstrip('/')}/checksum.md5"
    checksum_path = root / "checksum.md5"
    _download_with_resume(checksum_url, checksum_path)
    md5_map = _parse_checksum_md5(checksum_path.read_text(encoding="utf-8", errors="replace"))

    archives_dir = root / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    specs: list[FileSpec] = []
    for split in splits:
        if split not in _SPLIT_TO_TARBALL:
            raise ValueError(f"Unknown split: {split}")
        tar_name = _SPLIT_TO_TARBALL[split]
        url = f"{base_url.rstrip('/')}/{tar_name}"
        specs.append(FileSpec(name=tar_name, url=url, md5=md5_map.get(tar_name)))

    for spec in specs:
        dst = archives_dir / spec.name
        if dst.exists() and spec.md5 is not None:
            got = _md5_file(dst)
            if got == spec.md5:
                # Already downloaded and verified.
                pass
            else:
                _download_with_resume(spec.url, dst)
        else:
            _download_with_resume(spec.url, dst)

        if spec.md5 is not None:
            got = _md5_file(dst)
            if got != spec.md5:
                raise RuntimeError(f"MD5 mismatch for {dst.name}: expected {spec.md5}, got {got}")
        else:
            print(f"[warn] No MD5 found in checksum.md5 for {spec.name}; skipping verification")

        # Archives contain a top-level `LibriSpeech/` directory, so extract into `root`
        # to end up with `${root}/LibriSpeech/...`.
        out_dir = root
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(path=out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["train-clean-100", "dev-clean", "dev-other", "test-clean", "test-other"],
    )
    ap.add_argument("--base-url", default="https://www.openslr.org/resources/12")
    args = ap.parse_args()

    download_and_extract(root=Path(args.root), splits=args.splits, base_url=args.base_url)


if __name__ == "__main__":
    main()
