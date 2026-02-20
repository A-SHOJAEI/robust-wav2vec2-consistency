"""JSONL manifest reader and ManifestItem dataclass."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestItem:
    utt_id: str
    path: str
    sr: int
    n_samples: int
    transcript: str
    split: str


def read_manifest(path: Path) -> list[ManifestItem]:
    """Read a JSONL manifest file into a list of ManifestItem."""
    items: list[ManifestItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                ManifestItem(
                    utt_id=obj["utt_id"],
                    path=obj["path"],
                    sr=int(obj["sr"]),
                    n_samples=int(obj["n_samples"]),
                    transcript=obj["transcript"],
                    split=obj.get("split", ""),
                )
            )
    return items
