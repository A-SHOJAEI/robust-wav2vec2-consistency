"""SentencePiece tokenizer wrapper for CTC ASR."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import sentencepiece as spm


@dataclass(frozen=True)
class SentencePiecePaths:
    model: Path
    vocab: Path


class SentencePieceTokenizer:
    """Thin wrapper around sentencepiece.SentencePieceProcessor."""

    def __init__(self, model_path: Path) -> None:
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(str(model_path))

    @property
    def vocab_size(self) -> int:
        return self._sp.GetPieceSize()

    def encode(self, text: str) -> list[int]:
        return self._sp.EncodeAsIds(text)

    def decode(self, ids: list[int]) -> str:
        return self._sp.DecodeIds(ids)


def train_sentencepiece(
    *,
    transcripts: Sequence[str],
    out_dir: Path,
    vocab_size: int = 64,
    model_type: str = "unigram",
) -> SentencePiecePaths:
    """Train a SentencePiece model from a list of transcripts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for t in transcripts:
            f.write(t.strip() + "\n")
        corpus_path = f.name

    prefix = str(out_dir / "spm")
    spm.SentencePieceTrainer.Train(
        input=corpus_path,
        model_prefix=prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        pad_id=3,
        character_coverage=1.0,
        num_threads=1,
        hard_vocab_limit=False,
    )

    return SentencePiecePaths(
        model=out_dir / "spm.model",
        vocab=out_dir / "spm.vocab",
    )
