"""ASR dataset for manifest-based training/evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from robust_wav2vec2_consistency.data.manifest import ManifestItem
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer


@dataclass
class AsrBatch:
    wav: torch.Tensor          # [B, max_samples]
    wav_lens: torch.Tensor     # [B]
    tokens: torch.Tensor       # [B, max_tokens]
    token_lens: torch.Tensor   # [B]
    transcript: list[str]      # [B]
    utt_ids: list[str]         # [B]


class ManifestAsrDataset(Dataset):
    """Dataset that returns ManifestItem objects; actual loading happens in get_audio_and_tokens."""

    def __init__(
        self,
        items: list[ManifestItem],
        tokenizer: SentencePieceTokenizer,
        sample_rate: int = 16000,
        max_seconds: float | None = None,
        random_crop: bool = False,
        seed: int = 0,
    ) -> None:
        self.items = items
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.random_crop = random_crop
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> ManifestItem:
        return self.items[idx]

    def get_audio_and_tokens(self, item: ManifestItem) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Load audio and tokenize transcript for the given manifest item."""
        audio, sr = sf.read(item.path, dtype="float32")
        wav = torch.from_numpy(audio).float()

        # Crop or truncate if needed.
        if self.max_seconds is not None:
            max_samples = int(self.max_seconds * sr)
            if wav.shape[0] > max_samples:
                if self.random_crop:
                    start = self.rng.randint(0, wav.shape[0] - max_samples)
                    wav = wav[start : start + max_samples]
                else:
                    wav = wav[:max_samples]

        ids = self.tokenizer.encode(item.transcript)
        token_ids = torch.tensor(ids, dtype=torch.long)

        return wav, token_ids, item.transcript


def collate_asr(rows: list[tuple[str, torch.Tensor, torch.Tensor, str]]) -> AsrBatch:
    """Collate a list of (utt_id, wav, token_ids, transcript) into a padded batch."""
    utt_ids = [r[0] for r in rows]
    wavs = [r[1] for r in rows]
    tokens = [r[2] for r in rows]
    transcripts = [r[3] for r in rows]

    wav_lens = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    token_lens = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)

    wav_padded = pad_sequence(wavs, batch_first=True, padding_value=0.0)
    tok_padded = pad_sequence(tokens, batch_first=True, padding_value=0)

    return AsrBatch(
        wav=wav_padded,
        wav_lens=wav_lens,
        tokens=tok_padded,
        token_lens=token_lens,
        transcript=transcripts,
        utt_ids=utt_ids,
    )
