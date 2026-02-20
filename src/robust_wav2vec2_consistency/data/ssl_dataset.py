"""SSL dataset for manifest-based self-supervised pretraining (no labels)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from robust_wav2vec2_consistency.data.manifest import ManifestItem


@dataclass
class SslBatch:
    wav: torch.Tensor       # [B, max_samples]
    wav_lens: torch.Tensor  # [B]
    utt_ids: list[str]      # [B]


class ManifestSslDataset(Dataset):
    """Dataset that returns ManifestItem objects; actual loading in get_audio."""

    def __init__(
        self,
        items: list[ManifestItem],
        sample_rate: int = 16000,
        max_seconds: float | None = None,
        random_crop: bool = False,
        seed: int = 0,
    ) -> None:
        self.items = items
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.random_crop = random_crop
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> ManifestItem:
        return self.items[idx]

    def get_audio(self, item: ManifestItem) -> torch.Tensor:
        """Load and optionally crop audio for the given manifest item."""
        audio, sr = sf.read(item.path, dtype="float32")
        wav = torch.from_numpy(audio).float()

        if self.max_seconds is not None:
            max_samples = int(self.max_seconds * sr)
            if wav.shape[0] > max_samples:
                if self.random_crop:
                    start = self.rng.randint(0, wav.shape[0] - max_samples)
                    wav = wav[start : start + max_samples]
                else:
                    wav = wav[:max_samples]

        return wav


def collate_ssl(rows: list[tuple[str, torch.Tensor]]) -> SslBatch:
    """Collate a list of (utt_id, wav) into a padded batch."""
    utt_ids = [r[0] for r in rows]
    wavs = [r[1] for r in rows]

    wav_lens = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    wav_padded = pad_sequence(wavs, batch_first=True, padding_value=0.0)

    return SslBatch(
        wav=wav_padded,
        wav_lens=wav_lens,
        utt_ids=utt_ids,
    )
