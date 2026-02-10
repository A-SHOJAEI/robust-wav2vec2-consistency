from __future__ import annotations

import json
import math
import random
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SmokeExample:
    utt_id: str
    wav_path: Path
    sr: int
    n_samples: int
    transcript: str
    split: str


def _write_wav_mono_16bit(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _sine(sr: int, seconds: float, freq: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)


def _examples(root: Path) -> Iterable[SmokeExample]:
    sr = 16_000
    vocab = ["yes", "no", "up", "down", "left", "right", "stop", "go"]

    # Small and deterministic.
    rng = random.Random(0)

    def mk(split: str, n: int) -> list[SmokeExample]:
        out: list[SmokeExample] = []
        for i in range(n):
            utt_id = f"{split}-{i:04d}"
            transcript = " ".join(rng.choices(vocab, k=rng.randint(1, 3)))

            # Make audio correlated with token count a bit (so the model sees structure).
            seconds = 0.6 + 0.2 * len(transcript.split())
            base = _sine(sr, seconds, freq=220.0 + 30.0 * i)
            noise = (rng.random() * 0.02) * np.random.default_rng(i).standard_normal(base.shape).astype(np.float32)
            audio = base + noise

            wav_path = root / "audio" / split / f"{utt_id}.wav"
            _write_wav_mono_16bit(wav_path, audio, sr)

            out.append(
                SmokeExample(
                    utt_id=utt_id,
                    wav_path=wav_path,
                    sr=sr,
                    n_samples=int(audio.shape[0]),
                    transcript=transcript,
                    split=split,
                )
            )
        return out

    for ex in mk("train", 32):
        yield ex
    for ex in mk("dev", 8):
        yield ex
    for ex in mk("test", 8):
        yield ex


def build_smoke_dataset(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)

    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[SmokeExample]] = {"train": [], "dev": [], "test": []}
    for ex in _examples(root):
        by_split[ex.split].append(ex)

    for split, items in by_split.items():
        out_path = manifest_dir / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for ex in items:
                f.write(
                    json.dumps(
                        {
                            "utt_id": ex.utt_id,
                            "path": str(ex.wav_path.resolve()),
                            "sr": ex.sr,
                            "n_samples": ex.n_samples,
                            "transcript": ex.transcript,
                            "split": split,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )

    meta = {
        "dataset": "smoke",
        "sr": 16000,
        "splits": {k: len(v) for k, v in by_split.items()},
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
