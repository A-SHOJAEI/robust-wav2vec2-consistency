from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from jiwer import wer
from torch.utils.data import DataLoader
from tqdm import tqdm

from robust_wav2vec2_consistency.data.asr_dataset import ManifestAsrDataset, collate_asr
from robust_wav2vec2_consistency.data.manifest import ManifestItem
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer
from robust_wav2vec2_consistency.eval.ctc_decode import greedy_ctc_decode, normalize_text, shift_from_ctc_vocab
from robust_wav2vec2_consistency.eval.corruptions import add_noise_at_snr
from robust_wav2vec2_consistency.models.conformer_ctc import ConformerCtc, ConformerCtcConfig
from robust_wav2vec2_consistency.models.wav2vec2_ssl import W2v2Config, Wav2Vec2Ctc
from robust_wav2vec2_consistency.train.common import resolve_device


@dataclass(frozen=True)
class EvalConfig:
    device: str = "cpu"
    batch_size: int = 4
    num_workers: int = 0
    max_seconds: float | None = 5.0


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _collate_for_eval(ds: ManifestAsrDataset, man_items: list[ManifestItem]):
    rows = []
    for it in man_items:
        wav, ids, tr = ds.get_audio_and_tokens(it)
        rows.append((it.utt_id, wav, ids, tr))
    return collate_asr(rows)


@torch.inference_mode()
def evaluate_ctc_model(
    *,
    model: torch.nn.Module,
    items: list[ManifestItem],
    tokenizer: SentencePieceTokenizer,
    sample_rate: int,
    cfg: EvalConfig,
    snr_db: float | None = None,
) -> dict[str, Any]:
    device = resolve_device(cfg.device)
    model = model.to(device)
    model.eval()

    ds = ManifestAsrDataset(
        items,
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        max_seconds=cfg.max_seconds,
        random_crop=False,
        seed=0,
    )

    dl = DataLoader(
        items,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=lambda batch: _collate_for_eval(ds, batch),
        drop_last=False,
    )

    refs: list[str] = []
    hyps: list[str] = []

    for batch in tqdm(dl, desc="eval", leave=False):
        wav = batch.wav.to(device)
        wav_lens = batch.wav_lens.to(device)

        if snr_db is not None:
            wav = add_noise_at_snr(wav, float(snr_db))

        logits, out_lens = model(wav, wav_lens)
        seqs = greedy_ctc_decode(logits, out_lens)

        for i, seq in enumerate(seqs):
            sp_ids = shift_from_ctc_vocab(seq)
            hyp = tokenizer.decode(sp_ids) if sp_ids else ""
            ref = batch.transcript[i]
            refs.append(normalize_text(ref))
            hyps.append(normalize_text(hyp))

    score = float(wer(refs, hyps)) if refs else 1.0
    return {"wer": score, "n": len(refs)}


def load_conformer_checkpoint(ckpt_path: Path, model_cfg: ConformerCtcConfig, vocab_size_ctc: int) -> ConformerCtc:
    obj = torch.load(str(ckpt_path), map_location="cpu")
    model = ConformerCtc(model_cfg, vocab_size_ctc=vocab_size_ctc)
    model.load_state_dict(obj["model"], strict=True)
    return model


def load_w2v2_ctc_checkpoint(ckpt_path: Path, model_cfg: W2v2Config, vocab_size_ctc: int) -> Wav2Vec2Ctc:
    obj = torch.load(str(ckpt_path), map_location="cpu")
    model = Wav2Vec2Ctc(model_cfg, vocab_size_ctc=vocab_size_ctc)
    model.load_state_dict(obj["model"], strict=True)
    return model
