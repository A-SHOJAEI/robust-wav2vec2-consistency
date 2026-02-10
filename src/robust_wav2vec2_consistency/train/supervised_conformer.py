from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from robust_wav2vec2_consistency.data.asr_dataset import ManifestAsrDataset, collate_asr
from robust_wav2vec2_consistency.data.manifest import ManifestItem
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer
from robust_wav2vec2_consistency.models.conformer_ctc import ConformerCtc, ConformerCtcConfig
from robust_wav2vec2_consistency.train.common import TrainConfig, now_s, resolve_device, save_checkpoint, write_run_config


@dataclass(frozen=True)
class SupervisedConfig:
    model: ConformerCtcConfig
    train: TrainConfig
    sample_rate: int = 16000
    max_seconds: float = 3.0


def train_supervised_conformer(
    *,
    items: list[ManifestItem],
    tokenizer: SentencePieceTokenizer,
    run_dir: Path,
    cfg: SupervisedConfig,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(run_dir, {
        "kind": "supervised_conformer_ctc",
        "train": cfg.train.__dict__,
        "model": cfg.model.__dict__,
        "sample_rate": cfg.sample_rate,
        "max_seconds": cfg.max_seconds,
    })

    device = resolve_device(cfg.train.device)
    vocab_size_ctc = tokenizer.vocab_size + 1  # 0 is CTC blank; sp ids are shifted by +1.

    ds = ManifestAsrDataset(
        items,
        tokenizer=tokenizer,
        sample_rate=cfg.sample_rate,
        max_seconds=cfg.max_seconds,
        random_crop=True,
        seed=0,
    )

    def _collate(man_items: list[ManifestItem]):
        rows = []
        for it in man_items:
            wav, ids, tr = ds.get_audio_and_tokens(it)
            rows.append((it.utt_id, wav, ids, tr))
        return collate_asr(rows)

    dl = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=_collate,
        drop_last=True,
    )

    model = ConformerCtc(cfg.model, vocab_size_ctc=vocab_size_ctc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    step = 0
    t0 = now_s()
    model.train()

    pbar = tqdm(total=cfg.train.max_steps, desc=f"train:supervised ({run_dir.name})")
    while step < cfg.train.max_steps:
        for batch in dl:
            if step >= cfg.train.max_steps:
                break

            wav = batch.wav.to(device)
            wav_lens = batch.wav_lens.to(device)

            # Shift to CTC vocab (blank=0).
            targets = (batch.tokens.to(device) + 1).to(torch.long)
            target_lens = batch.token_lens.to(device)

            logits, out_lens = model(wav, wav_lens)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T, B, C]

            loss = ctc(log_probs, targets, out_lens, target_lens)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.grad_clip_norm)
            opt.step()

            if step % cfg.train.log_every == 0:
                pbar.set_postfix(loss=float(loss.detach().cpu().item()))

            step += 1
            pbar.update(1)

    pbar.close()

    ckpt = run_dir / "checkpoints" / "last.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=opt,
        meta={"elapsed_s": now_s() - t0, "steps": step, "vocab_size_ctc": vocab_size_ctc},
    )
    return ckpt
