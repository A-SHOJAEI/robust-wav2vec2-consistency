from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from robust_wav2vec2_consistency.data.manifest import ManifestItem
from robust_wav2vec2_consistency.data.ssl_dataset import ManifestSslDataset, collate_ssl
from robust_wav2vec2_consistency.eval.corruptions import corrupt_waveform
from robust_wav2vec2_consistency.models.wav2vec2_ssl import ConsistencyConfig, W2v2Config, Wav2Vec2Ssl
from robust_wav2vec2_consistency.train.common import TrainConfig, now_s, resolve_device, save_checkpoint, write_run_config


@dataclass(frozen=True)
class SslPretrainConfig:
    model: W2v2Config
    consistency: ConsistencyConfig
    train: TrainConfig
    max_seconds: float = 3.0


def train_ssl_pretrain(
    *,
    items: list[ManifestItem],
    run_dir: Path,
    cfg: SslPretrainConfig,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(run_dir, {
        "kind": "ssl_wav2vec2_pretrain",
        "train": cfg.train.__dict__,
        "model": cfg.model.__dict__,
        "consistency": cfg.consistency.__dict__,
        "max_seconds": cfg.max_seconds,
    })

    device = resolve_device(cfg.train.device)

    ds = ManifestSslDataset(
        items,
        sample_rate=cfg.model.sample_rate,
        max_seconds=cfg.max_seconds,
        random_crop=True,
        seed=0,
    )

    def _collate(man_items: list[ManifestItem]):
        rows = []
        for it in man_items:
            wav = ds.get_audio(it)
            rows.append((it.utt_id, wav))
        return collate_ssl(rows)

    dl = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=_collate,
        drop_last=True,
    )

    model = Wav2Vec2Ssl(cfg.model, cfg.consistency).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    step = 0
    t0 = now_s()
    model.train()

    pbar = tqdm(total=cfg.train.max_steps, desc=f"train:ssl ({run_dir.name})")
    while step < cfg.train.max_steps:
        for batch in dl:
            if step >= cfg.train.max_steps:
                break

            wav = batch.wav.to(device)

            wav2 = None
            if cfg.consistency.view_mode == "corruption_only" and not cfg.consistency.view_corruptions:
                raise ValueError("view_mode=corruption_only requires view_corruptions=true")

            if cfg.consistency.view_corruptions and cfg.consistency.view_mode in ("masking_plus_corruption", "corruption_only"):
                wav2 = corrupt_waveform(wav, sample_rate=cfg.model.sample_rate)

            out = model(wav, step=step, wav_view2=wav2)
            loss = out["loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.grad_clip_norm)
            opt.step()

            if step % cfg.train.log_every == 0:
                pbar.set_postfix(
                    loss=float(loss.detach().cpu().item()),
                    cons=float(out["loss_cons"].cpu().item()),
                )

            step += 1
            pbar.update(1)

    pbar.close()

    ckpt = run_dir / "checkpoints" / "last.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=opt,
        meta={"elapsed_s": now_s() - t0, "steps": step},
    )
    return ckpt
