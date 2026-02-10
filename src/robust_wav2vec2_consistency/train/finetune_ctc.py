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
from robust_wav2vec2_consistency.models.wav2vec2_ssl import W2v2Config, Wav2Vec2Ctc
from robust_wav2vec2_consistency.train.common import TrainConfig, now_s, resolve_device, save_checkpoint, write_run_config


@dataclass(frozen=True)
class FinetuneConfig:
    model: W2v2Config
    train: TrainConfig
    max_seconds: float = 3.0


def load_pretrained_into_ctc(model: Wav2Vec2Ctc, ssl_ckpt: Path) -> None:
    obj = torch.load(str(ssl_ckpt), map_location="cpu")
    state = obj["model"]

    # SSL checkpoint contains Wav2Vec2Ssl modules: feat.*, context.*
    feat_state = {k.replace("feat.", ""): v for k, v in state.items() if k.startswith("feat.")}
    ctx_state = {k.replace("context.", ""): v for k, v in state.items() if k.startswith("context.")}

    missing, unexpected = model.feat.load_state_dict(feat_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading feat: {unexpected}")

    missing, unexpected = model.context.load_state_dict(ctx_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading context: {unexpected}")


def train_finetune_ctc(
    *,
    items: list[ManifestItem],
    tokenizer: SentencePieceTokenizer,
    ssl_ckpt: Path,
    run_dir: Path,
    cfg: FinetuneConfig,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.train.device)
    vocab_size_ctc = tokenizer.vocab_size + 1

    write_run_config(run_dir, {
        "kind": "asr_wav2vec2_ctc_finetune",
        "ssl_ckpt": str(ssl_ckpt),
        "train": cfg.train.__dict__,
        "model": cfg.model.__dict__,
        "max_seconds": cfg.max_seconds,
    })

    ds = ManifestAsrDataset(
        items,
        tokenizer=tokenizer,
        sample_rate=cfg.model.sample_rate,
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

    model = Wav2Vec2Ctc(cfg.model, vocab_size_ctc=vocab_size_ctc).to(device)
    load_pretrained_into_ctc(model, ssl_ckpt)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    step = 0
    t0 = now_s()
    model.train()

    pbar = tqdm(total=cfg.train.max_steps, desc=f"train:finetune ({run_dir.name})")
    while step < cfg.train.max_steps:
        for batch in dl:
            if step >= cfg.train.max_steps:
                break

            wav = batch.wav.to(device)
            wav_lens = batch.wav_lens.to(device)
            targets = (batch.tokens.to(device) + 1).to(torch.long)
            target_lens = batch.token_lens.to(device)

            logits, out_lens = model(wav, wav_lens)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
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
