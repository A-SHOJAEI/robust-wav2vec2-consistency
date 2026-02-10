from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class W2v2Config:
    sample_rate: int = 16000

    # Feature encoder
    conv_channels: int = 128
    conv_kernel: int = 10
    conv_stride: int = 5

    # Context network
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    ff_dim: int = 256
    dropout: float = 0.1

    # Quantizer
    codebook_size: int = 320
    gumbel_temp: float = 2.0

    # Masking
    mask_prob: float = 0.5
    mask_length: int = 10

    # Loss weights
    contrastive_temp: float = 0.1
    diversity_weight: float = 0.1


@dataclass(frozen=True)
class ConsistencyConfig:
    consistency_lambda: float = 0.0
    view_mode: str = "masking_plus_corruption"  # masking_only|masking_plus_corruption|corruption_only
    mask_schedule: str = "fixed"  # fixed|linear_warmup
    mask_prob_start: float = 0.1
    mask_prob_end: float = 0.5
    mask_warmup_steps: int = 1000

    view_corruptions: bool = True


class ConvFeatureEncoder(nn.Module):
    def __init__(self, cfg: W2v2Config):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Sequential(
            nn.Conv1d(1, cfg.conv_channels, kernel_size=cfg.conv_kernel, stride=cfg.conv_stride, padding=cfg.conv_kernel // 2),
            nn.GELU(),
            nn.Conv1d(cfg.conv_channels, cfg.d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, T]
        x = wav.unsqueeze(1)  # [B, 1, T]
        x = self.conv(x)  # [B, d_model, L]
        return x.transpose(1, 2)  # [B, L, d_model]


class TransformerContext(nn.Module):
    def __init__(self, cfg: W2v2Config):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.enc(x))


class GumbelCodebook(nn.Module):
    def __init__(self, d_model: int, codebook_size: int, temp: float):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.temp = float(temp)
        self.to_logits = nn.Linear(d_model, self.codebook_size)
        self.codebook = nn.Embedding(self.codebook_size, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize x.

        Returns:
        - q: [B, L, d]
        - probs: [B, L, K] (soft assignment probabilities)
        """
        logits = self.to_logits(x)
        probs = F.softmax(logits, dim=-1)
        # Straight-through Gumbel softmax.
        g = F.gumbel_softmax(logits, tau=self.temp, hard=True, dim=-1)
        q = torch.matmul(g, self.codebook.weight)  # [B, L, d]
        return q, probs

    def perplexity(self, probs: torch.Tensor) -> torch.Tensor:
        # probs: [B, L, K]
        avg = probs.mean(dim=(0, 1))
        ent = -(avg * (avg + 1e-8).log()).sum()
        return torch.exp(ent)


def _compute_mask_prob(cons_cfg: ConsistencyConfig, base_mask_prob: float, step: int) -> float:
    if cons_cfg.mask_schedule == "fixed":
        return float(base_mask_prob)
    if cons_cfg.mask_schedule == "linear_warmup":
        s = min(max(step, 0), int(cons_cfg.mask_warmup_steps))
        t = 0.0 if cons_cfg.mask_warmup_steps <= 0 else (s / float(cons_cfg.mask_warmup_steps))
        return float(cons_cfg.mask_prob_start + t * (cons_cfg.mask_prob_end - cons_cfg.mask_prob_start))
    raise ValueError(f"Unknown mask_schedule: {cons_cfg.mask_schedule}")


def compute_time_mask(batch: int, length: int, mask_prob: float, mask_length: int, device: torch.device) -> torch.Tensor:
    """Compute a boolean mask [B, L] with contiguous spans."""
    if length <= 0:
        return torch.zeros((batch, 0), dtype=torch.bool, device=device)
    mask = torch.zeros((batch, length), dtype=torch.bool, device=device)
    n_mask = max(1, int(mask_prob * length / max(1, mask_length)))

    for b in range(batch):
        starts = torch.randint(low=0, high=max(1, length), size=(n_mask,), device=device)
        for s in starts.tolist():
            e = min(length, s + mask_length)
            mask[b, s:e] = True
    return mask


class Wav2Vec2Ssl(nn.Module):
    def __init__(self, cfg: W2v2Config, cons_cfg: ConsistencyConfig):
        super().__init__()
        self.cfg = cfg
        self.cons_cfg = cons_cfg

        self.feat = ConvFeatureEncoder(cfg)
        self.context = TransformerContext(cfg)
        self.quant = GumbelCodebook(cfg.d_model, cfg.codebook_size, cfg.gumbel_temp)

        self.mask_emb = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.mask_emb, mean=0.0, std=0.02)

        # Predict a code distribution from context outputs.
        self.code_pred = nn.Linear(cfg.d_model, cfg.codebook_size)

    def forward_view(
        self,
        wav: torch.Tensor,
        *,
        step: int,
        force_mask_shared: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.feat(wav)  # [B, L, d]
        q, q_probs = self.quant(z)

        mask_prob = _compute_mask_prob(self.cons_cfg, self.cfg.mask_prob, step)
        if force_mask_shared is None:
            mask = compute_time_mask(
                batch=z.size(0),
                length=z.size(1),
                mask_prob=mask_prob,
                mask_length=self.cfg.mask_length,
                device=z.device,
            )
        else:
            mask = force_mask_shared

        z_masked = z.clone()
        z_masked[mask] = self.mask_emb
        c = self.context(z_masked)

        code_logits = self.code_pred(c)
        code_probs = F.softmax(code_logits, dim=-1)

        return {
            "z": z,
            "q": q,
            "q_probs": q_probs,
            "c": c,
            "mask": mask,
            "code_probs": code_probs,
        }

    def contrastive_loss(self, c: torch.Tensor, q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # c, q: [B, L, d], mask: [B, L]
        B, L, D = c.shape
        masked_idx = mask.view(-1).nonzero(as_tuple=False).squeeze(1)
        if masked_idx.numel() == 0:
            return c.new_tensor(0.0)

        c_m = c.reshape(B * L, D)[masked_idx]  # [M, D]
        q_m = q.reshape(B * L, D)[masked_idx]  # [M, D]

        c_m = F.normalize(c_m, dim=-1)
        q_m = F.normalize(q_m, dim=-1)

        # Negatives: sample from other timesteps in batch.
        all_q = F.normalize(q.reshape(B * L, D), dim=-1)
        neg_idx = torch.randint(low=0, high=B * L, size=(masked_idx.numel(), 64), device=c.device)
        neg = all_q[neg_idx]  # [M, N, D]

        pos = (c_m * q_m).sum(dim=-1, keepdim=True)  # [M, 1]
        neg_s = torch.einsum("md,mnd->mn", c_m, neg)  # [M, N]
        logits = torch.cat([pos, neg_s], dim=1) / self.cfg.contrastive_temp
        targets = torch.zeros((logits.size(0),), dtype=torch.long, device=c.device)
        return F.cross_entropy(logits, targets)

    def diversity_loss(self, q_probs: torch.Tensor) -> torch.Tensor:
        perp = self.quant.perplexity(q_probs)
        K = float(self.cfg.codebook_size)
        # Lower is better; 0 when perplexity==K.
        return (K - perp) / K

    def consistency_loss(self, p1: torch.Tensor, p2: torch.Tensor, mask_union: torch.Tensor) -> torch.Tensor:
        # p*: [B, L, K], mask_union: [B, L]
        idx = mask_union.view(-1).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return p1.new_tensor(0.0)

        p1f = p1.view(-1, p1.size(-1))[idx]
        p2f = p2.view(-1, p2.size(-1))[idx]

        # Symmetric KL.
        kl12 = (p1f * ((p1f + 1e-8).log() - (p2f + 1e-8).log())).sum(dim=-1)
        kl21 = (p2f * ((p2f + 1e-8).log() - (p1f + 1e-8).log())).sum(dim=-1)
        return 0.5 * (kl12.mean() + kl21.mean())

    def forward(self, wav: torch.Tensor, *, step: int, wav_view2: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # Standard Wav2Vec2 SSL baseline (no consistency) uses a single masking view.
        # When lambda==0 and the caller provides no second view, we compute a single-view loss.
        if self.cons_cfg.consistency_lambda == 0.0 and wav_view2 is None and self.cons_cfg.view_mode == "masking_only":
            v = self.forward_view(wav, step=step, force_mask_shared=None)
            loss_contrast = self.contrastive_loss(v["c"], v["q"], v["mask"])
            loss_div = self.diversity_loss(v["q_probs"])
            loss = loss_contrast + self.cfg.diversity_weight * loss_div
            return {
                "loss": loss,
                "loss_contrast": loss_contrast.detach(),
                "loss_div": loss_div.detach(),
                "loss_cons": loss.detach().new_tensor(0.0),
            }

        # Determine whether masks should be shared for view construction ablation.
        shared_mask = None
        if self.cons_cfg.view_mode == "corruption_only":
            # Stochasticity from waveform corruption only: share mask.
            tmp = self.feat(wav)
            shared_mask = compute_time_mask(
                batch=tmp.size(0),
                length=tmp.size(1),
                mask_prob=_compute_mask_prob(self.cons_cfg, self.cfg.mask_prob, step),
                mask_length=self.cfg.mask_length,
                device=tmp.device,
            )

        v1 = self.forward_view(wav, step=step, force_mask_shared=shared_mask)

        # If no second view provided, reuse wav (masking-only view). For masking-only: no corruption.
        wav2 = wav if wav_view2 is None else wav_view2
        v2 = self.forward_view(wav2, step=step, force_mask_shared=shared_mask)

        loss_contrast = 0.5 * (
            self.contrastive_loss(v1["c"], v1["q"], v1["mask"]) + self.contrastive_loss(v2["c"], v2["q"], v2["mask"])
        )
        loss_div = 0.5 * (self.diversity_loss(v1["q_probs"]) + self.diversity_loss(v2["q_probs"]))

        mask_union = v1["mask"] | v2["mask"]
        loss_cons = self.consistency_loss(v1["code_probs"], v2["code_probs"], mask_union)

        loss = loss_contrast + self.cfg.diversity_weight * loss_div + self.cons_cfg.consistency_lambda * loss_cons

        return {
            "loss": loss,
            "loss_contrast": loss_contrast.detach(),
            "loss_div": loss_div.detach(),
            "loss_cons": loss_cons.detach(),
        }


class Wav2Vec2Ctc(nn.Module):
    def __init__(self, cfg: W2v2Config, vocab_size_ctc: int):
        super().__init__()
        self.cfg = cfg
        self.feat = ConvFeatureEncoder(cfg)
        self.context = TransformerContext(cfg)
        self.proj = nn.Linear(cfg.d_model, vocab_size_ctc)

    def forward(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.feat(wav)
        c = self.context(z)
        logits = self.proj(c)  # [B, L, C]

        # Rough length after conv stack: conv1 stride + conv2 stride 2.
        stride_total = self.cfg.conv_stride * 2
        out_lens = torch.div(wav_lens, stride_total, rounding_mode="floor")
        out_lens = torch.clamp(out_lens, min=0, max=logits.size(1))
        return logits, out_lens
