from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torchaudio


@dataclass(frozen=True)
class ConformerCtcConfig:
    n_mels: int = 80
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400

    d_model: int = 144
    num_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 288
    conv_kernel: int = 31
    dropout: float = 0.1


class ConformerCtc(nn.Module):
    def __init__(self, cfg: ConformerCtcConfig, vocab_size_ctc: int):
        super().__init__()
        self.cfg = cfg

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            power=2.0,
            center=True,
            pad_mode="reflect",
        )

        self.conformer = torchaudio.models.Conformer(
            input_dim=cfg.n_mels,
            num_heads=cfg.num_heads,
            ffn_dim=cfg.ffn_dim,
            num_layers=cfg.num_layers,
            depthwise_conv_kernel_size=cfg.conv_kernel,
            dropout=cfg.dropout,
        )
        self.proj = nn.Linear(cfg.n_mels, vocab_size_ctc)

    def forward(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # wav: [B, T]
        with torch.no_grad():
            feats = self.mel(wav)  # [B, n_mels, frames]
            feats = torch.clamp(feats, min=1e-10)
            feats = feats.log()  # log-mel
        x = feats.transpose(1, 2)  # [B, frames, n_mels]

        # Frame lengths must match torchaudio's STFT framing.
        #
        # With center=True, stft pads by n_fft//2 on both sides, so the number of
        # frames is:
        #   1 + floor((wav_len + 2*pad - n_fft) / hop_length)
        # Using floor(wav_len / hop_length) underestimates by 1 when wav_len is
        # an exact multiple of hop_length, which can break Conformer's padding
        # mask shape checks.
        pad = self.cfg.n_fft // 2
        out_lens = torch.div(
            wav_lens + 2 * pad - self.cfg.n_fft,
            self.cfg.hop_length,
            rounding_mode="floor",
        ) + 1
        out_lens = torch.clamp(out_lens, min=0, max=x.size(1))
        y, y_lens = self.conformer(x, out_lens)
        logits = self.proj(y)  # [B, frames, C]
        y_lens = torch.clamp(y_lens, min=0, max=logits.size(1))
        return logits, y_lens
