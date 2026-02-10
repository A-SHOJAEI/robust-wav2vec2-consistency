from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def add_noise_at_snr(wav: torch.Tensor, snr_db: torch.Tensor | float) -> torch.Tensor:
    """Add white noise to reach a target SNR in dB.

    wav: [B, T] float32
    """
    eps = 1e-8
    sig_pow = wav.pow(2).mean(dim=1, keepdim=True).clamp_min(eps)
    snr_db_t = snr_db if isinstance(snr_db, torch.Tensor) else torch.tensor(float(snr_db), device=wav.device)
    snr = 10.0 ** (snr_db_t / 10.0)
    if snr.dim() == 0:
        snr = snr.view(1, 1)
    elif snr.dim() == 1:
        snr = snr.view(-1, 1)
    noise_pow = sig_pow / snr
    noise = torch.randn_like(wav) * noise_pow.sqrt()
    return (wav + noise).clamp(-1.0, 1.0)


def _random_ir(batch: int, *, max_len: int, device: torch.device) -> torch.Tensor:
    # Simple exponentially decaying noise impulse response.
    t = torch.arange(max_len, device=device).float()
    decay = torch.exp(-t / (max_len / 6.0))
    ir = torch.randn((batch, max_len), device=device) * decay
    ir[:, 0] += 1.0
    ir = ir / (ir.abs().sum(dim=1, keepdim=True) + 1e-8)
    return ir


def apply_reverb(wav: torch.Tensor, ir_len: int = 256) -> torch.Tensor:
    """Apply a lightweight synthetic reverb via 1D convolution."""
    B, T = wav.shape
    ir = _random_ir(B, max_len=ir_len, device=wav.device).unsqueeze(1)  # [B, 1, L]
    x = wav.unsqueeze(1)  # [B, 1, T]

    # Grouped conv: one IR per sample.
    x = x.reshape(1, B, T)
    ir = ir.reshape(B, 1, ir_len)
    y = F.conv1d(x, ir, groups=B, padding=ir_len - 1)
    y = y.reshape(B, -1)[:, :T]
    return y.clamp(-1.0, 1.0)


def codec_sim(wav: torch.Tensor, downsample_factor: int = 2, bits: int = 8) -> torch.Tensor:
    """Very rough codec simulation: downsample/upsample + uniform quantization."""
    B, T = wav.shape
    x = wav
    # Downsample by striding, then linear interpolate back.
    x_ds = x[:, ::downsample_factor]
    x_us = F.interpolate(x_ds.unsqueeze(1), size=T, mode="linear", align_corners=False).squeeze(1)

    # Quantize.
    q_levels = float(2**bits - 1)
    x_q = torch.round((x_us + 1.0) * 0.5 * q_levels) / q_levels
    x_q = x_q * 2.0 - 1.0
    return x_q.clamp(-1.0, 1.0)


def corrupt_waveform(wav: torch.Tensor, *, sample_rate: int = 16000) -> torch.Tensor:
    """Stochastic corruption used for view construction in SSL.

    Uses a mix of:
    - additive noise at random SNR
    - light synthetic reverb
    - rough codec simulation
    """
    # Note: keep it purely torch so it can run on GPU.
    B, _T = wav.shape

    # Randomly choose corruption per sample.
    choice = torch.randint(0, 3, (B,), device=wav.device)
    out = wav.clone()

    # Noise
    snr_db = torch.empty((B,), device=wav.device).uniform_(5.0, 30.0)
    noise_mask = choice == 0
    if noise_mask.any():
        out[noise_mask] = add_noise_at_snr(out[noise_mask], snr_db[noise_mask])

    # Reverb
    reverb_mask = choice == 1
    if reverb_mask.any():
        out[reverb_mask] = apply_reverb(out[reverb_mask], ir_len=256)

    # Codec
    codec_mask = choice == 2
    if codec_mask.any():
        out[codec_mask] = codec_sim(out[codec_mask], downsample_factor=2, bits=8)

    return out
