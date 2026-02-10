from __future__ import annotations

import re
from typing import Iterable

import torch


def greedy_ctc_decode(
    logits: torch.Tensor,
    out_lens: torch.Tensor,
    *,
    blank_id: int = 0,
) -> list[list[int]]:
    """Greedy CTC decode to token-id sequences (still in model's vocab).

    logits: [B, T, C]
    out_lens: [B]

    Returns list of sequences of token ids (including >=1; blank filtered).
    """
    pred = torch.argmax(logits, dim=-1)  # [B, T]
    out: list[list[int]] = []

    for b in range(pred.size(0)):
        T = int(out_lens[b].item())
        seq = pred[b, :T].tolist()
        collapsed: list[int] = []
        prev = None
        for t in seq:
            if t == prev:
                continue
            prev = t
            if t == blank_id:
                continue
            collapsed.append(int(t))
        out.append(collapsed)

    return out


_ws_re = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = _ws_re.sub(" ", s)
    return s


def shift_from_ctc_vocab(ids: Iterable[int]) -> list[int]:
    # Our training uses SentencePiece ids shifted by +1 to reserve 0 for CTC blank.
    out = []
    for i in ids:
        j = int(i) - 1
        if j >= 0:
            out.append(j)
    return out
