from __future__ import annotations

import torch


def normalized_attention_guidance(
    positive: torch.Tensor,
    negative: torch.Tensor,
    phi: float,
    tau: float,
    alpha: float,
) -> torch.Tensor:
    """NAG equations 7-10, with norms evaluated in float32.

    ``positive`` and ``negative`` are attention outputs produced from the same
    image query and image K/V. Only their text context is different.
    """
    if positive.shape != negative.shape:
        raise ValueError(
            f"NAG attention shapes must match, got {tuple(positive.shape)} and {tuple(negative.shape)}"
        )

    dtype = positive.dtype
    z_pos = positive.float()
    z_neg = negative.float()

    guided = z_pos + float(phi) * (z_pos - z_neg)
    eps = torch.finfo(torch.float32).eps
    pos_norm = z_pos.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    guided_norm = guided.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    ratio = guided_norm / pos_norm
    normalized = guided * (ratio.clamp_max(float(tau)) / ratio)
    refined = float(alpha) * normalized + (1.0 - float(alpha)) * z_pos
    return refined.to(dtype=dtype)
