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


def guide_attention_tail(
    positive: torch.Tensor,
    negative: torch.Tensor,
    positive_start: int,
    negative_start: int,
    phi: float,
    tau: float,
    alpha: float,
) -> torch.Tensor:
    """Keep positive prefix tokens and apply NAG only to the matching tail.

    Krea2Edit uses this to preserve ``[text | source references]`` attention
    while guiding only the noisy target-image tokens.
    """
    positive_tail = positive[:, positive_start:]
    negative_tail = negative[:, negative_start:]
    guided_tail = normalized_attention_guidance(
        positive_tail, negative_tail, phi=phi, tau=tau, alpha=alpha
    )
    return torch.cat((positive[:, :positive_start], guided_tail), dim=1)
