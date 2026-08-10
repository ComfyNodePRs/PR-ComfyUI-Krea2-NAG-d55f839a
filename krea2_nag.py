from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange

import comfy.ldm.common_dit
import comfy.utils
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import optimized_attention_masked

from .nag_math import normalized_attention_guidance


@dataclass(frozen=True)
class Krea2NAGState:
    negative_context: torch.Tensor
    phi: float
    tau: float
    alpha: float
    sigma_start: float
    sigma_end: float


def _repeat_batch(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    if tensor.shape[0] == batch:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch, *tensor.shape[1:])
    return comfy.utils.repeat_to_batch_size(tensor, batch)


def _nag_is_active(transformer_options: dict, state: Krea2NAGState) -> bool:
    if state.alpha == 0.0 or state.phi == 0.0:
        return False
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        return True
    return bool(torch.all((sigmas >= state.sigma_end) & (sigmas <= state.sigma_start)).item())


def _raw_attention(attn, x, freqs, transformer_options):
    q = rearrange(attn.wq(x), "B L (H D) -> B H L D", H=attn.heads)
    k = rearrange(attn.wk(x), "B L (H D) -> B H L D", H=attn.kvheads)
    v = rearrange(attn.wv(x), "B L (H D) -> B H L D", H=attn.kvheads)
    gate = attn.gate(x)
    q, k = attn.qknorm(q, k)
    if freqs is not None:
        q, k = apply_rope(q, k, freqs)
    if attn.kvheads != attn.heads:
        repeat = attn.heads // attn.kvheads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    out = optimized_attention_masked(
        q,
        k,
        v,
        attn.heads,
        mask=None,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    return out, gate


def _nag_block(
    block,
    positive_text,
    negative_text,
    image,
    vec,
    positive_freqs,
    negative_freqs,
    phi,
    tau,
    alpha,
    transformer_options,
):
    """Run one Krea2 block with one shared image state.

    Both attention calls start with byte-identical image tokens. Consequently the
    image Q/K/V are identical and only the text K/V context changes.
    """
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    pos_len = positive_text.shape[1]
    neg_len = negative_text.shape[1]

    positive = torch.cat((positive_text, image), dim=1)
    negative = torch.cat((negative_text, image), dim=1)

    pos_pre = (1 + prescale) * block.prenorm(positive) + preshift
    neg_pre = (1 + prescale) * block.prenorm(negative) + preshift
    pos_raw, pos_gate = _raw_attention(block.attn, pos_pre, positive_freqs, transformer_options)
    neg_raw, neg_gate = _raw_attention(block.attn, neg_pre, negative_freqs, transformer_options)

    pos_image_raw = pos_raw[:, pos_len:]
    neg_image_raw = neg_raw[:, neg_len:]
    guided_image_raw = normalized_attention_guidance(
        pos_image_raw, neg_image_raw, phi=phi, tau=tau, alpha=alpha
    )

    pos_raw = torch.cat((pos_raw[:, :pos_len], guided_image_raw), dim=1)
    pos_attn = block.attn.wo(pos_raw * F.sigmoid(pos_gate))
    neg_text_attn = block.attn.wo(
        neg_raw[:, :neg_len] * F.sigmoid(neg_gate[:, :neg_len])
    )

    positive = positive + pregate * pos_attn
    negative_text = negative_text + pregate * neg_text_attn

    positive = positive + postgate * block.mlp(
        (1 + postscale) * block.postnorm(positive) + postshift
    )
    negative_text = negative_text + postgate * block.mlp(
        (1 + postscale) * block.postnorm(negative_text) + postshift
    )

    return positive[:, :pos_len], negative_text, positive[:, pos_len:]


def krea2_nag_forward(
    model,
    x,
    timesteps,
    context,
    negative_context,
    transformer_options,
    phi,
    tau,
    alpha,
):
    temporal = x.ndim == 5
    if temporal:
        batch_5d, channels_5d, frames_5d, height_5d, width_5d = x.shape
        x = x.reshape(batch_5d * frames_5d, channels_5d, height_5d, width_5d)
    elif x.ndim != 4:
        raise RuntimeError(f"Krea2 NAG expected a 4D or 5D latent, got rank {x.ndim}.")

    bs, _, h_orig, w_orig = x.shape
    patch = model.patch
    positive_context = model._unpack_context(context)
    negative_context = _repeat_batch(negative_context, bs).to(context)
    negative_context = model._unpack_context(negative_context)

    image, image_pos, h_tokens, w_tokens = model.process_img(x)
    image_tokens = image.shape[1]
    image = model.first(image)

    t = model.tmlp(timestep_embedding(timesteps, model.tdim).unsqueeze(1).to(image.dtype))
    tvec = model.tproj(t)

    positive_text = model.txtmlp(
        model.txtfusion(positive_context, mask=None, transformer_options=transformer_options)
    )
    negative_text = model.txtmlp(
        model.txtfusion(negative_context, mask=None, transformer_options=transformer_options)
    )

    positive_len = positive_text.shape[1]
    negative_len = negative_text.shape[1]
    device = image.device
    positive_text_pos = torch.zeros(bs, positive_len, 3, device=device, dtype=torch.float32)
    negative_text_pos = torch.zeros(bs, negative_len, 3, device=device, dtype=torch.float32)
    positive_freqs = model.pe_embedder(torch.cat((positive_text_pos, image_pos), dim=1))
    negative_freqs = model.pe_embedder(torch.cat((negative_text_pos, image_pos), dim=1))

    transformer_options = transformer_options.copy()
    transformer_options["total_blocks"] = len(model.blocks)
    transformer_options["block_type"] = "single"
    transformer_options["img_slice"] = [positive_len, positive_len + image.shape[1]]

    for index, block in enumerate(model.blocks):
        transformer_options["block_index"] = index
        positive_text, negative_text, image = _nag_block(
            block,
            positive_text,
            negative_text,
            image,
            tvec,
            positive_freqs,
            negative_freqs,
            phi,
            tau,
            alpha,
            transformer_options,
        )

    combined = torch.cat((positive_text, image), dim=1)
    final = model.last(combined, t)
    output = final[:, positive_len:positive_len + image_tokens]
    output = rearrange(
        output,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h_tokens,
        w=w_tokens,
        ph=patch,
        pw=patch,
        c=model.channels,
    )
    output = output[:, :, :h_orig, :w_orig]
    if temporal:
        output = output.reshape(
            batch_5d, frames_5d, model.channels, h_orig, w_orig
        ).movedim(1, 2)
    return output


def krea2_nag_wrapper(executor, *args, state: Krea2NAGState, **kwargs):
    if len(args) < 3:
        raise RuntimeError("Krea2 NAG encountered an unexpected diffusion-model signature.")

    x, timesteps, context = args[:3]
    transformer_options = kwargs.get("transformer_options")
    if transformer_options is None:
        transformer_options = next(
            (value for value in reversed(args[3:]) if isinstance(value, dict)), {}
        )

    if not _nag_is_active(transformer_options, state):
        return executor(*args, **kwargs)

    cond_or_uncond = transformer_options.get("cond_or_uncond", [0])
    if any(branch != 0 for branch in cond_or_uncond):
        raise RuntimeError(
            "Krea2 NAG currently requires CFG 1.0 (positive branch only). "
            "A mixed CFG batch would violate NAG's shared-image-query requirement."
        )

    ref_latents = kwargs.get("ref_latents")
    if ref_latents is None and len(args) >= 5 and not isinstance(args[4], dict):
        ref_latents = args[4]
    if ref_latents:
        raise RuntimeError(
            "Krea2 NAG v1 does not yet support reference latents/Krea2Edit."
        )

    return krea2_nag_forward(
        executor.class_obj,
        x,
        timesteps,
        context,
        state.negative_context,
        transformer_options,
        state.phi,
        state.tau,
        state.alpha,
    )
