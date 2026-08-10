from __future__ import annotations

from functools import partial

import comfy.patcher_extension
from comfy.ldm.krea2.model import SingleStreamDiT

from .krea2_nag import Krea2NAGState, krea2_nag_wrapper


WRAPPER_KEY = "krea2_normalized_attention_guidance"


class Krea2NormalizedAttentionGuidance:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "nag_negative": ("CONDITIONING",),
                "phi": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "tau": ("FLOAT", {"default": 2.5, "min": 0.01, "max": 20.0, "step": 0.05}),
                "alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sigma_start": ("FLOAT", {"default": 1000.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
                "sigma_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "advanced/guidance"
    DESCRIPTION = (
        "Paper-faithful NAG for native Krea2 SingleStreamDiT. Use CFG 1.0. "
        "The negative prompt changes text K/V while positive and negative attention share the same image query."
    )

    def patch(self, model, nag_negative, phi, tau, alpha, sigma_start, sigma_end):
        diffusion_model = model.model.diffusion_model
        original_model = getattr(diffusion_model, "_orig_mod", diffusion_model)
        if not isinstance(original_model, SingleStreamDiT):
            raise ValueError(
                f"Krea2 Normalized Attention Guidance requires SingleStreamDiT, got {type(original_model)}"
            )
        if not nag_negative:
            raise ValueError("nag_negative conditioning is empty.")
        if sigma_start < sigma_end:
            raise ValueError("sigma_start must be greater than or equal to sigma_end.")

        negative_context = nag_negative[0][0]
        state = Krea2NAGState(
            negative_context=negative_context,
            phi=float(phi),
            tau=float(tau),
            alpha=float(alpha),
            sigma_start=float(sigma_start),
            sigma_end=float(sigma_end),
        )

        patched = model.clone()
        patched.remove_wrappers_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            WRAPPER_KEY,
            partial(krea2_nag_wrapper, state=state),
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance": Krea2NormalizedAttentionGuidance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance": "Krea2 Normalized Attention Guidance",
}
