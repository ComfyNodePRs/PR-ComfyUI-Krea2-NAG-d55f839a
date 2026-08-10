from __future__ import annotations

from functools import partial
import importlib

import comfy.patcher_extension
from comfy.ldm.krea2.model import SingleStreamDiT

from .krea2_nag import (
    Krea2NAGState,
    _nag_is_active,
    krea2_edit_nag_forward,
    krea2_nag_wrapper,
)


WRAPPER_KEY = "krea2_normalized_attention_guidance"
EDIT_WRAPPER_KEY = "krea2_edit_normalized_attention_guidance"


def _diffusion_wrappers(model):
    wrappers = getattr(model, "wrappers", {})
    return wrappers.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {})


def _validate_krea2(model):
    diffusion_model = model.model.diffusion_model
    original_model = getattr(diffusion_model, "_orig_mod", diffusion_model)
    if not isinstance(original_model, SingleStreamDiT):
        raise ValueError(
            f"Krea2 Normalized Attention Guidance requires SingleStreamDiT, got {type(original_model)}"
        )


def _make_state(nag_negative, phi, tau, alpha, sigma_start, sigma_end):
    if not nag_negative:
        raise ValueError("nag_negative conditioning is empty.")
    if sigma_start < sigma_end:
        raise ValueError("sigma_start must be greater than or equal to sigma_end.")
    return Krea2NAGState(
        negative_context=nag_negative[0][0],
        phi=float(phi),
        tau=float(tau),
        alpha=float(alpha),
        sigma_start=float(sigma_start),
        sigma_end=float(sigma_end),
    )


def _extract_transformer_options(args, kwargs):
    transformer_options = kwargs.get("transformer_options")
    if isinstance(transformer_options, dict):
        return transformer_options
    return next((value for value in reversed(args) if isinstance(value, dict)), {})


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
        _validate_krea2(model)
        if "krea2_edit" in _diffusion_wrappers(model):
            raise ValueError(
                "Use 'Krea2Edit Normalized Attention Guidance' instead of stacking "
                "Krea2EditModelPatch with the text-to-image NAG node."
            )
        state = _make_state(
            nag_negative, phi, tau, alpha, sigma_start, sigma_end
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


class Krea2EditNormalizedAttentionGuidance:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "nag_negative": ("CONDITIONING",),
                "source_latent": ("LATENT",),
                "phi": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "tau": ("FLOAT", {"default": 2.5, "min": 0.01, "max": 20.0, "step": 0.05}),
                "alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sigma_start": ("FLOAT", {"default": 1000.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
                "sigma_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
            },
            "optional": {
                "source_latent_b": ("LATENT",),
                "ref_boost": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01}),
                "ref_boost_a": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01}),
                "fit_mode": (["fit", "crop (legacy)"], {"default": "fit"}),
                "ref_boost_mask": ("MASK",),
                "vae": ("VAE",),
                "source_image": ("IMAGE",),
                "source_image_b": ("IMAGE",),
                "target_latent": ("LATENT",),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "advanced/guidance"
    DESCRIPTION = (
        "Combined Krea2Edit and NAG forward. Source-reference attention stays on "
        "the positive path; NAG is applied only to target image tokens. Use CFG 1.0."
    )

    def patch(
        self,
        model,
        nag_negative,
        source_latent,
        phi,
        tau,
        alpha,
        sigma_start,
        sigma_end,
        source_latent_b=None,
        ref_boost=1.0,
        ref_boost_a=1.0,
        fit_mode="fit",
        ref_boost_mask=None,
        vae=None,
        source_image=None,
        source_image_b=None,
        target_latent=None,
    ):
        _validate_krea2(model)
        wrappers = _diffusion_wrappers(model)
        if "krea2_edit" in wrappers or WRAPPER_KEY in wrappers:
            raise ValueError(
                "Connect the base/LoRA model directly to this combined node. Do not "
                "stack Krea2EditModelPatch or the text-to-image Krea2 NAG node."
            )
        state = _make_state(
            nag_negative, phi, tau, alpha, sigma_start, sigma_end
        )
        try:
            edit_helpers = importlib.import_module("custom_nodes.ComfyUI-Krea2Edit")
        except ImportError as error:
            raise RuntimeError(
                "ComfyUI-Krea2Edit v1.2.5 or newer is required for Krea2Edit NAG."
            ) from error

        patched = model.clone()
        source_samples = model.model.process_latent_in(source_latent["samples"])
        if source_latent_b is not None:
            source_samples = [
                source_samples,
                model.model.process_latent_in(source_latent_b["samples"]),
            ]
        pixel_cache = {}
        model_base = model.model
        runtime = {"announced": False}
        primed = None
        if vae is not None and source_image is not None and target_latent is not None:
            target_height, target_width = target_latent["samples"].shape[-2:]
            edit_helpers._fit_encode_image(
                source_image,
                vae,
                target_height,
                target_width,
                pixel_cache,
                ("a", target_height, target_width),
                fit_mode,
            )
            if source_image_b is not None:
                edit_helpers._fit_encode_image(
                    source_image_b,
                    vae,
                    target_height,
                    target_width,
                    pixel_cache,
                    ("b", target_height, target_width),
                    fit_mode,
                )
            primed = (target_height, target_width)

        def wrapper(executor, x, timesteps, context, *args, **kwargs):
            transformer_options = _extract_transformer_options(args, kwargs)
            source = source_samples
            if vae is not None and source_image is not None:
                target_4d = edit_helpers._to_4d(x)
                target_height, target_width = target_4d.shape[-2:]
                if not runtime["announced"]:
                    runtime["announced"] = True
                    print(
                        f"[Krea2 NAG] Krea2Edit pixel path active (fit_mode={fit_mode}).",
                        flush=True,
                    )
                    if primed is not None and primed != (target_height, target_width):
                        print(
                            "[Krea2 NAG] target_latent resolution does not match the sampler latent; "
                            "the source VAE encode will run during sampling.",
                            flush=True,
                        )
                source = model_base.process_latent_in(
                    edit_helpers._fit_encode_image(
                        source_image,
                        vae,
                        target_height,
                        target_width,
                        pixel_cache,
                        ("a", target_height, target_width),
                        fit_mode,
                    )
                )
                if source_image_b is not None:
                    source = [
                        source,
                        model_base.process_latent_in(
                            edit_helpers._fit_encode_image(
                                source_image_b,
                                vae,
                                target_height,
                                target_width,
                                pixel_cache,
                                ("b", target_height, target_width),
                                fit_mode,
                            )
                        ),
                    ]

            ref_native = fit_mode == "fit" and vae is not None and source_image is not None
            if not _nag_is_active(transformer_options, state):
                return edit_helpers.krea2_edit_forward(
                    executor.class_obj,
                    x,
                    timesteps,
                    context,
                    source,
                    transformer_options,
                    ref_boost=ref_boost,
                    ref_boost_a=ref_boost_a,
                    ref_boost_mask=ref_boost_mask,
                    ref_native=ref_native,
                    pos_mode="stride1" if fit_mode == "fit" else "anchor",
                )

            cond_or_uncond = transformer_options.get("cond_or_uncond", [0])
            if any(branch != 0 for branch in cond_or_uncond):
                raise RuntimeError("Krea2Edit NAG requires CFG 1.0 (positive branch only).")
            return krea2_edit_nag_forward(
                executor.class_obj,
                x,
                timesteps,
                context,
                state.negative_context,
                source,
                transformer_options,
                edit_helpers,
                state.phi,
                state.tau,
                state.alpha,
                ref_boost=ref_boost,
                ref_boost_a=ref_boost_a,
                ref_boost_mask=ref_boost_mask,
                ref_native=ref_native,
                pos_mode="stride1" if fit_mode == "fit" else "anchor",
            )

        patched.remove_wrappers_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, EDIT_WRAPPER_KEY
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            EDIT_WRAPPER_KEY,
            wrapper,
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance": Krea2NormalizedAttentionGuidance,
    "Krea2EditNormalizedAttentionGuidance": Krea2EditNormalizedAttentionGuidance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance": "Krea2 Normalized Attention Guidance",
    "Krea2EditNormalizedAttentionGuidance": "Krea2Edit Normalized Attention Guidance",
}
