# ComfyUI-Krea2-NAG

Real attention-space Normalized Attention Guidance for ComfyUI's native Krea2 `SingleStreamDiT`.

It uses the same image query for positive and negative attention and changes only the text context. The NAG normalization is calculated in FP32 and returned to FP16/BF16.

Paper: [Normalized Attention Guidance: Universal Negative Guidance for Diffusion Model](https://arxiv.org/abs/2505.21179)

## Example

Prompt: `A llama-bird hybrid creature flying in the sky. Llama head, bird body.`

NAG negative: `big wings`

| Baseline | NAG |
| --- | --- |
| ![Baseline llama-bird](examples/llama_bird_baseline.png) | ![NAG llama-bird](examples/llama_bird_nag_big_wings.png) |

## Install

Clone this repository into `ComfyUI/custom_nodes`, then restart ComfyUI.

Open [`workflows/Krea2 NAG - Raw FP8 Turbo.json`](workflows/Krea2%20NAG%20-%20Raw%20FP8%20Turbo.json).

The included workflow uses:

- `krea2_raw_fp8_scaled.safetensors`
- `krea2_raw_to_turbo_r256_comfy.safetensors`
- `qwen3vl_4b_fp8_scaled.safetensors`
- CFG `1.0`

Put the concept to suppress in the separate NAG negative input. Defaults: `phi=4.0`, `tau=2.5`, `alpha=0.25`.

Krea2Edit/reference latents and regular CFG batches are not supported yet.
