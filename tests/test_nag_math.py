import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nag_math import guide_attention_tail, normalized_attention_guidance


def test_equations_7_to_10():
    positive = torch.tensor([[[1.0, 2.0]]])
    negative = torch.tensor([[[0.0, 1.0]]])
    result = normalized_attention_guidance(positive, negative, phi=2.0, tau=1.5, alpha=0.25)

    extrapolated = positive + 2.0 * (positive - negative)
    ratio = extrapolated.abs().sum(-1, keepdim=True) / positive.abs().sum(-1, keepdim=True)
    normalized = extrapolated * ratio.clamp_max(1.5) / ratio
    expected = 0.25 * normalized + 0.75 * positive
    torch.testing.assert_close(result, expected)


def test_alpha_zero_is_positive_and_fp16_is_finite():
    positive = torch.tensor([[[1.0, -2.0], [0.0, 0.0]]], dtype=torch.float16)
    negative = torch.tensor([[[3.0, 1.0], [0.0, 0.0]]], dtype=torch.float16)
    result = normalized_attention_guidance(positive, negative, phi=4.0, tau=2.5, alpha=0.0)
    torch.testing.assert_close(result, positive)
    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()


def test_bfloat16_norm_path_is_finite():
    positive = torch.tensor([[[0.25, -0.5, 1.0]]], dtype=torch.bfloat16)
    negative = torch.tensor([[[-0.25, 0.5, 0.0]]], dtype=torch.bfloat16)
    result = normalized_attention_guidance(positive, negative, phi=4.0, tau=2.5, alpha=0.25)
    assert result.dtype == torch.bfloat16
    assert torch.isfinite(result).all()


def test_mismatched_attention_shape_is_rejected():
    positive = torch.zeros(1, 2, 3)
    negative = torch.zeros(1, 3, 3)
    try:
        normalized_attention_guidance(positive, negative, phi=4.0, tau=2.5, alpha=0.25)
    except ValueError as error:
        assert "shapes must match" in str(error)
    else:
        raise AssertionError("shape mismatch was not rejected")


def test_edit_guidance_preserves_text_and_reference_prefix():
    positive = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    negative = torch.tensor([[[9.0], [8.0], [1.0], [2.0], [3.0]]])
    result = guide_attention_tail(
        positive,
        negative,
        positive_start=2,
        negative_start=3,
        phi=2.0,
        tau=10.0,
        alpha=1.0,
    )
    torch.testing.assert_close(result[:, :2], positive[:, :2])
    assert not torch.equal(result[:, 2:], positive[:, 2:])
