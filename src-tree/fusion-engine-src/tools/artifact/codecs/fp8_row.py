"""Exact E4M3FN code words and BF16 row scales in row_scale_v1 layout."""

from __future__ import annotations

from typing import Sequence

import torch

from ..layouts import row_scale_geometry
from ._tensor_bytes import (
    Payload,
    _exact_uint8_matrix,
    _payload_length,
    _payload_tensor,
)
from .direct import decode_direct, encode_direct


def _exact_bf16_vector(tensor: torch.Tensor, length: int, label: str) -> torch.Tensor:
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (length,):
        raise TypeError(f"{label} must be BF16 with shape ({length},)")
    return tensor.detach().contiguous().cpu()


def validate_fp8_row_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    if bool(((codes & 0x7F) == 0x7F).any()):
        raise ValueError("row-scaled FP8 codes must be finite E4M3FN words")
    scale_words = scales.view(torch.int16).to(torch.int32) & 0xFFFF
    invalid_scales = ((scale_words & 0x8000) != 0) | ((scale_words & 0x7F80) == 0x7F80)
    if bool(invalid_scales.any()):
        raise ValueError("row-scaled FP8 scales must be nonnegative finite BF16 words")
    zero_scale = scale_words == 0
    nonzero_code = (codes & 0x7F) != 0
    if bool((zero_scale.unsqueeze(1) & nonzero_code).any()):
        raise ValueError("a zero row scale requires only signed-zero FP8 codes")


def _scale_direct_format(scale_word_bytes: int) -> str:
    """Direct-codec name for one row-scale word.

    The row-scale layout carries the scale word width as a property of the FORMAT: the
    `fp8_e4m3fn_row_bf16` spelling stores two bytes per row, `fp8_e4m3fn_row_f32` four. The engine's
    FP8 validators (`exact_output_head`, `exact_token_embedding`, `exact_storage_weight`) accept only
    the F32-scale qtype, so the converter has to be able to emit it.
    """

    if scale_word_bytes == 2:
        return "bf16"
    if scale_word_bytes == 4:
        return "fp32"
    raise ValueError(f"row-scaled FP8 scale word width {scale_word_bytes} is not supported")


def _validate_f32_row_scales(scales: torch.Tensor, length: int) -> torch.Tensor:
    if scales.dtype != torch.float32 or tuple(scales.shape) != (length,):
        raise TypeError(f"row-scaled FP8 scales must be FP32 with shape ({length},)")
    scales = scales.detach().contiguous().cpu()
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("row-scaled FP8 scales must be finite")
    if bool((scales < 0).any()):
        raise ValueError("row-scaled FP8 scales must be nonnegative")
    return scales


def encode_fp8_row_scaled(
    code_words: torch.Tensor,
    row_scales: torch.Tensor,
    shape: Sequence[int],
    format: str = "fp8_e4m3fn_row_bf16",
) -> bytes:
    """Encode exact E4M3FN code words and row multipliers.

    `format` selects the scale word width: `fp8_e4m3fn_row_bf16` (2 bytes, the default and the only
    spelling this codec produced before) or `fp8_e4m3fn_row_f32` (4 bytes).
    """

    geometry = row_scale_geometry(format, shape)
    scale_word_bytes = geometry.scale_plane_bytes // geometry.n
    scale_direct = _scale_direct_format(scale_word_bytes)
    codes = _exact_uint8_matrix(
        code_words,
        (geometry.n, geometry.k),
        "row-scaled FP8 codes",
    )
    if scale_direct == "bf16":
        scales = _exact_bf16_vector(
            row_scales,
            geometry.n,
            "row-scaled FP8 scales",
        )
        validate_fp8_row_words(codes, scales)
    else:
        scales = _validate_f32_row_scales(row_scales, geometry.n)
        if bool(((codes & 0x7F) == 0x7F).any()):
            raise ValueError("row-scaled FP8 codes must be finite E4M3FN words")
        zero_scale = scales == 0
        if bool((zero_scale.unsqueeze(1) & ((codes & 0x7F) != 0)).any()):
            raise ValueError("a zero row scale requires only signed-zero FP8 codes")
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    scale_begin = geometry.scale_plane_offset
    payload[scale_begin : scale_begin + geometry.scale_plane_bytes] = encode_direct(
        scales, scale_direct
    )
    return bytes(payload)


def decode_fp8_row_scaled_words(
    payload: Payload,
    shape: Sequence[int],
    format: str = "fp8_e4m3fn_row_bf16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact E4M3FN code words and their row multipliers (BF16 or FP32 scale words)."""

    geometry = row_scale_geometry(format, shape)
    scale_word_bytes = geometry.scale_plane_bytes // geometry.n
    scale_direct = _scale_direct_format(scale_word_bytes)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"row-scaled FP8 payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k)
    scale_begin = geometry.scale_plane_offset
    scale_bytes = raw[scale_begin : scale_begin + geometry.scale_plane_bytes]
    scales = decode_direct(scale_bytes, scale_direct, (geometry.n,))
    if scale_direct == "bf16":
        validate_fp8_row_words(codes, scales)
    return codes, scales


def dequantize_fp8_row_scaled(
    payload: Payload,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
    format: str = "fp8_e4m3fn_row_bf16",
) -> torch.Tensor:
    """Reconstruct a row-scaled FP8 matrix from its exact stored words."""

    codes, scales = decode_fp8_row_scaled_words(payload, shape, format)
    return (codes.view(torch.float8_e4m3fn).float() * scales.float().unsqueeze(1)).to(
        dtype
    )
