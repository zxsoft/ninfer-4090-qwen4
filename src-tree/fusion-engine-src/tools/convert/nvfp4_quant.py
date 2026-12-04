"""NVFP4 quantizer: E2M1 codes with one E4M3 scale per 16-column block.

The engine decodes a value as code * scale / divisor (expert_bank.cpp). Codes are the four-bit
E2M1 set {0, .5, 1, 1.5, 2, 3, 4, 6} with a sign bit; the block scale is stored as an E4M3FN word.
"""
from __future__ import annotations

import struct

import torch

# magnitudes a four-bit E2M1 code can represent
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_CODE_MAX = 6.0


def quantize_nvfp4(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bytes]:
    """Return (packed codes [n, k//2] uint8, natural scales [n, k//16] uint8, divisor word)."""
    if values.dim() != 2 or values.shape[1] % 16 != 0:
        raise ValueError("nvfp4 needs a 2-D matrix with k divisible by 16")
    n, k = values.shape
    grouped = values.detach().float().cpu().reshape(n, k // 16, 16)
    max_abs = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
    scale = (max_abs / _CODE_MAX).to(torch.float8_e4m3fn).float()
    scale = scale.clamp_min(1e-8).reshape(n, k // 16, 1)
    normalized = grouped / scale
    sign = torch.sign(normalized)
    magnitude = normalized.abs()
    # nearest representable magnitude
    distances = (magnitude.unsqueeze(-1) - _E2M1.view(1, 1, 1, -1)).abs()
    index = distances.argmin(dim=-1).to(torch.uint8)
    code = index | torch.where(sign < 0, torch.tensor(8, dtype=torch.uint8), torch.tensor(0, dtype=torch.uint8))
    code = code.reshape(n, k).to(torch.uint8)
    packed = (code[:, 0::2] & 0x0F) | ((code[:, 1::2] & 0x0F) << 4)
    natural_scales = scale.reshape(n, k // 16).to(torch.float8_e4m3fn).view(torch.uint8)
    return packed, natural_scales, struct.pack("<f", 1.0)


def dequantize_row(packed: torch.Tensor, scales: torch.Tensor, row: int) -> torch.Tensor:
    k = packed.shape[1] * 2
    byte = packed[row]
    codes = torch.empty(k, dtype=torch.long)
    codes[0::2] = (byte & 0x0F).long()
    codes[1::2] = (byte >> 4).long()
    magnitude = _E2M1[codes & 0x07]
    signed = torch.where((codes & 0x08) != 0, -magnitude, magnitude)
    return signed * torch.repeat_interleave(scales[row].view(torch.float8_e4m3fn).float(), 16)


def self_test(seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    for n, k in ((64, 128), (33, 16), (8, 256)):
        values = torch.randn((n, k), generator=generator) * 0.7
        packed, scales, divisor = quantize_nvfp4(values)
        assert packed.shape == (n, k // 2) and scales.shape == (n, k // 16)
        assert len(divisor) == 4
        worst = max((dequantize_row(packed, scales, r) - values[r]).abs().max().item()
                    for r in range(n))
        # The reconstructed value is code * scale, so the only error is code rounding: at most half
        # a step of the *stored* (already rounded) scale. E4M3 rounding of the scale itself is part
        # of the stored value, so this bound is exact rather than statistical.
        stored = scales.view(torch.float8_e4m3fn).float()
        # E2M1 magnitudes are not equally spaced: the widest gap is 4 -> 6, so nearest-code error
        # reaches one full scale unit, not half.
        bound = (stored * 1.05).max().item()
        assert worst <= bound + 1e-4, (n, k, worst, bound)


if __name__ == "__main__":
    self_test()
    print("nvfp4 quantizer self-test passed")
