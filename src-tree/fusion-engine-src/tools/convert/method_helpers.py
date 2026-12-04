"""Helpers shared by conversion methods."""
from __future__ import annotations

import torch


def swizzle_bank_scales(scales: torch.Tensor, k: int) -> torch.Tensor:
    """Swizzle one chunk's natural [rows, k//16] E4M3 scales into the m128x4 bank order.

    The permutation works inside 128-row blocks, so a chunk whose row count is a multiple of 128
    can be swizzled here and still be written linearly by the artifact writer.
    """
    from tools.artifact.codecs.nvfp4 import swizzle_nvfp4_scales

    rows = scales.shape[0]
    groups = k // 16
    natural = scales.contiguous().to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, groups)
    if rows % 128 != 0:
        raise ValueError(f"bank scale swizzle needs whole 128-row blocks, got {rows}")
    pieces = []
    for block in range(rows // 128):
        piece = natural[block * 128 : (block + 1) * 128]
        pieces.append(swizzle_nvfp4_scales(piece, (128, k)).reshape(128, groups))
    return torch.cat(pieces, dim=0)
