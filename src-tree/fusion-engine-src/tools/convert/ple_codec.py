"""packed-u4-g16-v1 encoder for the PLE table.

Mirrors the decoder contract in src/models/qwen3_8_flash_next/impl/ple_table.cpp:
  codes  : rows*width/2 bytes, row-major, two nibbles per byte, even column = low nibble
  pad    : zero bytes up to a 256-byte boundary measured from the payload start
  scales : rows*(width/16) little-endian fp16 halves, one per 16-column group
  value  : (code - 8) * scale,  code in [0, 15]  -> signed range -8..7

The scale is max|x| / 7 so the positive range is fully used; rounding error is bounded by
half a step, which is what the self-test in this file asserts.
"""
import numpy as np

def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment

def encode_packed_u4_g16(matrix: np.ndarray) -> bytes:
    """matrix: (rows, width) float32. width % 16 == 0.
    Layout: codes (rows*width/2 bytes, 2 nibbles/byte, even column = low nibble),
            then zero padding to a 256-byte boundary, then fp16 scales
            (rows * width/16 little-endian halves).
    Value model: value = (code - 8) * scale, code in [0, 15].
    """
    rows, width = matrix.shape
    assert width % 16 == 0
    groups = width // 16
    grouped = matrix.reshape(rows, groups, 16)
    max_abs = np.abs(grouped).max(axis=2, keepdims=True)
    scale = np.where(max_abs > 0, max_abs / 7.0, 1.0)      # signed range -8..7
    scale = scale.astype(np.float16)
    # recompute with the fp16-rounded scale so encode/decode agree
    scale_f32 = scale.astype(np.float32).reshape(rows, groups, 1)
    code = np.rint(grouped / scale_f32) + 8.0
    code = np.clip(code, 0, 15).astype(np.uint8)
    codes = code.reshape(rows, width)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    code_bytes = packed.tobytes()
    scale_offset = _align_up(len(code_bytes), 256)
    payload = bytearray(code_bytes)
    payload.extend(b"\0" * (scale_offset - len(code_bytes)))
    payload.extend(scale.reshape(rows, groups).astype("<f2").tobytes())
    return bytes(payload)

def decode_row(payload: bytes, rows: int, width: int, row: int) -> np.ndarray:
    elements = rows * width
    code_bytes = elements // 2
    scale_offset = _align_up(code_bytes, 256)
    packed = np.frombuffer(payload, dtype=np.uint8, count=code_bytes).reshape(rows, width // 2)
    byte = packed[row]
    lo = (byte & 0x0F).astype(np.float32)
    hi = (byte >> 4).astype(np.float32)
    codes = np.empty(width, dtype=np.float32)
    codes[0::2] = lo
    codes[1::2] = hi
    scales = np.frombuffer(payload, dtype="<f2", count=rows * (width // 16),
                           offset=scale_offset).reshape(rows, width // 16).astype(np.float32)
    return (codes - 8.0) * np.repeat(scales[row], 16)


def self_test(seed: int = 0) -> None:
    """Round-trip check: decoding the payload must stay within half a quantisation step."""
    import numpy as np

    rng = np.random.default_rng(seed)
    for rows, width in ((64, 128), (128, 16), (7, 32)):
        matrix = (rng.standard_normal((rows, width)) * 0.5).astype(np.float32)
        payload = encode_packed_u4_g16(matrix)
        elements = rows * width
        expected = elements // 2 + (-(elements // 2) % 256) + rows * (width // 16) * 2
        assert len(payload) == expected, (len(payload), expected)
        worst = max(abs(decode_row(payload, rows, width, r) - matrix[r]).max()
                    for r in range(rows))
        step = float(np.abs(matrix).max()) / 7.0
        assert worst <= step / 2 + 1e-6, (rows, width, worst, step)


if __name__ == "__main__":
    self_test()
    print("packed-u4-g16-v1 encoder self-test passed")

def encode_rows(matrix):
    """Return (codes uint8 [rows, width//2], scales fp16 [rows, width//16], hex layout tag)."""
    import numpy as np

    if hasattr(matrix, "detach"):
        matrix = matrix.detach().float().cpu().numpy()
    rows, width = matrix.shape
    assert width % 16 == 0
    groups = width // 16
    grouped = matrix.reshape(rows, groups, 16)
    max_abs = np.abs(grouped).max(axis=2, keepdims=True)
    scale = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)
    scale_f32 = scale.astype(np.float32).reshape(rows, groups, 1)
    code = np.clip(np.rint(grouped / scale_f32) + 8.0, 0, 15).astype(np.uint8).reshape(rows, width)
    packed = (code[:, 0::2] & 0x0F) | ((code[:, 1::2] & 0x0F) << 4)
    return packed, scale.reshape(rows, groups)


def make_ple_source(ref, shape):
    """Wrap a logical source so the row encoder yields packed-u4-g16-v1 codes and scales."""
    from .sources.logical import EncodedRows, LogicalSource

    rows, width = shape

    def read_encoded(begin, end):
        matrix = ref.values(begin * width, end * width).reshape(end - begin, width).float()
        codes, scales = encode_rows(matrix)
        import torch

        return EncodedRows(
            "u4z8g16_f16",
            torch.from_numpy(codes),
            torch.from_numpy(scales).view(torch.float16),
            None,
        )

    return LogicalSource((rows, width), f"{ref.label}:ple", ref.read_values, read_encoded)
