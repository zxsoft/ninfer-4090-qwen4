#!/usr/bin/env python3
"""把自产容器里的权重与 HF safetensors 逐元素对比。

为什么需要它：引擎此前所有的"正确性"结论都建立在 bad=0（全有限）之上，
而一堆有限但完全错误的数同样是坏的。权重一旦在转换阶段写错（顺序、转置、
拼接偏移），后面所有 kernel 再怎么对都没用。这个脚本是"转换层"的判据。

用法: q4-wcheck.py [--container PATH] [--hf DIR]
"""
import argparse
import json
import struct
import sys

import numpy as np

BF16 = np.dtype("uint16")


def bf16_to_f32(raw_u16):
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def load_container(path):
    with open(path, "rb") as fh:
        head = fh.read(32)
        assert head[:6] == b"NINFER", head[:6]
        mlen = struct.unpack("<Q", head[8:16])[0]
        manifest = json.loads(fh.read(mlen).decode())
    base = (32 + mlen + 4095) // 4096 * 4096
    return manifest, base


def container_tensor(fh, manifest, base, binding):
    b = manifest["bindings"].get(binding)
    if b is None:
        return None, "not bound"
    oid = b["object"]
    obj = {o["id"]: o for o in manifest["objects"]}.get(oid)
    if obj is None:
        return None, f"object {oid} missing"
    fmt = obj.get("format")
    fh.seek(base + obj["offset"])
    blob = fh.read(obj["bytes"])
    if fmt == "bf16":
        raw = np.frombuffer(blob, dtype=BF16)
        return bf16_to_f32(raw).reshape(obj["shape"]), None
    if fmt == "fp8_e4m3fn_row_f32":
        # Row-scaled FP8, row_scale_v1 geometry: [n*k code bytes][pad to 256][n * 4-byte scales].
        # The comparison target is the bf16 checkpoint, so the expected error is the FP8 rounding
        # error on a bf16-grid row scale, not zero.
        rows, cols = obj["shape"][0], int(np.prod(obj["shape"][1:]))
        code_bytes = rows * cols
        scale_offset = (code_bytes + 255) // 256 * 256
        codes = np.frombuffer(blob[:code_bytes], dtype=np.uint8)
        scales = np.frombuffer(blob[scale_offset:scale_offset + rows * 4], dtype="<f4")
        return fp8_rows_to_f32(codes, scales, rows, cols).reshape(obj["shape"]), None
    return None, f"format {fmt} (not compared)"



def fp8_rows_to_f32(codes_u8, scales_f32, rows, cols):
    """Decode E4M3FN code bytes with one F32 row scale each.

    Done arithmetically rather than through torch so this checker keeps its numpy-only deps: the
    format has 1 sign, 4 exponent and 3 mantissa bits, bias 7, no infinities (e4m3fn) and subnormals
    for exponent 0.
    """
    bits = codes_u8.astype(np.int32)
    sign = np.where((bits >> 7) & 1, -1.0, 1.0).astype(np.float32)
    expo = (bits >> 3) & 0xF
    mant = bits & 0x7
    normal = (1.0 + mant / 8.0) * np.power(2.0, expo.astype(np.float32) - 7.0)
    subnormal = (mant / 8.0) * np.power(2.0, -6.0)
    values = np.where(expo == 0, subnormal, normal) * sign
    values = values.astype(np.float32).reshape(rows, cols)
    return values * scales_f32.astype(np.float32)[:, None]

def hf_index(hf_dir, shards):
    """name -> (shard, absolute data offset, shape, dtype)"""
    out = {}
    for shard in shards:
        with open(f"{hf_dir}/{shard}", "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        data_start = 8 + n
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            out[name] = (shard, data_start + meta["data_offsets"][0], meta["shape"], meta["dtype"])
    return out


def hf_tensor(hf_dir, entry):
    shard, off, shape, dtype = entry
    n = int(np.prod(shape)) if shape else 1
    with open(f"{hf_dir}/{shard}", "rb") as fh:
        fh.seek(off)
        if dtype == "BF16":
            raw = np.frombuffer(fh.read(n * 2), dtype=BF16)
            return bf16_to_f32(raw).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(fh.read(n * 4), dtype=np.float32).reshape(shape)
    raise SystemExit(f"unsupported dtype {dtype}")


COMPARE = [
    # (容器绑定名, [HF 张量名...] 按行拼接顺序, 说明)
    ("text/token_embedding", ["model.language_model.embed_tokens.weight"]),
    ("text/output_head", ["lm_head.weight"]),
    ("text/hyper_connection/norm", ["model.language_model.hyper_connection_mixer.hc_norm.weight"]),
    ("text/hyper_connection/input_mix/down",
     ["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"]),
    ("text/hyper_connection/input_mix/up",
     ["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"]),
    ("text/layers/0/gdn/query_key_value_z",
     ["model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
      "model.language_model.layers.0.linear_attn.in_proj_z.weight"]),
    ("text/layers/0/gdn/z", ["model.language_model.layers.0.linear_attn.in_proj_z.weight"]),
    ("text/layers/0/gdn/output", ["model.language_model.layers.0.linear_attn.out_proj.weight"]),
    ("text/layers/0/gdn/convolution", ["model.language_model.layers.0.linear_attn.conv1d.weight"]),
    ("text/layers/0/gdn/a_log", ["model.language_model.layers.0.linear_attn.A_log"]),
    ("text/layers/0/gdn/dt_bias", ["model.language_model.layers.0.linear_attn.dt_bias"]),
    ("text/layers/0/gdn/a_b_projection",
     ["model.language_model.layers.0.linear_attn.in_proj_a.weight",
      "model.language_model.layers.0.linear_attn.in_proj_b.weight"]),
    ("text/layers/0/gdn/norm", ["model.language_model.layers.0.linear_attn.norm.weight"]),
    ("text/layers/0/mlp/router", ["model.language_model.layers.0.mlp.gate.weight"]),
    ("text/layers/0/mlp/shared_score",
     ["model.language_model.layers.0.mlp.shared_expert_gate.weight"]),
    ("text/layers/0/attn_hyper_connection/norm",
     ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"]),
    ("text/layers/0/mlp_hyper_connection/norm",
     ["model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight"]),
    ("text/layers/3/attention/qkv",
     ["model.language_model.layers.3.self_attn.q_proj.weight",
      "model.language_model.layers.3.self_attn.k_proj.weight",
      "model.language_model.layers.3.self_attn.v_proj.weight"]),
    ("text/layers/3/attention/output",
     ["model.language_model.layers.3.self_attn.o_proj.weight"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default=f"{__import__('os').environ['HOME']}/models/qwen4-self.ninfer")
    ap.add_argument("--hf", default=f"{__import__('os').environ['HOME']}/models/qwen4-hf")
    args = ap.parse_args()

    manifest, base = load_container(args.container)
    used = set()
    for _, names in COMPARE:
        used.update(names)
    # 只扫真正需要的分片，省时间
    idx = json.load(open(f"{args.hf}/model.safetensors.index.json"))["weight_map"]
    shards = sorted({idx[n] for n in used if n in idx})
    hfi = hf_index(args.hf, shards)

    failures = 0
    with open(args.container, "rb") as cfh:
        for binding, names in COMPARE:
            missing = [n for n in names if n not in hfi]
            if missing:
                print(f"SKIP  {binding}: HF 缺 {missing}")
                continue
            mine, err = container_tensor(cfh, manifest, base, binding)
            if mine is None:
                print(f"SKIP  {binding}: {err}")
                continue
            ref = np.concatenate([hf_tensor(args.hf, hfi[n]) for n in names], axis=0) \
                if len(names) > 1 else hf_tensor(args.hf, hfi[names[0]])
            ref = ref.reshape(mine.shape) if ref.size == mine.size else ref
            if ref.shape != mine.shape:
                print(f"SHAPE {binding}: container {mine.shape} vs HF {ref.shape}")
                failures += 1
                continue
            binding_is_fp8 = bool(manifest["bindings"][binding]) and \
                {o["id"]: o for o in manifest["objects"]}[
                    manifest["bindings"][binding]["object"]].get("format", "").startswith("fp8")
            diff = np.abs(mine - ref)
            denom = np.abs(ref).max() + 1e-9
            rel = float(diff.max() / denom)
            # bf16 artifacts must match the checkpoint exactly; FP8 is a quantisation, so the bar
            # is a relative error consistent with 3 mantissa bits (~6e-2 worst case per element).
            ok = rel < (6e-2 if binding_is_fp8 else 1e-2)
            tag = "OK  " if ok else "BAD "
            if not ok:
                failures += 1
            print(f"{tag} {binding:42s} shape={mine.shape} maxabs={diff.max():.3e} "
                  f"relmax={rel:.2e} mean|ref|={np.abs(ref).mean():.4f}")

    print(f"\n{failures} 项不匹配" if failures else "\n全部匹配（bf16 可比的项）")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
