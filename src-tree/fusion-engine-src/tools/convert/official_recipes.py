"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from .methods import (cast_direct, fp8_row_maxabs, grouped_absmax, grouped_mse,
                      import_encoded, nvfp4_maxabs)
from .sources.compressed_tensors import compressed_matrix_source

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"
# FP8 with a 4-byte row scale. The engine's FP8 validators accept only this spelling
# (`exact_token_embedding` / `exact_output_head` / `exact_storage_weight`), so any FP8 weight the
# target is expected to load has to use it.
_FP8_F32 = "fp8_e4m3fn_row_f32"


def _assign(recipe, name, format, *, source=None, method=grouped_absmax):
    method = method if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _assign_fp8(recipe, name):
    """Assign one tensor to FP8 with F32 row scales.

    This bypasses `_assign`, whose contract is "anything that is not q4..q8 is written verbatim":
    for an FP8 target that would ask `cast_direct` to copy bytes into a format it cannot produce
    ("cast_direct requires a direct target format"), so the row quantiser is named here instead.
    """
    recipe.assign(name, format=_FP8_F32, method=fp8_row_maxabs)


def _optional(model, recipe, *, method=grouped_absmax):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format, method=method)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8, method=method)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary, gate_up=Q4, *, method=grouped_absmax):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe, method=method)
    _assign(recipe, "text/token_embedding", vocabulary, method=method)
    _assign(recipe, "text/output_head", vocabulary, method=method)
    # a_log / dt_bias carry no projection inputs, so the loop below would skip them and they would
    # keep the checkpoint's fp32 dtype; the engine binds them in BF16.
    for name in model.parameters:
        if not name.startswith("text/layers/"):
            continue
        if name.endswith(("/gdn/a_log", "/gdn/dt_bias", "/gdn/a_b_projection",
                          "/gdn/query_key_value_z", "/gdn/output",
                          "/attention/query_gate_key_value", "/attention/output",
                          "/attention/query_norm", "/attention/key_norm",
                          "/attention/indexer/query_key", "/attention/indexer/query_norm",
                          "/attention/indexer/key_norm")):
            # Small or concatenated GDN tensors: the engine binds them in BF16, and a fused param
            # built from several sources cannot be quantised per-row anyway.
            _assign(recipe, name, "bf16", method=cast_direct)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(("/mlp/gate", "/mlp/up")):
            format = gate_up
        elif name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format, method=method)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_8_27b_q6(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8, gate_up=Q6)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    # The engine binds the embedding and the head in BF16 (they are its only full-vocabulary
    # matrices); keep them unquantized so the descriptor matches what the target asks for.
    _assign(recipe, "text/token_embedding", "bf16", method=cast_direct)
    # The output head stays BF16 in the artifact. FP8 is not an option here: the engine's FP8 linear
    # rejects this shape outright (`fp8 linear: unsupported shape n=248320 k=2048 table=standard`),
    # which surfaced as a failed decode-graph capture. Its device footprint is instead brought down
    # at LOAD time with `--lm-head-q4` / `--lm-head-q6`, routes the engine does support.
    _assign(recipe, "text/output_head", "bf16", method=cast_direct)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen4_35b_a3b(model, recipe, sources):
    """Qwen4-35B-A3B mainline: MoE + hyper-connections on both sub-blocks and at the tail.

    `_optional` only covers tensors that feed a projection, so the hyper-connection mixers, the
    embedding and the output head have to be assigned explicitly or the writer skips them.
    """
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen4 MoE mathematics")
    _optional(model, recipe)
    for name in model.parameters:
        if "/ple/embedding/shards/" in name:
            recipe.assign(name, format="u4z8g16_f16", layout="packed_u4_g16_v1",
                          method=import_encoded)
        elif name.startswith("text/layers/1/ple/"):
            _assign(recipe, name,
                    "int64" if name.endswith(("layer_multipliers", "ngram_head_offsets",
                                              "ngram_head_vocab_sizes")) else "bf16",
                    method=cast_direct)
    # FP8 with F32 row scales. The engine's FP8 validators (`exact_token_embedding`,
    # `exact_output_head`, `exact_storage_weight`) accept only `fp8_e4m3fn_row_f32`, and on a 24 GB
    # card these tensors are what decides whether the 16.9 GiB NVFP4 expert bank can stay resident:
    # the whole non-expert bf16 set is 5.26 GiB and has to come down to about 2.6 GiB.
    # `_assign` falls back to `cast_direct` for any format outside the q4..q8 family, so the FP8
    # method has to be named explicitly or the tensor would be written uncompressed.
    # The embedding and the output head stay BF16: `ops::embedding` only decodes the
    # `fp8_e4m3fn_row_bf16` scale spelling (not the F32 one this recipe must emit for the engine's
    # validators) and the head is materialised through `bf16_weight()`, so an FP8 object there is
    # read as BF16 bytes -- measured as an embedding whose values reach 1e38 and logits that are all
    # exactly zero. 0.97 GiB is the price of not rewriting those two paths today.
    _assign(recipe, "text/token_embedding", "bf16", method=cast_direct)
    # The output head DOES go to FP8: `ops::linear` consumes the F32-scale qtype, and
    # `materialized.cpp` now materialises the head in whatever format the artifact declares
    # (it used to force BF16 over FP8 bytes: ~1e38 reads, logits of exactly zero). Its
    # 0.49 GiB is what leaves room for the engine runtime reservation beside a fully
    _assign_fp8(recipe, "text/output_head")
    # a_log / dt_bias carry no projection inputs, so the loop below skips them and they would keep
    # the checkpoint's fp32 dtype -- while `bind_gdn` looks their declared format up through
    # `binder.find()`, and a null result falls back to BF16. The loader copies raw bytes without a
    # dtype conversion, so an fp32 object bound as BF16 is read as interleaved halves of its own
    # floats: dt_bias/A_log become garbage and GDN's decay gate `g` is wrong in every layer.
    # `_dense_groupwise` already forces this; the Qwen4 recipe was missing it.
    for name in model.parameters:
        if name.endswith(("/gdn/a_log", "/gdn/dt_bias")):
            _assign(recipe, name, "bf16", method=cast_direct)
    for name in model.parameters:
        if "hyper_connection/" in name:
            # Only the two rank-two mixers are worth quantising (~0.64 GiB across the model).
            # `norm` is rank one (FP8 row scales need a matrix) and `block_inject` is four rows.
            # The hyper-connection kernels read these through `static_cast<const __nv_bfloat16*>`,
            # so they must stay BF16; there is no FP8 route for them.
            _assign(recipe, name, "bf16", method=cast_direct)
    # The four fused rank-two projections carry most of the remaining bf16 bytes: 30 x 48 MB of
    # GDN query_key_value_z, 30 x 16.8 MB of GDN output, 10 x 36 MB of QSA query_gate_key_value and
    # 10 x 16.8 MB of QSA output. At FP8 they halve.
    for name in model.parameters:
        if name.endswith(("/gdn/query_key_value_z", "/gdn/output",
                          "/attention/query_gate_key_value", "/attention/output")):
            _assign_fp8(recipe, name)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_b_projection", "/gdn/query_key_value_z", "/gdn/output",
                          "/attention/query_gate_key_value", "/attention/output",
                          "/attention/query_norm", "/attention/key_norm",
                          "/attention/indexer/query_key", "/attention/indexer/query_norm",
                          "/attention/indexer/key_norm")):
            continue   # assigned above (FP8 for the four projections, BF16 for the rest)
        if name.endswith(
            (
                "/gdn/a_projection", "/gdn/b_projection",
                "/moe/router", "/moe/shared_score",
                "/mlp/router", "/mlp/shared_score",
            )
        ):
            continue
        if name.endswith(("/mlp/experts/gate_up", "/mlp/experts/down")):
            # The engine's expert banks only decode NVFP4 or ggml blocks.
            recipe.assign(name, format="nvfp4", layout="expert_blockscale_k16_m128x4_v1",
                          method=nvfp4_maxabs)
            continue
        if "/moe/experts/" in name or "/mlp/experts/" in name:
            format = Q4 if not name.endswith("/down") else Q6
        elif "/shared_expert/" in name or "/shared/" in name or name.endswith("/shared_expert_gate"):
            # The engine binds the shared expert in BF16.
            _assign(recipe, name, "bf16", method=cast_direct)
            continue
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_27b_nvfp4_nvidia(model, recipe, sources):
    """nvidia/Qwen3.8-27B-NVFP4 (ModelOpt AutoQuant) layout: every text MLP
    projection is NVFP4; attention and GDN projections are per-row FP8. The
    source output head is NVFP4, but the runtime registers the vocabulary
    projection only for FP8, so it is dequantised and re-quantised there."""
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        if name == "text/output_head":
            recipe.assign(
                name,
                format=FP8,
                method=fp8_row_maxabs,
                source=source,
                activation_policy="AllowA8",
            )
            continue
        format = (
            "nvfp4"
            if name.startswith("text/layers/") and "/mlp/" in name
            else FP8
        )
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_27b_nvfp4_orcarouter(model, recipe, sources):
    """orcarouter/Qwen3.8-27B-Uncensored-NVFP4 (GPTQ compressed-tensors)
    layout: MLP projections of layers 0..55 are NVFP4 packed; the last eight
    layers' MLP projections and every attention/GDN projection are per-row
    FP8; the embedding and output head remain BF16 and are re-quantised."""
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    recipe.assign("text/output_head", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if (
            not name.startswith("text/layers/")
            or not parameter.projection
        ):
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2])
        format = "nvfp4" if ("/mlp/" in name and layer < 56) else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


_MOE_EXPERT_SOURCE = {
    "gate": "gate_proj",
    "up": "up_proj",
    "down": "down_proj",
}


def _moe_encoded_source(store, parameter, name):
    """Map one routed or shared expert matrix onto its per-expert NVFP4 prefix.

    The MoE description reads routed experts out of a single fused `experts.gate_up_proj`
    tensor with an offset, so the generic factory cannot reach an encoded source for them
    and says so. The compressed-tensors checkpoint stores every expert as its own prefix,
    which is a plain matrix, so the mapping is stated here once instead.
    """
    head, _, tail = name.partition("/moe/")
    layer = head.rsplit("/", 1)[-1]
    if tail.startswith("experts/"):
        expert, _, role = tail[len("experts/") :].partition("/")
        prefix = f"mlp.experts.{expert}."
    else:
        prefix, role = "mlp.shared_expert.", tail.rsplit("/", 1)[-1]
    if role not in _MOE_EXPERT_SOURCE:
        raise ValueError(f"{name}: unknown expert matrix {role!r}")
    leaf = prefix + _MOE_EXPERT_SOURCE[role]
    for root in ("model.language_model.layers.", "model.layers."):
        prefix = f"{root}{layer}.{leaf}"
        if store.has(prefix + ".weight_packed"):
            return compressed_matrix_source(store, prefix, parameter.shape, "nvfp4")
    raise ValueError(f"{name}: no NVFP4 source for {leaf} in {store.path}")


def qwen3_6_35b_a3b_nvfp4(model, recipe, sources):
    """`qwen3_6_35b_a3b` with routed and shared experts imported as NVFP4 instead of Q4/Q5.

    Everything outside the experts keeps the representation of the groupwise recipe, so the
    two artifacts differ in exactly one mechanism and are comparable to each other.
    """
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    quantized = sources["quantized"]
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name or "/moe/shared/" in name:
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=_moe_encoded_source(quantized, parameter, name),
                activation_policy="AllowA4",
            )
        else:
            _assign(recipe, name, Q8)
    # The op takes the routed experts as one plane per bank, so the banks the model declares have
    # to become one parent each. Default packing keeps parents apart when their sources were
    # quantised against different divisors, which is right where the consumer reads one divisor and
    # wrong here: this plane is a stack by construction, and its kernels take the divisor from the
    # row they are reading.
    for names in model.packing_groups:
        # Text layers only: the MTP component declares the same role names and keeps its groupwise
        # Q8 experts, which this recipe does not assign and must not group.
        if all(
            name.startswith("text/layers/")
            and ("/moe/experts/" in name or "/moe/shared/" in name)
            for name in names
        ):
            recipe.group(names)


RECIPES = {
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_q6": qwen3_8_27b_q6,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_8_27b_nvfp4_nvidia": qwen3_8_27b_nvfp4_nvidia,
    "qwen3_8_27b_nvfp4_orcarouter": qwen3_8_27b_nvfp4_orcarouter,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen4_35b_a3b": qwen4_35b_a3b,
    "qwen3_6_35b_a3b_nvfp4": qwen3_6_35b_a3b_nvfp4,
}
