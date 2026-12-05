#include "models/qwen3_8_flash_next/impl/gdn.h"
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstring>
#include "models/qwen3_8_flash_next/impl/geometry.h"

#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/scatter.h"

#include "core/layout.h"
#include "models/qwen3_8_flash_next/impl/gdn_kernels.h"
#include "models/qwen3_8_flash_next/impl/gdn_workspace.h"
#include "models/qwen3_8_flash_next/impl/stage_ledger.h"

#include <algorithm> // [LOCAL-PORT] std::max({...})/std::min({...})
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen3_8_flash_next::detail {
namespace {

// Row-quantised storage from the q-family (q4/q6/q8). The exact-byte validators in this file pin a
// whole payload layout, which is only needed for the two encodings the engine also writes itself
// (bf16 and `fp8_*_ROW_F32`). For the q-family the binder built the Weight from the artifact's own
// declared format and layout, and `ops::linear` re-validates the metadata before launching, so what
// this check has to establish is "the right tensor, at the right shape, in one of the encodings the
// op can consume".
bool row_quant_weight(const Weight& weight, std::int32_t rows, std::int32_t columns) {
    const bool q_family = weight.qtype == QType::Q4_G64_FP16 || weight.qtype == QType::Q5_G64_FP16 ||
                          weight.qtype == QType::Q6_G64_FP16 ||
                          weight.qtype == QType::Q8_G32_FP16;
    return q_family && weight.n == rows && weight.k == columns && weight.ndim == 2 &&
           weight.shape[0] == rows && weight.shape[1] == columns &&
           weight.padded_shape[0] == rows && weight.payload != nullptr;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool exact_tensor(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1 = 1,
                  std::int32_t n2 = 1, std::int32_t n3 = 1) {
    return tensor.dtype == dtype && tensor.ne[0] == n0 && tensor.ne[1] == n1 &&
           tensor.ne[2] == n2 && tensor.ne[3] == n3 && tensor.is_contiguous() &&
           aligned_to(tensor.data, 16);
}

bool exact_bf16_weight(const Weight& weight, std::int32_t rows, std::int32_t columns) {
    return weight.qtype == QType::BF16 && weight.layout == QuantLayout::Contiguous &&
           weight.n == rows && weight.k == columns && weight.ndim == 2 && weight.shape[0] == rows &&
           weight.shape[1] == columns && weight.padded_shape[0] == rows &&
           weight.padded_shape[1] == columns && weight.qdata == weight.payload &&
           weight.payload_bytes >= static_cast<std::uint64_t>(rows) * columns * 2 &&
           aligned_to(weight.qdata, 16);
}

bool exact_fp8_f32_weight(const Weight& weight, std::int32_t rows, std::int32_t columns) {
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(rows) * columns;
    const std::uint64_t scale_offset = (code_bytes + 255U) & ~std::uint64_t{255U};
    const auto* payload              = static_cast<const std::byte*>(weight.payload);
    // 4-byte scale arm: this artifact's FP8 weights are `fp8_e4m3fn_row_f32` ->
    // QType::FP8_E4M3FN_ROW_F32, which is what the rest of this predicate already demands
    // (`scale_dtype == DType::FP32`, `scale_nb[0] == 4`). See the note in `qsa_attention.cpp`.
    return weight.qtype == QType::FP8_E4M3FN_ROW_F32 && weight.layout == QuantLayout::RowScale &&
           weight.scale_dtype == DType::FP32 && weight.group_size == columns &&
           weight.group == columns && weight.n == rows && weight.k == columns && weight.ndim == 2 &&
           weight.shape[0] == rows && weight.shape[1] == columns && weight.shape[2] == 1 &&
           weight.shape[3] == 1 && weight.padded_shape[0] == rows &&
           weight.padded_shape[1] == columns && weight.padded_shape[2] == 1 &&
           weight.padded_shape[3] == 1 && weight.scale_ne[0] == rows && weight.scale_ne[1] == 1 &&
           weight.scale_ne[2] == 1 && weight.scale_ne[3] == 1 && weight.scale_nb[0] == 4 &&
           weight.scale_nb[1] == static_cast<std::int64_t>(rows) * 4 &&
           weight.scale_nb[2] == static_cast<std::int64_t>(rows) * 4 &&
           weight.scale_nb[3] == static_cast<std::int64_t>(rows) * 4 && payload != nullptr &&
           weight.qdata == payload && weight.scales == payload + scale_offset &&
           weight.qhigh == nullptr && weight.high_plane_bytes == 0 &&
           weight.payload_bytes >= scale_offset + static_cast<std::uint64_t>(rows) * 4 &&
           aligned_to(weight.qdata, 16) && aligned_to(weight.scales, 16);
}

} // namespace

std::size_t flash_next_gdn_workspace_capacity_bytes(std::int32_t min_batch,
                                                    std::int32_t max_batch) {
    if (min_batch <= 0 || max_batch < min_batch || max_batch > 8'192) {
        throw std::invalid_argument("Flash-Next GDN workspace requires B in [1,8192]");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_flash_next_gdn_workspace(layout, max_batch);
    {
        auto scope = layout.scope();
        const std::size_t qkvz_ws = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, geometry::kGdnQkvZ, geometry::kHidden, ops::LinearPolicy::AllowA8, 1, max_batch);
        const std::size_t out_ws = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, geometry::kHidden, geometry::kQsaOut, ops::LinearPolicy::AllowA8, 1, max_batch);
        const std::size_t gdn_op_ws =
            ops::gated_delta_net_workspace_capacity_bytes(geometry::kGdnKeyHeads, geometry::kGdnValueHeads, true, max_batch, max_batch);
        (void)layout.alloc_bytes(std::max({qkvz_ws, out_ws, gdn_op_ws}), 256);
    }
    return layout.peak_bytes(256);
}

void flash_next_gdn_decode(const Tensor& input, const GdnWeights& weights,
                           const Tensor& source_slots, const Tensor& destination_slots,
                           Tensor& convolution_states, Tensor& ssm_states,
                           WorkspaceArena& workspace, Tensor& output, cudaStream_t stream,
                           bool aliased_recurrent_scan) {
    const std::int32_t batch = input.ne[1];
    // A converted artifact may keep the fused GDN projections in BF16 (they are built by
    // concatenating several checkpoint tensors, which cannot be row-quantised per source).
    // Third copy of the same predicate (the file-scope `exact_storage_weight` is the other one, and
    // `exact_projection_weight` in qsa_attention.cpp is a fourth): all of them have to accept the
    // q-family, or a q4 container loads and then every GDN call throws "invalid exact target view"
    // the moment a decode graph is captured.
    const auto exact_gdn_weight = [](const Weight& weight, std::int32_t rows, std::int32_t columns) {
        return exact_bf16_weight(weight, rows, columns) ||
               exact_fp8_f32_weight(weight, rows, columns) ||
               row_quant_weight(weight, rows, columns);
    };
    if (!exact_tensor(input, DType::BF16, geometry::kHidden, batch) || batch < 1 || batch > 8 ||
        !exact_tensor(output, DType::BF16, geometry::kHidden, batch) ||
        !exact_tensor(source_slots, DType::I32, batch) ||
        !exact_tensor(destination_slots, DType::I32, batch) ||
        convolution_states.dtype != DType::BF16 || convolution_states.ne[0] != geometry::kGdnInQkv ||
        convolution_states.ne[1] != 3 || convolution_states.ne[2] <= 0 ||
        convolution_states.ne[3] != 1 || !convolution_states.is_contiguous() ||
        !aligned_to(convolution_states.data, 16) ||
        (ssm_states.dtype != DType::FP32 && ssm_states.dtype != DType::BF16) ||
        ssm_states.ne[0] != geometry::kGdnHeadDim || ssm_states.ne[1] != geometry::kGdnHeadDim ||
        ssm_states.ne[2] != geometry::kGdnValueHeads ||
        ssm_states.ne[3] != convolution_states.ne[2] || !ssm_states.is_contiguous() ||
        !aligned_to(ssm_states.data, 16) || !exact_tensor(weights.a_log, DType::BF16, geometry::kGdnValueHeads) ||
        !exact_tensor(weights.convolution, DType::BF16, geometry::kGdnInQkv, 4) ||
        !exact_tensor(weights.dt_bias, DType::BF16, geometry::kGdnValueHeads) ||
        !exact_bf16_weight(weights.a_b_projection, geometry::kGdnAB, geometry::kHidden) ||
        !exact_tensor(weights.norm, DType::BF16, geometry::kGdnValueDim) ||
        !exact_gdn_weight(weights.query_key_value_z, geometry::kGdnQkvZ, geometry::kHidden) ||
        !exact_gdn_weight(weights.output, geometry::kHidden, geometry::kGdnOut) || stream == nullptr) {
        if (std::getenv("NINFER_DEBUG_KV") != nullptr) {
            std::fprintf(stderr,
                         "[gdn] in=(%d,%d) out=(%d,%d) conv=(%d,%d,%d,%d) ssm=(%d,%d,%d,%d)\n"
                         "      a_log=%d conv_w=%d,%d ab=%d,%d norm=%d qkvz=%d,%d out=%d,%d\n",
                         input.ne[0], input.ne[1], output.ne[0], output.ne[1],
                         convolution_states.ne[0], convolution_states.ne[1],
                         convolution_states.ne[2], convolution_states.ne[3], ssm_states.ne[0],
                         ssm_states.ne[1], ssm_states.ne[2], ssm_states.ne[3], weights.a_log.ne[0],
                         weights.convolution.ne[0], weights.convolution.ne[1],
                         weights.a_b_projection.n, weights.a_b_projection.k,
                         weights.norm.ne[0], weights.query_key_value_z.n,
                         weights.query_key_value_z.k, weights.output.n, weights.output.k);
        }
        throw std::invalid_argument("Flash-Next GDN received an invalid exact target view");
    }

    const auto scope              = workspace.scope();
    FlashNextGdnWorkspace scratch = allocate_flash_next_gdn_workspace(workspace, batch);
    ops::linear(input, weights.query_key_value_z, scratch.projected, ops::LinearPolicy::A16Only,
                workspace, stream);
    flash_next_gdn_controls_launch(input, weights, scratch, stream);

    if (aliased_recurrent_scan && batch > 1) {
        for (std::int32_t r = 0; r < batch; ++r) {
            flash_next_gdn_conv_launch(scratch, weights.convolution, source_slots, destination_slots,
                                       convolution_states, stream, 1, r);
            Tensor query_r            = scratch.query.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, 1, batch}).slice(3, r, 1);
            Tensor key_r              = scratch.key.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, 1, batch}).slice(3, r, 1);
            Tensor value_r            = scratch.value.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, 1, batch}).slice(3, r, 1);
            Tensor recurrent_output_r = scratch.recurrent_output.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, 1, batch}).slice(3, r, 1);
            Tensor g_r                = scratch.g.view({geometry::kGdnValueHeads, 1, batch}).slice(2, r, 1);
            Tensor beta_r             = scratch.beta.view({geometry::kGdnValueHeads, 1, batch}).slice(2, r, 1);
            Tensor src_r              = source_slots.slice(0, r, 1);
            Tensor dst_r              = destination_slots.slice(0, r, 1);
            ops::gated_delta_net_batch_update(query_r, key_r, value_r, g_r, beta_r,
                                              1.0F / std::sqrt(128.0F), true, ssm_states,
                                              src_r, dst_r, recurrent_output_r, stream);
        }
    } else {
        flash_next_gdn_conv_launch(scratch, weights.convolution, source_slots, destination_slots,
                                   convolution_states, stream);
        Tensor query            = scratch.query.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, 1, batch});
        Tensor key              = scratch.key.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, 1, batch});
        Tensor value            = scratch.value.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, 1, batch});
        Tensor recurrent_output = scratch.recurrent_output.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, 1, batch});
        Tensor g                = scratch.g.view({geometry::kGdnValueHeads, 1, batch});
        Tensor beta             = scratch.beta.view({geometry::kGdnValueHeads, 1, batch});
        ops::gated_delta_net_batch_update(query, key, value, g, beta, 1.0F / std::sqrt(128.0F), true,
                                          ssm_states, source_slots, destination_slots, recurrent_output,
                                          stream);
    }

    if (std::getenv("NINFER_DEBUG_SAMPLE") != nullptr) {
        static int gdn_call = 0;
        ++gdn_call;
        if (gdn_call >= 29) {
            const auto bad_of = [&](const Tensor& t) {
                const std::size_t n = static_cast<std::size_t>(t.ne[0]) * t.ne[1];
                std::vector<std::uint16_t> host(n);
                cudaMemcpyAsync(host.data(), t.data, n * sizeof(std::uint16_t),
                                cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                std::size_t bad = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(host[i]) << 16U;
                    float v = 0.0F; std::memcpy(&v, &bits, sizeof(v));
                    if (!std::isfinite(v)) { ++bad; }
                }
                return bad;
            };
            std::fprintf(stderr, "[gdn-st] call=%d conv=%zu q=%zu k=%zu v=%zu out=%zu\n", gdn_call,
                         bad_of(scratch.conv_output), bad_of(scratch.query), bad_of(scratch.key),
                         bad_of(scratch.value), bad_of(output));
            if (gdn_call == 30) {
                const auto idx_of = [&](const char* label, const Tensor& t) {
                    const std::size_t cols = static_cast<std::size_t>(t.ne[0]);
                    const std::size_t n = cols * t.ne[1];
                    std::vector<std::uint16_t> host(n);
                    cudaMemcpyAsync(host.data(), t.data, n * sizeof(std::uint16_t),
                                    cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    std::fprintf(stderr, "[gdn-idx] %s ne0=%zu:", label, cols);
                    int shown = 0;
                    for (std::size_t i = 0; i < n && shown < 10; ++i) {
                        const std::uint32_t bits = static_cast<std::uint32_t>(host[i]) << 16U;
                        float v = 0.0F; std::memcpy(&v, &bits, sizeof(v));
                        if (!std::isfinite(v)) {
                            std::fprintf(stderr, " %zu", i);
                            ++shown;
                        }
                    }
                    std::fprintf(stderr, "\n");
                };
                idx_of("q", scratch.query);
                idx_of("k", scratch.key);
                idx_of("v", scratch.value);
                idx_of("conv", scratch.conv_output);
                idx_of("proj", scratch.projected);
            }
        }
    }
    flash_next_gdn_output_gate_launch(scratch, weights.norm, stream);
    ops::linear(scratch.gated_output, weights.output, output, ops::LinearPolicy::A16Only, workspace,
                stream);
}

namespace {
// A converted artifact stores the fused GDN projections in BF16; the original ones are FP8.

bool exact_storage_weight(const Weight& weight) {
    return exact_fp8_f32_weight(weight, geometry::kGdnQkvZ, geometry::kHidden) ||
           exact_bf16_weight(weight, geometry::kGdnQkvZ, geometry::kHidden) ||
           exact_fp8_f32_weight(weight, geometry::kHidden, geometry::kGdnOut) ||
           exact_bf16_weight(weight, geometry::kHidden, geometry::kGdnOut) ||
           row_quant_weight(weight, geometry::kGdnQkvZ, geometry::kHidden) ||
           row_quant_weight(weight, geometry::kHidden, geometry::kGdnOut);
}
} // namespace

void flash_next_gdn_prefill_chunk(const Tensor& input, const GdnWeights& weights,
                                  std::int32_t source_slot, std::int32_t destination_slot,
                                  Tensor& convolution_states, Tensor& ssm_states,
                                  WorkspaceArena& workspace, Tensor& output, cudaStream_t stream) {
    const std::int32_t tokens      = input.ne[1];
    const std::int32_t state_slots = convolution_states.ne[2];
    if (!exact_tensor(input, DType::BF16, geometry::kHidden, tokens) || tokens < 1 ||
        !exact_tensor(output, DType::BF16, geometry::kHidden, tokens) ||
        convolution_states.dtype != DType::BF16 || convolution_states.ne[0] != geometry::kConcat ||
        convolution_states.ne[1] != 3 || convolution_states.ne[2] <= 0 ||
        convolution_states.ne[3] != 1 || !convolution_states.is_contiguous() ||
        !aligned_to(convolution_states.data, 16) ||
        (ssm_states.dtype != DType::FP32 && ssm_states.dtype != DType::BF16) ||
        ssm_states.ne[0] != geometry::kGdnHeadDim || ssm_states.ne[1] != geometry::kGdnHeadDim ||
        ssm_states.ne[2] != geometry::kGdnValueHeads ||
        ssm_states.ne[3] != convolution_states.ne[2] || !ssm_states.is_contiguous() ||
        !aligned_to(ssm_states.data, 16) || !exact_tensor(weights.a_log, DType::BF16, geometry::kGdnValueHeads) ||
        !exact_tensor(weights.convolution, DType::BF16, static_cast<std::size_t>(geometry::kConcat), 4) ||
        !exact_tensor(weights.dt_bias, DType::BF16, geometry::kGdnValueHeads) ||
        !exact_bf16_weight(weights.a_b_projection, geometry::kGdnAB, geometry::kHidden) ||
        !exact_tensor(weights.norm, DType::BF16, geometry::kGdnValueDim) ||
        !(exact_storage_weight(weights.query_key_value_z)) ||
        !(exact_storage_weight(weights.output)) ||
        source_slot < 0 || source_slot >= state_slots || destination_slot < 0 ||
        destination_slot >= state_slots || stream == nullptr) {
        if (std::getenv("NINFER_DEBUG_KV") != nullptr) {
            std::fprintf(stderr,
                         "[gdn-pf] in=(%d,%d) out=(%d,%d) conv=(%d,%d,%d) ssm=(%d,%d,%d,%d) "
                         "alog=%d dtb=%d ab=%d,%d norm=%d qkvz=%d,%d o=%d,%d\n",
                         input.ne[0], input.ne[1], output.ne[0], output.ne[1],
                         convolution_states.ne[0], convolution_states.ne[1],
                         convolution_states.ne[2], ssm_states.ne[0], ssm_states.ne[1],
                         ssm_states.ne[2], ssm_states.ne[3], weights.a_log.ne[0],
                         weights.dt_bias.ne[0], weights.a_b_projection.n,
                         weights.a_b_projection.k, weights.norm.ne[0],
                         weights.query_key_value_z.n, weights.query_key_value_z.k,
                         weights.output.n, weights.output.k);
        }
        throw std::invalid_argument("Flash-Next GDN prefill chunk received an invalid view");
    }

    const auto scope              = workspace.scope();
    FlashNextGdnWorkspace scratch = allocate_flash_next_gdn_workspace(workspace, tokens);
    const ops::LinearPolicy linear_policy =
        tokens >= 16 ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;

    // Stage fingerprint of the prefill chunk. Two runs of the same greedy prompt must agree on
    // every line; the first stage that differs is where the non-determinism enters.
    static int pf_call = 0;
    const int this_call = ++pf_call;
    const bool pf_debug = std::getenv("NINFER_DEBUG_GDN") != nullptr && this_call <= 2;
    const auto pf_report = [&](const char* label, const Tensor& t) {
        if (!pf_debug) { return; }
        const std::size_t n = static_cast<std::size_t>(t.ne[0]) * t.ne[1];
        std::vector<float> vals(n);
        if (t.dtype == DType::FP32) {
            cudaMemcpyAsync(vals.data(), t.data, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        } else {
            std::vector<std::uint16_t> host(n);
            cudaMemcpyAsync(host.data(), t.data, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                            stream);
            cudaStreamSynchronize(stream);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t bits = static_cast<std::uint32_t>(host[i]) << 16U;
                std::memcpy(&vals[i], &bits, sizeof(float));
            }
        }
        cudaStreamSynchronize(stream);
        float lo = 0.0F, hi = 0.0F;
        std::size_t fin = 0, bad = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(vals[i])) { ++bad; continue; }
            if (fin == 0) { lo = hi = vals[i]; } else { lo = std::fminf(lo, vals[i]); hi = std::fmaxf(hi, vals[i]); }
            ++fin;
        }
        std::fprintf(stderr, "[gdnpf] call=%d %s lo=%.4f hi=%.4f bad=%zu\n", this_call, label,
                     static_cast<double>(lo), static_cast<double>(hi), bad);
        const char* dump_dir = std::getenv("NINFER_DUMP_TENSORS");
        if (dump_dir == nullptr || dump_dir[0] == '\0') { return; }
        char stem[256];
        std::snprintf(stem, sizeof(stem), "%s/gdn_%s_c%02d", dump_dir, label, this_call);
        std::FILE* raw = std::fopen((std::string(stem) + ".f32").c_str(), "wb");
        if (raw != nullptr) {
            std::fwrite(vals.data(), sizeof(float), n, raw);
            std::fclose(raw);
        }
        std::FILE* meta = std::fopen((std::string(stem) + ".json").c_str(), "w");
        if (meta != nullptr) {
            std::fprintf(meta, "{\"label\":\"%s\",\"call\":%d,\"ne\":[%d,%d],\"dtype\":\"f32v1\"}\n",
                         label, this_call, t.ne[0], t.ne[1]);
            std::fclose(meta);
        }
    };

    // 1. Projection -> scratch.projected [16384, T]
    ops::linear(input, weights.query_key_value_z, scratch.projected, linear_policy, workspace,
                stream);
    pf_report("projected", scratch.projected);
    stage_ledger_record(stream, FlashNextStageId::GDN_QkvzProjection);

    // 2. Causal conv on rows [0, 10240)
    ops::extract_bf16_columns(scratch.projected, 0, scratch.conv_in, stream);
    Tensor conv_state_in  = convolution_states.slice(2, source_slot, 1).view({geometry::kConcat, 3});
    Tensor conv_state_out = convolution_states.slice(2, destination_slot, 1).view({geometry::kConcat, 3});
    pf_report("conv_in", scratch.conv_in);
    pf_report("conv_state_in", conv_state_in);
    pf_report("convolution_w", weights.convolution);
    ops::causal_conv1d_silu(scratch.conv_in, weights.convolution, conv_state_in, conv_state_out,
                            scratch.conv_output, stream);
    pf_report("conv_output", scratch.conv_output);

    // Extract q, k, v from conv_output. The conv input is fused as q | k | v, each part as wide as
    // its own head count implies -- conv_split_kernel writes exactly that layout (query over
    // [0, kQkRows), key over [kQkRows, 2 * kQkRows), value after). The key offset here used to be
    // geometry::kQsaQkv, which is the *QSA* query width: on Qwen4 that is 4'096, so key was read
    // from the first half of value and the real key plane was never touched.
    constexpr std::size_t kQkRows = static_cast<std::size_t>(geometry::kGdnKeyHeads) *
                                    static_cast<std::size_t>(geometry::kGdnKeyDim);
    ops::extract_bf16_columns(scratch.conv_output, 0, scratch.query, stream);
    ops::extract_bf16_columns(scratch.conv_output, kQkRows, scratch.key, stream);
    ops::extract_bf16_columns(scratch.conv_output, 2 * kQkRows, scratch.value, stream);
    pf_report("query", scratch.query);
    pf_report("key", scratch.key);
    pf_report("value", scratch.value);

    // Extract z from rows [10240, 16384) of scratch.projected
    ops::extract_bf16_columns(scratch.projected, static_cast<std::size_t>(geometry::kConcat), scratch.z, stream);
    stage_ledger_record(stream, FlashNextStageId::GDN_ConvExtracts);

    // 3. Controls -> g [48, T], beta [48, T]
    flash_next_gdn_controls_launch(input, weights, scratch, stream);
    pf_report("g", scratch.g);
    pf_report("beta", scratch.beta);
    stage_ledger_record(stream, FlashNextStageId::GDN_Controls);

    // 4. Gated DeltaNet distinct-state recurrence
    Tensor query            = scratch.query.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, tokens});
    Tensor key              = scratch.key.view({geometry::kGdnHeadDim, geometry::kGdnKeyHeads, tokens});
    Tensor value            = scratch.value.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, tokens});
    Tensor recurrent_output = scratch.recurrent_output.view({geometry::kGdnHeadDim, geometry::kGdnValueHeads, tokens});
    Tensor g                = scratch.g.view({geometry::kGdnValueHeads, tokens});
    Tensor beta             = scratch.beta.view({geometry::kGdnValueHeads, tokens});
    Tensor ssm_in           = ssm_states.slice(3, source_slot, 1).view({geometry::kGdnHeadDim, geometry::kGdnHeadDim, geometry::kGdnValueHeads});
    Tensor ssm_out          = ssm_states.slice(3, destination_slot, 1).view({geometry::kGdnHeadDim, geometry::kGdnHeadDim, geometry::kGdnValueHeads});

    ops::detail::gated_delta_net::chunked::GdnChunkedStageHook gdn_hook{};
    if (FlashNextStageLedger::is_enabled()) {
        gdn_hook.record_stage = [](void*, int stage_id, cudaStream_t s) {
            if (stage_id == 0) {
                stage_ledger_record(s, FlashNextStageId::GDN_Recurrence_PrepareWyWu);
            } else if (stage_id == 1) {
                stage_ledger_record(s, FlashNextStageId::GDN_Recurrence_StatePassing);
            } else if (stage_id == 2) {
                stage_ledger_record(s, FlashNextStageId::GDN_Recurrence_Output);
            }
        };
    }
    ops::gated_delta_net(query, key, value, g, beta, 1.0F / std::sqrt(128.0F), true, workspace,
                         ssm_in, ssm_out, recurrent_output, stream,
                         FlashNextStageLedger::is_enabled() ? &gdn_hook : nullptr);
    pf_report("recurrent_output", scratch.recurrent_output);

    // 5. Output gate & projection
    flash_next_gdn_output_gate_launch(scratch, weights.norm, stream);
    pf_report("gated_output", scratch.gated_output);
    stage_ledger_record(stream, FlashNextStageId::GDN_OutputGate);
    ops::linear(scratch.gated_output, weights.output, output, linear_policy, workspace, stream);
    pf_report("output", output);
    stage_ledger_record(stream, FlashNextStageId::GDN_OutputProjection);
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
