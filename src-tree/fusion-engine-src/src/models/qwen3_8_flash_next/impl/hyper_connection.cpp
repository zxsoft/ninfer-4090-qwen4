#include "models/qwen3_8_flash_next/impl/hyper_connection.h"

#include "core/layout.h"
#include <cstdio>
#include <cstdlib>
#include "models/qwen3_8_flash_next/impl/geometry.h"
#include "models/qwen3_8_flash_next/impl/hyper_connection_kernels.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen3_8_flash_next::detail {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool exact_bf16_weight(const Weight& weight, std::int32_t rows, std::int32_t columns) {
    return weight.qtype == QType::BF16 && weight.layout == QuantLayout::Contiguous &&
           weight.n == rows && weight.k == columns && weight.ndim == 2 && weight.shape[0] == rows &&
           weight.shape[1] == columns && weight.padded_shape[0] == rows &&
           weight.padded_shape[1] == columns && weight.qdata == weight.payload &&
           weight.payload_bytes >= static_cast<std::uint64_t>(rows) * columns * 2 &&
           aligned_to(weight.qdata, 16);
}

bool exact_norm(const Tensor& norm) {
    return norm.dtype == DType::BF16 && norm.ne[0] == geometry::kConcat && norm.ne[1] == 1 &&
           norm.ne[2] == 1 && norm.ne[3] == 1 && norm.is_contiguous() && aligned_to(norm.data, 16);
}

void validate_common(const Tensor& hidden, const Tensor& block_input,
                     const FlashNextHyperWorkspace& scratch) {
    const std::int32_t tokens = hidden.ne[1];
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != geometry::kConcat || hidden.ne[2] != 1 ||
        hidden.ne[3] != 1 || tokens < 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16) || block_input.dtype != DType::BF16 ||
        block_input.ne[0] != geometry::kHidden || block_input.ne[1] != tokens || block_input.ne[2] != 1 ||
        block_input.ne[3] != 1 || !block_input.is_contiguous() ||
        !aligned_to(block_input.data, 16) || scratch.normalized.dtype != DType::BF16 ||
        scratch.normalized.ne[0] != geometry::kConcat || scratch.normalized.ne[1] < tokens ||
        scratch.low_rank.dtype != DType::BF16 || scratch.low_rank.ne[0] != geometry::kHcLowRank ||
        scratch.low_rank.ne[1] < tokens || scratch.injection.dtype != DType::FP32 ||
        scratch.injection.ne[0] != geometry::kStreams || scratch.injection.ne[1] < tokens ||
        scratch.up_gemm.dtype != DType::BF16 || scratch.up_gemm.ne[0] != geometry::kConcat ||
        scratch.up_gemm.ne[1] < tokens || scratch.down_split.dtype != DType::FP32 ||
        scratch.down_split.ne[0] != geometry::kHcLowRank ||
        scratch.down_split.ne[1] < tokens * kHyperDownSplitK ||
        !scratch.normalized.is_contiguous() || !scratch.low_rank.is_contiguous() ||
        !scratch.injection.is_contiguous() || !scratch.up_gemm.is_contiguous() ||
        !scratch.down_split.is_contiguous() ||
        !aligned_to(scratch.normalized.data, 16) ||
        !aligned_to(scratch.low_rank.data, 16) || !aligned_to(scratch.injection.data, 16) ||
        !aligned_to(scratch.up_gemm.data, 16) || !aligned_to(scratch.down_split.data, 16)) {
        if (std::getenv("NINFER_DEBUG_KV") != nullptr) {
            std::fprintf(stderr,
                         "[hyper] hidden=(%d,%d) block=(%d,%d) norm=(%d,%d) low=(%d,%d) inj=(%d,%d) up=(%d,%d) down=(%d,%d,%d)\n",
                         hidden.ne[0], hidden.ne[1], block_input.ne[0], block_input.ne[1],
                         scratch.normalized.ne[0], scratch.normalized.ne[1],
                         scratch.low_rank.ne[0], scratch.low_rank.ne[1], scratch.injection.ne[0],
                         scratch.injection.ne[1], scratch.up_gemm.ne[0], scratch.up_gemm.ne[1],
                         scratch.down_split.ne[0], scratch.down_split.ne[1],
                         scratch.down_split.ne[2]);
        }
        throw std::invalid_argument("Flash-Next hyper connection received invalid exact tensors");
    }
}

} // namespace

std::size_t flash_next_hyper_workspace_capacity_bytes(std::int32_t min_tokens,
                                                      std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("Flash-Next hyper workspace requires positive tokens");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_flash_next_hyper_workspace(layout, max_tokens);
    return layout.peak_bytes(256);
}

void flash_next_hyper_prepare(const Tensor& hidden, const HyperConnectionWeights& weights,
                              FlashNextHyperWorkspace& scratch, Tensor& block_input,
                              cudaStream_t stream) {
    if (std::getenv("NINFER_DEBUG_SAMPLE") != nullptr) {
        static int call = 0;
        std::fprintf(stderr, "[mix-api] call=%d tokens=%d h=%p out=%p caller=%p\n", ++call,
                     hidden.ne[1], hidden.data, block_input.data, __builtin_return_address(0));
    }
    validate_common(hidden, block_input, scratch);
    if (!exact_norm(weights.norm) || !exact_bf16_weight(weights.input_mix_down, geometry::kHcLowRank, geometry::kConcat) ||
        !exact_bf16_weight(weights.input_mix_up, static_cast<std::size_t>(geometry::kConcat),
                           geometry::kHcLowRank) ||
        !exact_bf16_weight(weights.block_inject, geometry::kStreams, geometry::kConcat) || stream == nullptr) {
        if (std::getenv("NINFER_DEBUG_KV") != nullptr) {
            std::fprintf(stderr,
                         "[hyper-w] norm=%d,%d,%d down=%d,%d up=%d,%d inj=%d,%d\n",
                         weights.norm.ne[0], weights.norm.ne[1], weights.norm.ne[2],
                         weights.input_mix_down.n, weights.input_mix_down.k,
                         weights.input_mix_up.n, weights.input_mix_up.k,
                         weights.block_inject.n, weights.block_inject.k);
        }
        throw std::invalid_argument("Flash-Next hyper connection received invalid weights");
    }
    flash_next_hyper_prepare_launch(hidden, weights, scratch, block_input, stream);
}

void flash_next_hyper_inject(const Tensor& block_output, const Tensor& injection, Tensor& hidden,
                             cudaStream_t stream) {
    const std::int32_t tokens = hidden.ne[1];
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != geometry::kConcat || hidden.ne[2] != 1 ||
        hidden.ne[3] != 1 || tokens < 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16) || block_output.dtype != DType::BF16 ||
        block_output.ne[0] != geometry::kHidden || block_output.ne[1] != tokens ||
        !block_output.is_contiguous() || !aligned_to(block_output.data, 16) ||
        injection.dtype != DType::FP32 || injection.ne[0] != 4 || injection.ne[1] < tokens ||
        !injection.is_contiguous() || !aligned_to(injection.data, 16) || stream == nullptr) {
        throw std::invalid_argument("Flash-Next hyper injection received invalid exact tensors");
    }
    flash_next_hyper_inject_launch(block_output, injection, hidden, stream);
}

void flash_next_hyper_mix(const Tensor& hidden, const HyperMixerWeights& weights,
                          FlashNextHyperWorkspace& scratch, Tensor& block_input,
                          cudaStream_t stream) {
    validate_common(hidden, block_input, scratch);
    if (!exact_norm(weights.norm) || !exact_bf16_weight(weights.input_mix_down, geometry::kHcLowRank, geometry::kConcat) ||
        !exact_bf16_weight(weights.input_mix_up, static_cast<std::size_t>(geometry::kConcat),
                           geometry::kHcLowRank) || stream == nullptr) {
        throw std::invalid_argument("Flash-Next hyper mixer received invalid weights");
    }
    flash_next_hyper_mix_launch(hidden, weights, scratch, block_input, stream);
    if (std::getenv("NINFER_DEBUG_SYNC") != nullptr) {
        // Bisect helper: force a device-wide sync at the end of every decode round so a fault from
        // the round's tail surfaces here instead of at the next round's first stream sync.
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[sync-round] mixer end fault: %s\n", cudaGetErrorString(e));
            std::fflush(stderr);
            std::abort();
        }
        std::fprintf(stderr, "[sync-round] ok tokens=%d\n", hidden.ne[1]);
    }
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
