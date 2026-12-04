#pragma once

#include "core/arena.h"
#include "models/qwen3_8_flash_next/impl/geometry.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::models::qwen3_8_flash_next::detail {

inline constexpr int kHyperDownSplitK = 4;

struct FlashNextHyperWorkspace {
    Tensor normalized;
    Tensor low_rank;
    Tensor injection;
    Tensor up_gemm;
    Tensor down_split;
};

template <class Arena>
FlashNextHyperWorkspace allocate_flash_next_hyper_workspace(Arena& arena, std::int32_t tokens) {
    // The prefill up-projection is a Tensor-Core MMA whose tile is 64 columns wide; a token count
    // that is not a multiple of 64 makes the last tile store past the buffer and corrupt whatever
    // follows it in the arena (observed as a NaN block_input column). Round the plane width up.
    // Only the prefill up-projection (a 64-column MMA tile) needs the padded width; single-token
    // decode must keep the exact width, otherwise kernels launched with tokens==1 read the
    // untouched columns and initcheck flags them as uninitialised.
    const std::int32_t padded_tokens = tokens > 8 ? ((tokens + 63) / 64) * 64 : tokens;
    (void)tokens;
    return {
        .normalized = arena.alloc(DType::BF16, {geometry::kConcat, padded_tokens}, 256),
        .low_rank   = arena.alloc(DType::BF16, {geometry::kHcLowRank, padded_tokens}, 256),
        .injection  = arena.alloc(DType::FP32, {4, padded_tokens}, 16),
        .up_gemm    = arena.alloc(DType::BF16, {geometry::kConcat, padded_tokens}, 256),
        .down_split = arena.alloc(DType::FP32, {geometry::kHcLowRank, tokens * kHyperDownSplitK}, 256),
    };
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
