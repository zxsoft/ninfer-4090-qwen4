#pragma once
#include "models/qwen3_8_flash_next/impl/geometry.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::models::qwen3_8_flash_next::detail {

struct FlashNextQsaAttentionWorkspace {
    Tensor projected;
    Tensor query;
    Tensor gate;
    Tensor key;
    Tensor value;
    Tensor attended;
    Tensor gated;
};

template <class Arena>
FlashNextQsaAttentionWorkspace allocate_flash_next_qsa_attention_workspace(Arena& arena,
                                                                           std::int32_t tokens) {
    return {
        .projected = arena.alloc(DType::BF16, {geometry::kQsaQkvFused, tokens}, 256),
        .query     = arena.alloc(DType::BF16, {geometry::kHeadDim, geometry::kQsaHeads, tokens}, 256),
        .gate =
            arena.alloc(DType::BF16, {geometry::kQsaQkv, tokens}, 256),
        .key       = arena.alloc(DType::BF16, {geometry::kHeadDim, geometry::kQsaKvHeads, tokens}, 256),
        .value     = arena.alloc(DType::BF16, {geometry::kHeadDim, geometry::kQsaKvHeads, tokens}, 256),
        .attended  = arena.alloc(DType::BF16, {geometry::kHeadDim, geometry::kQsaHeads, tokens}, 256),
        .gated     = arena.alloc(DType::BF16, {geometry::kQsaQkv, tokens}, 256),
    };
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
