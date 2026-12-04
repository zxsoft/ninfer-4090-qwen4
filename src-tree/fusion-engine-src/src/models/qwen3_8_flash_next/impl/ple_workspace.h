#pragma once

#include "core/arena.h"
#include "models/qwen3_8_flash_next/impl/geometry.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::models::qwen3_8_flash_next::detail {

struct FlashNextPleWorkspace {
    Tensor projected_key;
    Tensor projected_value;
    Tensor gated;
    Tensor normalized_gated;
};

template <class Arena>
FlashNextPleWorkspace allocate_flash_next_ple_workspace(Arena& arena, std::int32_t tokens) {
    return {
        .projected_key    = arena.alloc(DType::BF16, {geometry::kConcat, tokens}, 256),
        .projected_value  = arena.alloc(DType::BF16, {geometry::kHidden, tokens}, 256),
        .gated            = arena.alloc(DType::BF16, {geometry::kConcat, tokens}, 256),
        .normalized_gated = arena.alloc(DType::BF16, {geometry::kConcat, tokens}, 256),
    };
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
