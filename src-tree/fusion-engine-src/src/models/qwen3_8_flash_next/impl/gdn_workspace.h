#pragma once

#include "core/arena.h"
#include "models/qwen3_8_flash_next/impl/geometry.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::models::qwen3_8_flash_next::detail {

struct FlashNextGdnWorkspace {
    Tensor projected;
    Tensor conv_in;
    Tensor conv_output;
    Tensor query;
    Tensor key;
    Tensor value;
    Tensor z;
    Tensor recurrent_output;
    Tensor gated_output;
    Tensor g;
    Tensor beta;
};

template <class Arena>
FlashNextGdnWorkspace allocate_flash_next_gdn_workspace(Arena& arena, std::int32_t tokens) {
    return {
        .projected        = arena.alloc(DType::BF16, {geometry::kGdnQkvZ, tokens}, 256),
        .conv_in          = arena.alloc(DType::BF16, {geometry::kConcat, tokens}, 256),
        .conv_output      = arena.alloc(DType::BF16, {geometry::kConcat, tokens}, 256),
        .query            = arena.alloc(DType::BF16, {geometry::kGdnKeyDim * geometry::kGdnKeyHeads, tokens}, 256),
        .key              = arena.alloc(DType::BF16, {geometry::kGdnKeyDim * geometry::kGdnKeyHeads, tokens}, 256),
        .value            = arena.alloc(DType::BF16, {geometry::kGdnOut, tokens}, 256),
        .z                = arena.alloc(DType::BF16, {geometry::kGdnOut, tokens}, 256),
        .recurrent_output = arena.alloc(DType::BF16, {geometry::kGdnOut, tokens}, 256),
        .gated_output     = arena.alloc(DType::BF16, {geometry::kGdnOut, tokens}, 256),
        .g                = arena.alloc(DType::FP32, {geometry::kGdnValueHeads, tokens}, 16),
        .beta             = arena.alloc(DType::FP32, {geometry::kGdnValueHeads, tokens}, 16),
    };
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
