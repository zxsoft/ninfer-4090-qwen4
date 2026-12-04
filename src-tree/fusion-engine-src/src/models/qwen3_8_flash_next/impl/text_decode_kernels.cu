#include "models/qwen3_8_flash_next/impl/text_decode_kernels.h"

#include "core/device.h"
#include "models/qwen3_8_flash_next/impl/geometry.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::qwen3_8_flash_next::detail {

namespace {
constexpr int kHidden  = geometry::kHidden;
constexpr int kConcat  = 4 * kHidden;

__global__ void repeat_embedding_kernel(const __nv_bfloat16* __restrict__ embedding,
                                        __nv_bfloat16* __restrict__ hyper_hidden, int batch) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= kHidden || b >= batch) return;
    // Both the bound and the embedding stride are kHidden: they were pinned to Flash-Next's 2'560,
    // so on Qwen4 every stream of every batch past the first read past the embedding tensor
    // (initcheck flagged this kernel as reading uninitialised memory).
    const auto val = embedding[static_cast<std::int64_t>(b) * kHidden + d];
    const std::int64_t base        = static_cast<std::int64_t>(b) * kConcat + d;
    hyper_hidden[base + 0 * kHidden] = val;
    hyper_hidden[base + 1 * kHidden] = val;
    hyper_hidden[base + 2 * kHidden] = val;
    hyper_hidden[base + 3 * kHidden] = val;
}

} // namespace

void repeat_embedding_to_hyper_streams(const Tensor& embedding, Tensor& hyper_hidden,
                                        cudaStream_t stream) {
    const int batch = embedding.ne[1];
    dim3 grid((kHidden + 255) / 256, batch);
    repeat_embedding_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data),
        static_cast<__nv_bfloat16*>(hyper_hidden.data), batch);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::qwen3_8_flash_next::detail
