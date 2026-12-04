#pragma once

// Qwen4Exp family geometry.
//
// The Flash-Next port hard-coded one instance of the architecture (48 layers, hidden 2560,
// 512 experts, moe_inter 640). Qwen4-35B-A3B is the same family with a different instance
// (40 layers, hidden 2048, 256 experts, moe_inter 512). Rather than parameterise every CUDA
// kernel, the engine is built for ONE geometry at a time: define NINFER_QWEN4_GEOMETRY and the
// constants below flip. Everything that used a literal must read the constant instead.
//
// Default (no define) = Qwen3.8-Flash-Next, the geometry this tree was ported for.

namespace ninfer::models::qwen3_8_flash_next::detail::geometry {

#ifdef NINFER_QWEN4_GEOMETRY

inline constexpr int kHidden      = 2048;   // text hidden size
inline constexpr int kTextLayers  = 40;     // 30 GDN + 10 QSA
inline constexpr int kExperts     = 256;    // routed experts a layer
inline constexpr int kExpertTopK  = 8;      // routed experts per token
inline constexpr int kMoeInter    = 512;    // routed-expert intermediate width
inline constexpr int kSharedInter = 512;    // shared-expert intermediate width
inline constexpr int kHeadDim     = 256;
inline constexpr int kQsaHeads    = 16;
inline constexpr int kQsaKvHeads  = 2;
inline constexpr int kGdnHeads    = 16;
inline constexpr int kGdnValueHeads = 32;
inline constexpr int kGdnHeadDim  = 128;

#else  // Qwen3.8-Flash-Next

inline constexpr int kHidden      = 2560;
inline constexpr int kTextLayers  = 48;
inline constexpr int kExperts     = 512;
inline constexpr int kExpertTopK  = 10;
inline constexpr int kMoeInter    = 640;
inline constexpr int kSharedInter = 640;
inline constexpr int kHeadDim     = 256;
inline constexpr int kQsaHeads    = 24;
inline constexpr int kQsaKvHeads  = 8;
inline constexpr int kGdnHeads    = 24;
inline constexpr int kGdnValueHeads = 48;
inline constexpr int kGdnHeadDim  = 128;

#endif

// Derived widths the bindings and kernels use.
inline constexpr int kStreams        = 4;                    // hyper-connection streams
inline constexpr int kConcat         = kHidden * kStreams;    // 10240 / 8192
inline constexpr int kExpertGateUp   = 2 * kMoeInter;         // 1280 / 1024
inline constexpr int kQsaQkv         = kQsaHeads * kHeadDim;  // query width (before the gate)
inline constexpr int kQsaOut         = kQsaQkv;               // output projection rows
inline constexpr int kIndexerWidth   = kHidden / 4;           // 640 / 512

} // namespace ninfer::models::qwen3_8_flash_next::detail::geometry
