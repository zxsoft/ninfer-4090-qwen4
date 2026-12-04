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
inline constexpr int kPleRowsPerShard = 1'250'028;   // per PLE shard
inline constexpr int kQsaLayers       = 10;     // indexed_attention blocks
inline constexpr int kGdnLayers       = 30;     // linear_attention blocks
inline constexpr int kQsaHeads    = 16;
inline constexpr int kQsaKvHeads  = 2;
inline constexpr int kGdnKeyHeads = 16;   // linear_num_key_heads (both instances)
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
inline constexpr int kPleRowsPerShard = 2'500'012;   // per PLE shard
inline constexpr int kQsaLayers       = 12;
inline constexpr int kGdnLayers       = 36;
inline constexpr int kQsaHeads    = 24;
inline constexpr int kQsaKvHeads  = 2;   // 13312 = 2*6144 + 2*512 反推
inline constexpr int kGdnKeyHeads = 16;   // linear_num_key_heads (both instances)
inline constexpr int kGdnValueHeads = 48;
inline constexpr int kGdnHeadDim  = 128;

#endif

// Derived widths the bindings and kernels use.
inline constexpr int kStreams        = 4;                    // hyper-connection streams
inline constexpr int kConcat         = kHidden * kStreams;    // 10240 / 8192
inline constexpr int kExpertGateUp   = 2 * kMoeInter;         // 1280 / 1024
inline constexpr int kQsaQkv         = kQsaHeads * kHeadDim;      // query width (before the gate)
inline constexpr int kQsaKvWidth     = kQsaKvHeads * kHeadDim;    // 512 both instances
inline constexpr int kQsaOut         = kQsaQkv;                   // output projection rows
// Fused query+gate+key+value projection: query and its gate are stored back to back
// (q_gate_order = all_query_heads_then_all_gate_heads), then the two KV heads.
// Flash-Next: 2*6144 + 2*512 = 13312; Qwen4: 2*4096 + 2*512 = 9216.
inline constexpr int kQsaQkvFused    = 2 * kQsaQkv + 2 * kQsaKvWidth;
// The indexer's query/key projection fuses query with key. Flash-Next stores 640 rows
// (hidden/4); Qwen4 stores 640 too, but as hidden/4 + indexer head dim (512 + 128).
#ifdef NINFER_QWEN4_GEOMETRY
inline constexpr int kIndexerWidth   = kHidden / 4 + 128;               // 640 (512+128)
#else
inline constexpr int kIndexerWidth   = kHidden / 4;                     // 640
#endif
inline constexpr int kIndexerHeadDim = 128;                       // both instances
inline constexpr int kPleWidth        = kHidden / 16;     // 160 / 128 u4 codes per row
inline constexpr int kHcLowRank     = kHidden / 8;             // 320 (2560/8) / 256 (2048/8)
inline constexpr int kGdnKeyDim      = 128;                       // linear_key_head_dim
inline constexpr int kGdnValueDim    = 128;                       // linear_value_head_dim
// GDN input projection: query+key are per key head, value per value head.
// Flash-Next: 2*16*128 + 48*128 = 10240; Qwen4: 2*16*128 + 32*128 = 8192.
inline constexpr int kGdnInQkv       = 2 * kGdnKeyHeads * kGdnKeyDim + kGdnValueHeads * kGdnValueDim;
inline constexpr int kGdnZ           = kGdnValueHeads * kGdnValueDim;   // 6144 / 4096
// The container fuses query/key/value/z into one FP8 projection:
// Flash-Next 10240 + 6144 = 16384; Qwen4 8192 + 4096 = 12288.
inline constexpr int kGdnQkvZ        = kGdnInQkv + kGdnZ;
inline constexpr int kGdnAB          = 2 * kGdnValueHeads;        // a/b projections: 96 / 64
inline constexpr int kGdnOut         = kGdnValueHeads * kGdnHeadDim;  // 6144 / 4096

// The default instance must reproduce, to the digit, the literals the port hard-coded before this
// header existed. These assertions are the refactor's equivalence proof: if any formula drifts,
// the build fails instead of a container failing to bind at runtime.
#ifndef NINFER_QWEN4_GEOMETRY
static_assert(kHidden == 2560);
static_assert(kPleRowsPerShard == 2'500'012);
static_assert(kPleWidth == 160);
static_assert(kTextLayers == 48);
static_assert(kExperts == 512);
static_assert(kMoeInter == 640);
static_assert(kSharedInter == 640);
static_assert(kStreams == 4);
static_assert(kConcat == 10240);
static_assert(kExpertGateUp == 1280);
static_assert(kQsaQkv == 6144);
static_assert(kQsaKvWidth == 512);
static_assert(kQsaQkvFused == 13312);
static_assert(kQsaOut == 6144);
static_assert(kIndexerWidth == 640);
static_assert(kGdnInQkv == 10240);
static_assert(kGdnZ == 6144);
static_assert(kGdnQkvZ == 16384);
static_assert(kGdnAB == 96);
static_assert(kHcLowRank == 320);
static_assert(kGdnOut == 6144);
#else
static_assert(kHidden == 2048);
static_assert(kPleRowsPerShard == 1'250'028);
static_assert(kPleWidth == 128);
static_assert(kTextLayers == 40);
static_assert(kExperts == 256);
static_assert(kMoeInter == 512);
static_assert(kConcat == 8192);
static_assert(kExpertGateUp == 1024);
static_assert(kQsaQkv == 4096);
static_assert(kQsaQkvFused == 9216);
static_assert(kQsaOut == 4096);
static_assert(kIndexerWidth == 640);
static_assert(kGdnInQkv == 8192);
static_assert(kGdnZ == 4096);
static_assert(kGdnQkvZ == 12288);
static_assert(kGdnAB == 64);
static_assert(kHcLowRank == 256);
static_assert(kGdnOut == 4096);
#endif

} // namespace ninfer::models::qwen3_8_flash_next::detail::geometry
