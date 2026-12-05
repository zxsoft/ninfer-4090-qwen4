# QUICKSTART — Qwen4-35B-A3B on one 24 GB RTX 4090

> English first, 中文在后. Every number here was measured on the machine described at the bottom.

**Goal:** run a 35B-parameter MoE (Qwen4-35B-A3B: 40 layers, 256 experts top-8, GDN + indexed
sparse attention, hyper-connections, a 10M-row per-layer-embedding table, 1 M-token context) on a
single consumer card — and know exactly how fast it is and how to check that it is right.

There are two paths in this repository. **Path A is the fast one and the one we serve from.**
Path B is our own engine port, kept as a research record.

| Path | Decode | 4K prefill | Context | Effort |
|---|---:|---:|---|---|
| **A. Strata** (source build, `q4_lite` geometry) | **219.4 tok/s** | **6,341 tok/s** | 1,007,714 verified | ~20 min, mostly downloads |
| B. ninfer port (this repo's own work) | 111.7 tok/s | 172 tok/s | 262,144 cap | days of debugging; documented here |
| (reference) llama.cpp + UD-IQ4_XS | 147.6 tok/s | — | 131 K | the untouched fallback unit |

---

## Path A — Strata, the fast path

### A1. Prerequisites

- RTX 4090 / 24 GB (any `sm_89` card works; change `CMAKE_CUDA_ARCHITECTURES`)
- CUDA 13 toolkit, `cmake` ≥ 3.27, `ninja`, ~90 GB free disk, ~100 GB free RAM for the 1 M config
- The model as GGUF: `Qwen4-35B-A3B-UD-IQ4_XS` (two shards, 32 GB) from Unsloth
- Network: GitHub is reachable only through a mirror in some networks; the commands below use
  `https://gh-proxy.com/` as a prefix. Drop it where GitHub is directly reachable.

### A2. Build the engine **for this model's shape**

The engine is compiled per model geometry — this is the single most important sentence in this
document. A prebuilt engine only carries the shape it was built for, and loading another shape
fails with `native experts: expert geometry is not whole blocks`.

```sh
git clone --depth 1 https://gh-proxy.com/https://github.com/Niko1221/Strata.git ~/strata-src
cmake -S ~/strata-src/engine -B /tmp/build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite
cmake --build /tmp/build-q4lite --target strata -j 12   # 149 steps, ~40 s
```

`q4_lite.hpp` is our model exactly: hidden 2048, 40 layers, 16:2 heads, 32 GDN value heads,
256 experts top-8, ff 512, hc rank 256, one in-file MTP layer.

### A3. Two conversions (the published GGUF is llama.cpp's layout)

```sh
# 1) trunk view: block_count 41 -> 40 (the MTP block blk.40 is left out) and the merged tensors
#    attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject split in llama.cpp's order.
python ~/strata-src/terminal/tools/qwen4_split_gguf.py \
  --gguf ~/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out ~/strata-q4/qwen4-trunk40.gguf
#   -> 1021 tensors, trunk 40, 320 splits

# 2) pack (dense tensors + index; experts stay in the GGUF)
python ~/strata-src/terminal/tools/iq_pack.py \
  --gguf ~/strata-q4/qwen4-trunk40.gguf --out ~/strata-q4/pack-trunk40 --compat-bf16
#   -> 901 tensors, 252 native, 382 converted, max |err| 0.0156

# 3) a uniform expert ranking (40 layers x 256 experts)
python ~/strata-src/terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 --out ~/strata-q4/expert-profile.bin
```

### A4. Run it

```sh
/tmp/build-q4lite/strata \
  --pack ~/strata-q4/pack-trunk40 \
  --native ~/strata-q4/qwen4-trunk40.gguf \
  --native-dense-gguf ~/strata-q4/qwen4-trunk40.gguf \
  --ple-gguf ~/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --expert-profile ~/strata-q4/expert-profile.bin \
  --expert-cache auto --prefill 4096 --spec 2 \
  --max-context 32768 --kv fp16 \
  --tokens "760,6511,314,9338,369" --max-new 200 --gpu 0
```

`--ple-gguf` must be **shard 2** (it holds the per-layer table). For 1 M context add
`--max-context 1048576 --kv int8 --kv-resident 20480 --prefill 8192`.

### A5. Serve it

```sh
python -m serve.server --engine strata \
  --config ~/strata-q4/serve.json --port 8085 --host 127.0.0.1
curl -s http://127.0.0.1:8085/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-35b-a3b",
  "messages":[{"role":"user","content":"What is the capital of France? One word."}],
  "max_tokens":16,"temperature":0,
  "chat_template_kwargs":{"enable_thinking":false}}'
```

Thinking must be switched off for short answers, otherwise the whole budget goes to
`reasoning_content` and `content` comes back empty. Both `chat_template_kwargs.enable_thinking=false`
and `reasoning_effort="none"` work.

### A6. Check it (do not trust "it runs")

```sh
# official benchmark (219.4 tok/s decode, 6.3-6.9k tok/s prefill on this machine)
python ~/strata-src/terminal/tools/strata_bench.py --url http://127.0.0.1:8085 --runs 2 --long

# 1 M-token needle: put a code at 20% depth, ask for it back
python /tmp/needle.py 1000000 8086      # -> answer ZQ-7741-KESTREL, prefill 4,848 tok/s
```

Measured here: 353,738 / 682,448 / 1,007,714-token needles all answered correctly, at
7,731 / 6,148 / 4,848 tok/s prefill. Long context degrades linearly, it does not fall over.

---

## Path B — the ninfer port

`docs/NOTES-qwen4.md` (238 rounds) is the log; the short version:

```sh
cmake -S src-tree/fusion-engine-src -B /tmp/build-qwen4 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_FLAGS=-DNINFER_QWEN4_GEOMETRY
cmake --build /tmp/build-qwen4 --parallel 12 --target ninfer ninfer-serve
NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy NINFER_FLASH_NEXT_EXPERTS_HOST=0 \
  /tmp/build-qwen4/apps/ninfer ~/models/qwen4-fp8.ninfer --no-cuda-graph \
  --max-context 2048 --prompt "What is the capital of France? One word." \
  --max-new 16 --greedy --no-thinking
```

It works, it is bit-wise deterministic, and it is 1.32× slower than llama.cpp — the reasons are in
README §5 and §8. Keep it for what it is: a stage-by-stage verified port and a map of the 20+
hard-coded shapes a model port runs into.

---

## Machine used for every number on this page

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24 GiB, `sm_89`, driver 620.70.06 |
| CPU / RAM | Intel i9-13900KF (24C/32T, **no AVX-512**) / 125.6 GiB DDR5 |
| CUDA | 13 (engine built with `CMAKE_CUDA_ARCHITECTURES=89`) |
| Model | `Qwen4-35B-A3B-UD-IQ4_XS` (Unsloth), 32 GB in two shards |
| Reference | llama.cpp `b1-d293b7d`, UD-IQ4_XS, `-ngl 99 -c 131072` → 147.6 tok/s |

---

# QUICKSTART（中文）

**目标**：在单张 24 GB 消费级显卡上跑 35B 参数 MoE（Qwen4-35B-A3B：40 层、256 专家 top-8、
GDN + 稀疏索引注意力、hyper-connection、1000 万行的逐层嵌入表、1M token 上下文），并且知道
它到底多快、怎么验它是对的。

本仓库有两条路径，**A 是快的、也是我们对外服务的**；B 是我们自己的引擎移植，作为研究记录保留。

| 路径 | decode | 4K prefill | 上下文 |
|---|---:|---:|---|
| **A. Strata**（源码按 `q4_lite` 几何编译） | **219.4 tok/s** | **6,341 tok/s** | 实测 1,007,714 token 答对 |
| B. ninfer 移植（本仓库自己的活） | 111.7 tok/s | 172 tok/s | 硬上限 262,144 |
| （参照）llama.cpp + UD-IQ4_XS | 147.6 tok/s | — | 131K |

**最关键的一句话**：Strata 的引擎是**按模型几何编译**的。预编译的二进制只带它编译时的形状，
拿别的形状的模型去加载就会报 `native experts: expert geometry is not whole blocks`。
所以要 `-DSTRATA_GEOMETRY=q4_lite`（`q4_lite.hpp` 就是这个模型：hidden 2048、40 层、16:2 头、
32 GDN value heads、256 专家 top-8、ff 512、hc 256、1 个文件内 MTP 层）。

步骤与英文部分一一对应：A2 编译引擎 → A3 两次转换（拆 trunk 40 + 打包 + 生成 expert profile）
→ A4 运行 → A5 起 OpenAI 兼容服务 → A6 验收（官方 bench + 100 万 token needle）。

注意三点：
1. `--ple-gguf` 必须是**第 2 个分片**（逐层嵌入表在那儿）；
2. 短回答必须关思考（`chat_template_kwargs.enable_thinking=false` 或
   `reasoning_effort="none"`），否则 budget 全被 `reasoning_content` 吃光、`content` 为空；
3. 判断"能不能用"不要只看"加载成功"——要用 needle 这类**能从长文里捞回事实**的判据。

本机实测：353,738 / 682,448 / 1,007,714 token 的 needle 全部答对，prefill 分别
7,731 / 6,148 / 4,848 tok/s（长上下文是线性变慢，不是塌方）。
