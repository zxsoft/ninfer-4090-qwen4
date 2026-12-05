# Qwen4-35B-A3B on a single 24 GB RTX 4090 — NInfer engine port

> **Bilingual / 双语.** English first, 中文在后（same content, not a summary).
> Status as of 2026-12-05. Every number on this page was measured on the machine described in
> [§2](#2-test-machine).

**What this is.** A working port of the NInfer inference engine to
**Qwen4-35B-A3B** — a 35B-parameter mixture-of-experts model (40 layers, 256 routed experts
top-8, gated-delta-net *and* indexed-sparse attention, hyper-connections, per-layer-embedding
tables) — running on **one consumer 24 GB card** with a 36 GB checkpoint.

> **Status (2026-12-05): done and serving.** A `strata` source build compiled for this model's
> exact shape runs Qwen4-35B-A3B at **219.4 tok/s decode** (llama.cpp: 147.6) with a
> **1,007,714-token** verified context, behind a systemd unit that answered **120/120** soak
> requests with zero errors. The ninfer port below is kept as the research record (111.7 tok/s).
> Start with [QUICKSTART.md](QUICKSTART.md).
>
> **New here? [QUICKSTART.md](QUICKSTART.md)** takes you from zero to a running
> service in ~20 minutes, with the commands and the numbers to check it.

## Two engines, and the measurements that decided between them

This repository carries **two independent ways to run Qwen4-35B-A3B on one 24 GB card**, and the
numbers below are why the second one is now the primary path:

| Engine | Decode | 4K prompt prefill | 16K prompt prefill | Context | Where it comes from |
|---|---:|---:|---:|---|---|
| **Strata** (source build, `q4_lite` geometry) | **219.4 tok/s** | **6,341 tok/s** | **6,935 tok/s** | **1,007,714 tokens answered a needle correctly here** | not "our" engine — [Niko1221/Strata](https://github.com/Niko1221/Strata), built from source for this model's exact shape |
| llama.cpp + UD-IQ4_XS | 147.6 tok/s | — | — | 131K (`qwen4.service`) | the fallback line, untouched |
| **ninfer** (the port this repository documents) | 111.7 tok/s | 172 tok/s | — | 262,144 hard cap | our own work, 20+ geometry/numeric defects fixed |

Strata's numbers come from its own benchmark tool (`tools/strata_bench.py`, 2 runs, medians),
report kept at
[docs/bench-results/2026-12-05-community-rtx-4090-qwen4-35b-a3b](docs/bench-results/2026-12-05-community-rtx-4090-qwen4-35b-a3b/README.md);
so they are directly comparable to the 147.6 tok/s llama.cpp baseline measured on the same machine.

**Why Strata wins, in one sentence:** its engine is *compiled per model shape*
(`-DSTRATA_GEOMETRY=q4_lite`, and `q4_lite.hpp` is exactly this model: hidden 2048, 40 layers,
16:2 heads, 256 experts top-8, ff 512, hc rank 256, one in-file MTP layer), which lets it keep
10,240 experts resident and stream the rest, whereas the port ran into one hard-coded shape after
another. The full story — including the wrong conclusion this repository published first — is in
[docs/STRATA-突破-源码构建成功-20261205.md](docs/STRATA-突破-源码构建成功-20261205.md).

Reproducing the Strata path (the published GGUF needs two conversions first):

```sh
git clone --depth 1 https://gh-proxy.com/https://github.com/Niko1221/Strata.git ~/strata-src
cmake -S ~/strata-src/engine -B /tmp/build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite
cmake --build /tmp/build-q4lite --target strata -j 12

python ~/strata-src/terminal/tools/qwen4_split_gguf.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out qwen4-trunk40.gguf
python ~/strata-src/terminal/tools/iq_pack.py \
  --gguf qwen4-trunk40.gguf --out pack-trunk40 --compat-bf16
python ~/strata-src/terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin

# serve (OpenAI /v1 + Anthropic /v1/messages)
python -m serve.server --engine strata --config serve.json --port 8085
```

`serve.json` is in [docs/STRATA-突破-源码构建成功-20261205.md](docs/STRATA-突破-源码构建成功-20261205.md).

**What the ninfer port is still worth.** It is a from-zero implementation whose every stage was
verified element-wise against a torch reference, and the 20+ defects it fixed (see §8) are a
documented map of what "porting a model to someone else's kernels" actually costs. It also carries
an independent host-tiered KV design. It is slower and capped at 256K, so it is a research record
rather than the serving path.

---

**What works right now.** The model generates **correct, coherent, bit-wise reproducible** text
through both a CLI and an OpenAI-compatible HTTP service. It is **not yet faster than
llama.cpp**, and this page says so plainly, with the reason and the numbers
([§5](#5-why-it-is-still-slower-than-llamacpp)).

---

## English

### 1. Results at a glance

| Item | Value |
|---|---|
| Correct generation | ✅ e.g. *"What is the capital of France?"* → `Paris`; *"2+2?"* → `4`; Romeo & Juliet → `Shakespeare`; coherent Chinese and English long-form |
| Bit-wise determinism | ✅ same greedy prompt, three runs, identical output hash |
| Decode throughput, best (FP8 container incl. output head, all experts resident) | **111.7 tok/s** (400-token slope; gate-verified) |
| Decode throughput, host-tiered experts | 75 tok/s (FP8 container) / 51.6 tok/s (bf16 container) |
| Prefill throughput | **172 tok/s**; TTFT ≈ 200–360 ms |
| llama.cpp + UD-IQ4_XS, same prompt & length | **147.6 tok/s** → we are **1.32× slower** (was 2.9×) |
| Checkpoint | 29.80 GiB (FP8) / 34.08 GiB (bf16), **4.61–5.27 bits/parameter** effective |
| Fixes landed in this port | **20+** (all "Flash-Next literal left behind" class) |

Sample outputs (verbatim, `--greedy --no-thinking`):

```
>>> What is the capital of France? Answer with one word.
Paris

>>> 用一句话解释什么是熵。
熵是衡量一个系统无序程度或随机性的物理量，它描述了能量在系统中不可被利用来做功的分散状态。

>>> Explain in three sentences why the sky is blue.
Sunlight reaching Earth's atmosphere contains all colors of the spectrum, but gases in the air —
particularly nitrogen and oxygen — scatter shorter wavelengths like blue and violet much more
strongly than longer ones like red. This phenomenon, known as Rayleigh scattering, causes blue
light to bounce around in every direction, filling the sky with a ...
```

### 2. Test machine

| | |
|---|---|
| GPU | NVIDIA RTX 4090, 24,564 MiB, sm_89 (no FP4 tensor cores) |
| Driver/toolkit | CUDA 13 (`~/miniforge3/envs/cuda13`) |
| Host disk | NVMe, 46 GB free at the time of the conversion |
| llama.cpp | `~/llama.cpp/build/bin/llama-server` (b1-d293b7d) for the reference numbers |

### 3. Checkpoint: mixed precision, 5.27 bpw

Produced by this repo's own converter from `Qwen/Qwen4-35B-A3B` bf16 safetensors — **not** the
upstream author's prebuilt container (that one uses a newer parameter schema the engine cannot
bind; see `docs/NOTES-qwen4.md`, rounds 6–14).

| Format | Tensors | Elements | Share | Bytes | bpw | Where |
|---|---:|---:|---:|---:|---:|---|
| `nvfp4` | 80 | 32,212,254,720 | 58.0% | 17.3 GiB | 4.50 | routed expert banks (40 layers × 2) |
| `u4z8g16_f16` | 128 | 20,480,458,752 | 36.9% | 12.2 GiB | 5.00 | per-layer-embedding shards (128) |
| `bf16` | 811 | 2,825,352,320 | 5.1% | 5.4 GiB | 16.00 | embeddings, head, attention, GDN, hyper, shared expert |
| `int64` | 3 | 35 | 0.0% | — | 64.00 | PLE index metadata |

Note what this means: **95% of the elements are 4–5 bit, but only 5% of them are the
compute-heavy matrices**, and those 5% are what keeps the expert bank out of VRAM
([§5](#5-why-it-is-still-slower-than-llamacpp)). Converting them to FP8 is in progress
([§7](#7-roadmap)).

### 4. How to build, convert, run, serve

```bash
# build (Qwen4 geometry)
export CUDA_HOME=~/miniforge3/envs/cuda13 PATH=$CUDA_HOME/bin:$PATH
cmake -S src-tree/fusion-engine-src -B /tmp/build-qwen4 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_FLAGS=-DNINFER_QWEN4_GEOMETRY
cmake --build /tmp/build-qwen4 --parallel 12 --target ninfer ninfer-serve

# convert the HF checkpoint (needs torch; ~40 min, ~32 GB output)
/tmp/conv-venv/bin/python -m tools.convert --model ~/models/qwen4-hf \
  --recipe qwen4_35b_a3b --components text \
  --resource tokenizer.json=<recovered tokenizer.json> \
  --resource tokenizer_config.json=<recovered> \
  --resource chat_template.jinja=<recovered> \
  --resource generation_config.json=<recovered> \
  --out ~/models/qwen4-fp8.ninfer

# one-shot generation
NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy \
NINFER_FLASH_NEXT_EXPERTS_HOST=1 NINFER_FLASH_NEXT_EXPERTS_PIN=1 \
NINFER_FLASH_NEXT_EXPERTS_SLOTS=128 \
  /tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer --no-cuda-graph \
  --prompt "What is the capital of France? Answer with one word." \
  --max-new 32 --greedy --no-thinking

# HTTP service (OpenAI-compatible /v1, Anthropic messages, Responses)
  /tmp/build-qwen4/apps/ninfer-serve ~/models/qwen4-self.ninfer --no-cuda-graph \
  --host 127.0.0.1 --port 8084 --max-context 8192 \
  --no-prefix-reuse --no-thinking --model-id qwen4-35b-a3b
```

Why each flag is there:

| Flag | Why |
|---|---|
| `--no-cuda-graph` | **mandatory** while experts are host-tiered: `host-tiered expert staging cannot run inside a CUDA graph capture` |
| `NINFER_FLASH_NEXT_EXPERTS_HOST=1` | the 16.9 GiB expert bank does not fit beside the rest (needs 22.14 GiB, card has ~21.6 GiB usable) |
| `EXPERTS_PIN=1` + `EXPERTS_SLOTS=128` | pins the host bank (8.6 → 22.6 GB/s) and raises the cache hit rate 50% → 75%: **37.2 → 51.6 tok/s** |
| `--no-prefix-reuse` | workaround for the admission bug in [§6](#6-known-issues) |
| `--no-thinking` | without it the model spends the whole `max_tokens` budget in `reasoning_content` and `content` comes back empty |

### 5. Why it is still slower than llama.cpp

Measured on the same prompt and the same 72-token generation:

| Configuration | tok/s |
|---|---:|
| baseline (64 slots, page-cache-mapped expert bank) | 37.2 |
| + pinned expert bank | 40.0 |
| + 128 slots | 40.5 |
| **+ both (best)** | **51.6** |
| llama.cpp IQ4_XS | **147.6** |

**That 2.9× became 1.4× by removing the host round-trips, not by enabling CUDA Graph.** The
measurements that changed our mind:

| Configuration | tok/s |
|---|---:|
| bf16 container, host-tiered experts (what shipped first) | 51.6 |
| FP8 container, host-tiered (weights half the bytes) | 75 |
| FP8 container, **all 16.9 GiB of experts resident** | **103–110** |
| … the same, with CUDA Graph enabled | 102–103 (no gain) |
| llama.cpp IQ4_XS | 147.6 |

Why each step did or did not help:

1. **Host round-trips were the real cost**: the stage profile showed
   `syncs=48 sync_host_ms≈19.3 host_decision_ms≈8.7` → ~28 ms/token. Removing them (all-resident)
   is what produced the jump; the FP8 conversion is what made all-resident *fit*.
2. **CUDA Graph is roughly neutral here, and can be worse.** Measured medians at `ctx=2048`:
   103.3 (graph on) vs 101.7 (graph off); at `ctx=4096`, 81.5 vs 121.8. The graph is captured per
   *bucket* (e.g. 512 blocks) and replay always executes the whole bucket, while eager execution
   follows the real `active_blocks`. So on this engine "graph on" is not "a different world" —
   removing host synchronisation is.
3. **Ada (sm_89) has no FP4 tensor cores**: 4-bit experts save bandwidth, not FLOPs, and every
   expert must be dequantised. The remaining 1.4× is kernel efficiency plus the ~2.8 GiB of
   weights that still have to be BF16 (embedding, head, hyper mixers, shared expert).

### 6. Known issues

| # | Issue | Impact | Status |
|---|---|---|---|
| 1 | Prefix reuse works, but **each request holds 2 continuation slots that are never reclaimed** (`endpoint` + turn-closure `rewrite`), so 6 slots serve 3 requests and the 4th gets 429 | bounded sequential serving; needs `--max-private-continuations ≈ 2 × conversations` | fixed the planner, ladder still open |
| 2 | CUDA Graph is **neutral or worse** here (103.3 vs 101.7 tok/s at ctx 2048; 81.5 vs 121.8 at ctx 4096) | no speed lever; the bucket replay always runs the whole bucket | measured, documented |
| 3 | FP8 of the non-expert tensors | ✅ done: 22.14 → 20.95 GiB, all-resident now fits | done (embedding/head/hyper must stay BF16) |
| 4 | `NINFER_FLASH_NEXT_MOE_WIDE_ARM=1` yields negative token ids | the `tokens > 8` MoE branch is effectively dead; prefill always slices at 8 | open |
| 5 | Sparse indexer path (`active_blocks > 512`) never exercised | long-context behaviour beyond the dense branch unverified | open |
| 6 | Thinking mode needs an explicit budget | `content` empty at small `max_tokens` | documented, not a bug |

### 7. Roadmap

1. ✅ Correct generation, determinism, working CLI + HTTP service.
2. ✅ FP8 the non-expert matrices → all-resident experts (104.7 tok/s). CUDA Graph measured neutral; > 147.6 tok/s still open.
3. 🔄 Prefix-cache admission fixed (12/12 requests); next: a recency ladder so continuations are reclaimed instead of capping the count.
4. ⬜ Long-run soak: 24 h service with no 429/500/crash.
5. ⬜ MTP / DFlash2 speculative decoding on top of the working geometry.

### 8. What was actually wrong — the 20+ fixes

The port started from a Flash-Next (Qwen3.8) engine whose constants had been hard-coded for a
*different instance* of the same architecture family. Almost every defect is one of those
literals surviving into a Qwen4-hot path.

**The methodological lesson mattered more than any single fix.** The previous 232 rounds had
verified "all values finite" (`bad=0`) and called that correctness. It is not: finite values that
differ between two runs of the same greedy prompt are just as broken. Two criteria replaced it:

1. **bit-wise determinism** — the same prompt, greedy, N runs, identical logits fingerprint and
   token ids;
2. **an external reference** — dump engine tensors, compare element-wise against a torch
   reference (and against llama.cpp at the token level).

The very first action of this port was "run the same command three times": first tokens came back
as `974 / 97527 / 104220` — prefill itself was non-deterministic, which invalidated every earlier
"correct" conclusion.

| # | Location | Literal → geometry | Symptom |
|---|---|---|---|
| 1 | `group_norm_prefill_kernel` | 5 steps (2,560) → `kHidden/512` | read 512 columns past every stream row; last token read uninitialised memory (initcheck: block(23,0,0)) |
| 2 | `output_gate_kernel` grid.x | 48 → `kGdnValueHeads` (32) | blocks 32..47 wrote the *next* token's heads 0..15: a write-write race |
| 3 | `controls_kernel` | 2,560 / `head+48` / `batch*48` / grid 6 | `g` overran into `beta` (beta showed −284, impossible for a sigmoid) |
| 4 | GDN prefill key offset | `kQsaQkv` → `kGdnKeyHeads*kGdnKeyDim` | key was read from the first half of value |
| 5 | `ple_gate_norm_kernel` | `kStreamDims` 2,560 → `kHidden` | stream 3 swept 2,048 columns out of row |
| 6 | prefill down/up MMA geometry | `<320,10240>` → `<256,8192>` | wrong weight rows, wrong K, wrong output stride |
| 7 | PLE compressed → dequant handoff | prefill now uses the BF16 gather face | resumed chunk got bytes that were not its own (host: 4-bit zero codes + scale 1.0; output: ±434176 = code bytes read as fp16 scales) |
| 8 | `fused_select_token` | `local[16]` → `kScoresPerLane` (8) | read ids 256..511 out of a 257-float score row; routed experts "right magnitude, wrong content" (**the last piece of the correct-text puzzle**) |
| 9 | MoE expert-bank strides | 1,280/320/160/164/40 → geometry | expert rows walked off the row |
| 10 | MoE grouping kernels | 512 threads / `tid==511` → `kExperts` | `active_count` never published; routed experts silently dropped |
| 11 | shared expert `kIntermediate` | 640 → `kMoeInter` | 128 rows past every gate/up row, every layer |
| 12 | container `a_log`/`dt_bias` | stored fp32, read as bf16 | GDN decay gate `g` entirely wrong (corr −0.07; the "fp32 bytes read as bf16" reconstruction gives corr **+1.000000**) |
| 13 | GDN/QSA/hyper/prefill kernels | ~75 further literals | see `docs/NOTES-qwen4.md` rounds 233–237 |
| 14 | PLE direct-read path | 80/20 → `kPleWidth/2`, `kPleWidth/16` | refused every chunk with "buffer too small" |
| 15 | Router candidate window, PLE slot reuse, injection-gate sweep | see notes | ~19 further defects, all with the same shape |

Verification chain that now holds (element-wise vs torch reference): attention prepare
`rel 9.3e-4`, qkvz projection `1.9e-3`, causal conv `2.6e-3`, q/k/v split, `g` `6e-5`, `beta`
`6e-7`, delta-rule recurrence `4.9e-3`, QSA layer-3 attention `2.8e-3`.

### 9. Verification tooling (in this repo)

```bash
bash verify/qwen4-gate.sh 3 6          # determinism + 5 factual Q&As + throughput slope
python verify/qwen4-weightcheck.py     # container weights vs HF safetensors, element-wise
```

Both are part of the criterion above: the gate fails if two runs disagree, and the weight check
fails if a converted tensor drifts from the checkpoint it came from.

### 10. Upstream, license, attribution

This is a downstream derivative of **NInfer 0.11.0 (KVMem fusion line)** — see
[NOTICE.md](NOTICE.md) and the preserved upstream README at
[docs/README-upstream-kvmem.md](docs/README-upstream-kvmem.md) for the KVMem mechanism,
capacity model and the original Windows/NVIDIA material. Licence: [Apache-2.0](LICENSE).

Per-round evidence, wrong turns included, is in [docs/NOTES-qwen4.md](docs/NOTES-qwen4.md)
(238 rounds so far; rounds 233–237 are this port).

---

## 中文

## 两个引擎，以及决定取舍的实测

本仓库现在有**两条在单张 24 GB 卡上跑 Qwen4-35B-A3B 的独立路径**，下面的数字是为什么第二条
成了主路径：

| 引擎 | decode | 4K prompt prefill | 16K prompt prefill | 上下文 | 来源 |
|---|---:|---:|---:|---|---|
| **Strata**（源码按 `q4_lite` 几何编译） | **219.4 tok/s** | **6,341 tok/s** | **6,935 tok/s** | 本机 **1,007,714 token 的 needle 答对** | 不是我们的引擎：[Niko1221/Strata](https://github.com/Niko1221/Strata)，按这个模型的精确形状从源码编译 |
| llama.cpp + UD-IQ4_XS | 147.6 tok/s | — | — | 131K（`qwen4.service`） | 回退线，未改动 |
| **ninfer**（本仓库文档化的移植） | 111.7 tok/s | 172 tok/s | — | 硬上限 262,144 | 我们自己的活，修掉 20+ 处几何/数值缺陷 |

Strata 的数字来自它自己的 bench 工具（`tools/strata_bench.py`，2 次取中位数），报告在
[docs/bench-results/2026-12-05-community-rtx-4090-qwen4-35b-a3b](docs/bench-results/2026-12-05-community-rtx-4090-qwen4-35b-a3b/README.md)，
与同机 llama.cpp 的 147.6 tok/s 可直接对比。

**一句话原因**：Strata 的引擎是**按模型形状编译**的（`-DSTRATA_GEOMETRY=q4_lite`，而
`q4_lite.hpp` 正是这个模型：hidden 2048、40 层、16:2 头、256 专家 top-8、ff 512、hc 256、
1 个文件内 MTP 层），所以它能把 10,240 个专家常驻显存、其余流式读；而移植线一路撞上一个又一个
写死的形状。完整过程（含本仓库先给出的错误结论）见
[docs/STRATA-突破-源码构建成功-20261205.md](docs/STRATA-突破-源码构建成功-20261205.md)。

**ninfer 这条线的价值**：每一层都用 torch 参考逐元素验证过，修掉的 20+ 处缺陷是一份
"把模型移植到别人的内核上到底要付什么代价"的地图；它还带着一套独立的宿主 KV 分层设计。
但它更慢且封顶 256K，所以它是**研究记录**而不是服务路径。

---

### 1. 结论速览

| 项 | 值 |
|---|---|
| 正确生成 | ✅ 例：*"法国首都是？"* → `Paris`；*2+2* → `4`；罗密欧与朱丽叶 → `Shakespeare`；中英长文均连贯 |
| 位级确定性 | ✅ 同一贪心 prompt 跑三次，输出哈希完全相同 |
| 解码吞吐（最好：FP8 容器含输出头 + 专家全驻） | **111.7 tok/s**（400 token 斜率，门禁认证） |
| 专家分层时的解码 | FP8 容器 75 / bf16 容器 51.6 tok/s |
| prefill 吞吐 | **172 tok/s**；TTFT ≈ 200–360 ms |
| 同机 llama.cpp + UD-IQ4_XS（同 prompt 同长度） | **147.6 tok/s** → 我们**慢 1.32 倍**（原来 2.9 倍） |
| 容器 | 29.80 GiB（FP8）/ 34.08 GiB（bf16），等效 **4.61–5.27 bit/参数** |
| 本次移植修掉的缺陷 | **20+ 处**（全部是"Flash-Next 字面量残留"这一类） |

### 2. 量化构成（混合精度，不是"一个 4bit 版本"）

| 格式 | 元素占比 | 字节 | 用在哪 |
|---|---:|---:|---|
| `nvfp4`（4-bit） | 58.0% | 17.3 GiB | 路由专家 bank（40 层 × 2） |
| `u4z8g16_f16`（~5-bit） | 36.9% | 12.2 GiB | PLE 分片（128 片） |
| `bf16` | 5.1% | 5.4 GiB | 词嵌入、输出头、注意力、GDN、hyper、共享专家 |
| `int64` | 0.0% | — | PLE 索引元数据 |

要点：**按元素数 95% 是 4–5 bit，但计算密集的那 5% 是 bf16**，正是这 5.4 GiB 让专家 bank
进不了显存（见 §5）。把它们转成 FP8 正在进行（§7）。

### 3. 为什么仍慢于 llama.cpp

同 prompt、同生成 72 token：

| 配置 | tok/s |
|---|---:|
| 基线（64 slots，专家 bank 走页缓存映射） | 37.2 |
| + 专家 bank 固定到 pinned 内存 | 40.0 |
| + 128 slots | 40.5 |
| **两者都开（最好）** | **51.6** |
| llama.cpp IQ4_XS | **147.6** |

**2.9 倍变 1.4 倍，靠的是去掉 host 往返，不是开 CUDA Graph**。改变我们判断的实测：

| 配置 | tok/s |
|---|---:|
| bf16 容器 + 专家分层（最早能用的形态） | 51.6 |
| FP8 容器 + 专家分层（权重字节减半） | 75 |
| FP8 容器 + **16.9 GiB 专家全驻** | **103–110** |
| 同上但开 CUDA Graph | 102–103（没有收益） |
| llama.cpp IQ4_XS | 147.6 |

逐条为什么有用/没用：

1. **host 往返才是真成本**（`syncs=48 sync_host_ms≈19.3 host_decision_ms≈8.7` ≈ 28 ms/token）；
   去掉它（全驻）才是那个跳变，FP8 只是让全驻**装得下**；
2. **CUDA Graph 在这台引擎上基本中性、甚至更差**：`ctx=2048` 中位数 103.3（开）vs 101.7（关）；
   `ctx=4096` 是 81.5 vs 121.8。图按 bucket（如 512 blocks）捕获，重放时跑满整个 bucket，
   而 eager 按真实 `active_blocks` 走；
3. 4090（sm_89）没有 FP4 张量核心，4-bit 只省带宽不省算力，专家还要反量化；剩余的 1.4 倍差
   来自内核效率 + 仍需 BF16 的约 2.8 GiB（词嵌入、输出头、hyper 混合器、共享专家）。

### 4. 已知问题

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | 前缀复用**能用**，但**每条请求占 2 个 continuation 槽**（endpoint + turn-closure rewrite）且槽位不回收：6 槽只能服务 3 条 | 顺序服务有上限，需 `--max-private-continuations ≈ 2×会话数` | 规划器已修，驱逐阶梯待做 |
| 2 | CUDA Graph 在这里**中性甚至更差**（ctx 2048：103.3 vs 101.7；ctx 4096：81.5 vs 121.8） | 不是提速手段；bucket 重放会跑满整个 bucket | 已实测记录 |
| 3 | 非专家张量转 FP8 | ✅ 完成：22.14 → 20.95 GiB，专家全驻装得下 | 完成（词嵌入/输出头/hyper 必须留 bf16） |
| 4 | `NINFER_FLASH_NEXT_MOE_WIDE_ARM=1` 产出负 token id | `tokens > 8` 的 MoE 分支实际是死代码 | 待修 |
| 5 | 稀疏索引器分支（`active_blocks > 512`）从未跑过 | 超长上下文的稀疏行为未验证 | 待验 |
| 6 | 思考模式需显式预算 | 小 `max_tokens` 时 `content` 为空 | 已记录，非缺陷 |

### 5. 路线图

1. ✅ 正确生成、位级确定、CLI 与 HTTP 服务可用；
2. ✅ 非专家矩阵转 FP8 → 专家全驻留（104.7 tok/s）；CUDA Graph 实测中性；> 147.6 tok/s 仍待攻；
3. 🔄 前缀缓存准入已修（12/12 请求通过）；下一步做驱逐阶梯，让 continuation 可回收而不是靠堆槽位；
4. ⬜ 24 小时长跑，无 429/500/崩溃；
5. ⬜ 在通了的几何上再上 MTP / DFlash2 投机。

### 6. 方法论：判据换了，问题才开始收敛

前 232 轮把"所有值都有限"（`bad=0`）当成正确性证据。这是错的：**一堆有限但每次都不一样的数
同样是坏的**。本轮换成两条判据：

1. **位级确定性**：同一 prompt、贪心、跑 N 次，logits 指纹与 token id 必须逐字节相同；
2. **外部参考**：把引擎张量落盘，与 torch 参考逐元素比；并与 llama.cpp 做 token 级对照。

接手的第一个动作就是"同一条命令连跑三次"：首 token 分别是 `974 / 97527 / 104220`，**prefill
本身就不确定**——这一条推翻了此前全部"正确"结论，也是后面能一次揪出 20+ 处缺陷的起点。
逐条缺陷表见英文 §8 与 [docs/NOTES-qwen4.md](docs/NOTES-qwen4.md) 第 233–237 轮。

### 7. 判据脚本

```bash
bash verify/qwen4-gate.sh 3 6        # 确定性 + 5 条事实问答 + 吞吐斜率
python verify/qwen4-weightcheck.py   # 容器权重与 HF safetensors 逐元素比
```

### 8. 上游与许可

本项目是 **NInfer 0.11.0（KVMem 融合线）** 的下游衍生项目；KVMem 机制、容量模型与原始
Windows/NVIDIA 材料见 [NOTICE.md](NOTICE.md) 与保留的上游 README
[docs/README-upstream-kvmem.md](docs/README-upstream-kvmem.md)。许可：[Apache-2.0](LICENSE)。
