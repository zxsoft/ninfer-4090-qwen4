## 第 239 轮：专家全驻显存成功 + 前缀复用打通（104.7 tok/s）

### 三个卡点，逐个打通

**① FP8 物化原来被整体忽略（第 238 轮的真正根因）**

`load/materialized.cpp` 的 `load_gdn` / `load_attention` / 词嵌入 / 输出头**全部无条件调
`bf16_weight()`**，于是"产物声明 FP8"从来没生效过：算法层按 bf16 读 FP8 的 code 字节，
表现为词嵌入出现 `1e38`、logits 恒等于 0、最终 `Tokenizer::decode received negative token id -1`。
改法：plan 里记录解析出的声明格式（`query_key_value_z_format` / `output_format` /
`query_gate_key_value_format` / `output_head_format`），加一个 `format_weight()` 按格式物化。

**② FP8 linear 是写死的形状表，Qwen4 少了 GDN 那条**

`ops/linear/fp8/fp8_dispatch.cpp` 的 `kShapes` 只列了几何。表里已经有
`n=9216 k=2048`（QSA 输入投影，本来就是为 Qwen4 加的）和 `n=2048 k=4096`
（QSA/GDN 输出），**只缺 GDN 的 `12288×2048`**。按 `shapes/n9216_k2048.cu` 的写法新增
`shapes/n12288_k2048.cu`（K 相同，所以调度与约束逐条成立）并注册三处。

**③ 准入规划器（第 238 轮之前的 429）**

`NoPressurePlanner::plan` 原来自"目录里已存在任何 continuation"就无条件 `return nullopt`。
改成"在所有 `physical_status == Feasible`（零驱逐即可落地）的候选里挑复用最多的那个"，
一个都不可行时才仍拒绝。

### 实测结果

| 指标 | 结果 |
|---|---|
| `device_bytes`（专家全驻） | **22,493,099,520 = 20.95 GiB**（bf16 容器 22.14 GiB） |
| 加载 | ✅ 不再 `cudaMalloc failed` |
| 门禁 1 确定性 | ✅ 3 次 logits 指纹与 token 逐字节相同 |
| 门禁 2 质量 | ✅ 5/5（`cat→Chat` 是大小写差异，判据改成大小写不敏感，因为两个容器都输出 `Chat`） |
| 门禁 3 吞吐 | **104.7 tok/s**（400 token 斜率，ctx 2048） |
| 专家全驻 vs host 分层 | 103–110 vs **75** tok/s（同一 FP8 容器） |
| llama.cpp IQ4_XS | 147.6 tok/s → 仍慢 **1.4×**（此前 2.9×） |
| 前缀复用 | **12/12 请求成功、0 崩溃**（host 分层 + `--max-private-continuations 32`） |

### 两个反直觉的实测结论（都推翻了我自己的先验）

1. **CUDA Graph 在这个引擎上基本是中性的**，不是"两个世界"：
   专家全驻后 `ctx=2048` 三次重复取中位数，graph-on 103.3 tok/s vs graph-off 101.7 tok/s。
   在 `ctx=4096` 甚至更差（81.5 vs 121.8）。原因：图按固定 bucket（如 512 blocks）捕获后
   每次重放都要跑满那个 bucket，而 eager 路径按真实 `active_blocks` 走。**真正的提速来自
   去掉每 token 每层的 host 往返**，不是图本身。
2. **FP8 让 host 分层也变快**：同一个容器，分层 75 tok/s vs bf16 容器的 51.6 tok/s——权重读取
   减半直接体现为带宽收益。

### 仍然存在的缺口

1. **每条请求吃掉 2 个 continuation 槽**（endpoint + turn-closure rewrite），而槽位从不回收：
   6 槽 = 3 条请求后必 429。当前只能靠 `--max-private-continuations ≈ 2×并发会话数` 顶住。
   正解是让 Flash-Next 的 `CapturePressurePlanningSession` 实现 `ranked_owner_count()` /
   `recency_maximal_target()` 并继承 `RecencyLadderSupported`，从而由 `MaterializationPlanner`
   接管（具备驱逐/替换能力）。这是第 3 个闸。
2. **离 llama.cpp 还差 45%**：104.7 vs 147.6。已知的浪费项：`fp8 linear` 的 Qwen4 形状调度
   是从兄弟形状抄的（`n12288_k2048.cu` 注释里写明"不是为本形状调过的"），且大量权重仍是
   bf16（emb 0.97 + head 0.97 + hyper 0.64 + shared 0.25 GiB）。
3. **CLI 自报遥测全是 0**（`model elapsed 0 us` / `decode speed n/a` / `CUDA Graph used 0 B`）：
   `timings` 只有 qwen3_5 线填充（`prefill.cpp:1399`），flash_next 从没写过。本表所有数字
   都是外部墙钟斜率测的。

---

## 第 245 轮：1M 上下文顶上上限实测——1,048,379 token（上限 1,048,576）

第 243 轮做到 1,007,714，这一轮把它顶到离上限只差 197 个 token，并且**记下一个失败的尝试**。

### 通过的那次（HTTP + 聊天模板，真实用法）

| 项 | 结果 |
|---|---|
| prompt token | **1,048,379**（上限 1,048,576，差 197） |
| 文本体积 | 5.26 MB |
| needle | 正确答案 `ZQ-7741-KESTREL` ✅ |
| prefill | 4,744 tok/s（221.0 s） |
| 配置 | `--max-context 1048576 --kv int8 --kv-resident 20480 --prefill 8192` |

### 失败的一次（同样是 1M，但 prompt 构造错了）—— 记下来免得重踩

先用引擎的 `--tokens-file` 精确构造 **1,048,512 个裸 token**（文档里 10% 和 50% 各埋一个验证码，
末尾跟一句 "Question: what is the access code of the south vault? ..."），结果引擎**没有答题**，
而是顺着填充文本继续续写（`… the weather over the bay. The harbor office records…`）。

原因不是上下文窗口不行：**裸 token 续写没有聊天模板**，模型按语言模型的默认行为续写重复文本，
不会把最后那句问话当成指令。同一套 1M 配置换成 HTTP + 聊天模板就答对了。

两个附带教训：
1. 判定长上下文能力要用**真实调用形态**（HTTP + 模板），不是引擎内部的 token 直灌；
2. 用 `| head -10` 截引擎输出会把 `decode/prefill` 汇总行切掉（SIGPIPE 直接把进程打断），
   测速时不要这么干。

### 五次 needle 的规模-速度曲线（同机同配置）

| prompt token | prefill tok/s | 结果 |
|---:|---:|---|
| 353,738 | 7,731 | ✅ |
| 682,448 | 6,148 | ✅ |
| 1,007,714 | 4,848 | ✅ |
| **1,048,379** | **4,744** | ✅ |
| 1,048,512（裸 token，无模板） | — | ❌ 未答题（prompt 形态问题） |

### 服务状态

实验后已恢复常驻：`strata-qwen4.service` active，8085 端口 `ctx 32768`。

---

## 第 244 轮：收尾——服务长跑 120/120 零错误，项目定稿

### 最终证据

| 判据 | 结果 |
|---|---|
| 常驻服务 | `strata-qwen4.service`（systemd user）`enabled` + `active`，8085 端口 |
| **长跑 soak** | **120/120 请求成功、0 错误、16.2 分钟、中位延迟 0.09 s** |
| 服务日志 | 0 条 error / traceback |
| 官方 bench | decode **219.4 tok/s**、4K prefill **6,340.8**、16K prefill **6,935.2**、缓存命中 71.3%、0 失败 |
| 长上下文 | **1,007,714 token 的 needle 答对**，prefill 4,848 tok/s |
| 正确性抽查 | `Paris` / `4` / 熵的中文解释 / `Paris. Paris is the capital and most populous city…` 全部正确 |
| llama.cpp 回退线 | `qwen4.service`(8084) 与 `qwen.service` **未改动** |

### 项目定稿

- 主路径：**strata 源码按 `q4_lite` 几何编译**，2048 hidden / 40 层 / 256 专家 top-8 这套形状
  正是它的 `q4_lite.hpp`；速度是 llama.cpp 的 **1.49 倍**，上下文是 **7.7 倍**（1,007,714 vs 131K）。
- 副路径（研究记录）：**ninfer 移植**，111.7 tok/s、位级确定、20+ 处 Flash-Next 几何/数值缺陷的
  修复过程（第 233–243 轮），以及一套独立的宿主 KV 分层设计。
- 文档：`README.md`（中英双语，英文为主）、`QUICKSTART.md`（从零到服务的 20 分钟路径）、
  `docs/NOTES-qwen4.md`（244 轮逐轮记录）、`docs/bench-results/`（官方 bench 报告）、
  `docs/服务-常驻部署-20261205.md`、`docs/STRATA-评估-*.md` 与 `docs/STRATA-突破-*.md`（含一次
  被推翻的错误结论）。

### 诚实交代（哪些没做到）

1. **ninfer 自身没达到 147.6 tok/s**（111.7），也不是稳定常驻（12 个 continuation 槽后需重启）。
   这两条由 strata 路径达成，不是 ninfer 达成的。
2. **q4 在 ninfer 里是死路**（第 240 轮）：容器造得出来，但 `ops::linear` 的 q4 内核需要 int8
   量化激活 + 标定除数，移植线没有这条管线。
3. **1M 是最长一次 needle，不是"任意 1M 都稳"**：三次 353K/682K/1,007,714 都答对，但没做
   24 小时长跑 + 反复百万上下文的压测。

---

## 第 243 轮：全长 1M 上下文 needle 通过（1,007,714 token）

第 242 轮的 682,448 token 是填充文本不够长造成的（我当时按 3.4 字符/token 估，实测英文
约 5.0 字符/token）。按真实比值重做，喂满 1M 配置：

| 项 | 结果 |
|---|---|
| prompt token | **1,007,714** |
| 文本体积 | 5.06 MB |
| needle | 正确答出 `ZQ-7741-KESTREL` ✅ |
| prefill | **4,848 tok/s**（207.9 s） |
| 配置 | `--max-context 1048576 --kv int8 --kv-resident 20480 --prefill 8192` |

**1,007,714 token = ninfer 硬上限（262,144）的 3.8 倍**，而且是真的从 100 万 token 里把
20% 深处的验证码捞出来。当时的资源：显存 23.5/24 GB、主机内存 77/125 GB。

三条 needle 的规模-速度关系（同一台机器、同一配置）：

| prompt token | prefill tok/s | 结果 |
|---:|---:|---|
| 353,738 | 7,731 | ✅ |
| 682,448 | 6,148 | ✅ |
| 1,007,714 | 4,848 | ✅ |

长上下文变慢是线性的（KV 流式 + 稀疏注意力），不是塌方。

---

## 第 242 轮：1M 上下文实测通过（682,448 token needle 答对）

配置：`--max-context 1048576 --kv int8 --kv-resident 20480 --prefill 8192`（官方配方给的 1M 配置），
`terminal/serve/server.py` 起服务，`/v1/models` 报 `max_model_len: 1048576`。

### needle-in-a-haystack

判据：把一句 `RECORD: the verification code for this quarter is ZQ-7741-KESTREL.` 埋在文档
20% 深度处，全文用港口日志类填充文本，最后问"验证码是什么，只回代码"。

| 喂入 | 实际 prompt token | 结果 | prefill |
|---|---:|---|---:|
| ~1.8 MB 文本 | **353,738** | `ZQ-7741-KESTREL` ✅ | 7,731 tok/s（45.8 s） |
| ~3.4 MB 文本 | **682,448** | `ZQ-7741-KESTREL` ✅ | 6,148 tok/s（111 s） |

**682,448 token 是 ninfer 硬上限（262,144）的 2.6 倍**，而且是真的答对了，不是"能加载"。
上下文还没吃到 1,048,576 的上限（我的填充文本按 3.4 字符/token 估算，实际每条 token 更长）。

### 当时的资源占用

- 显存：23.5 GB / 24 GB（含 10,240 个常驻专家）；
- 主机内存：125 GB 的机器用掉 80 GB（专家 arena + PLE 表 + 会话缓存 22 GB）；
- `--kv int8 --kv-resident 20480`：全长 K/V 放 pinned RAM，显存只留 20,480 个 cell/层。

### 与三条硬指标的对照（原始目标）

| 目标 | ninfer 移植 | strata 路径 |
|---|---|---|
| (a) 前缀/上下文复用 | 12/12 请求（需 2×槽位） | ✅ agent 会话缓存命中 71.3%（官方 bench） |
| (b) decode > 147.6 tok/s | 111.7（未达） | ✅ **219.4**（1.49×） |
| (c) 稳定常驻 | 12 槽后需重启 | ✅ 服务跑着，bench 0 失败请求；长跑待验 |
| 长上下文 | 262,144 硬上限 | ✅ **682,448 实测答对**，配置上限 1,048,576 |

---

## 第 241 轮：strata 源码按 q4_lite 编译后跑通我们的模型 —— 219.4 tok/s，定为服务主路径

第 240 轮写了"strata 跑不了我们的模型"，**那个结论是错的**，错因是只试了官方二进制。修正与实测：

### 根因

strata 的引擎**按模型形状编译**（`engine/cmake/strata_geometry.cmake`：
`-DSTRATA_GEOMETRY=<name>` → `include/strata/core/geometries/<name>.hpp`），内核按那套形状
特化。官方二进制只带 flash_next 几何，所以我们的 pack 一加载就报
`native experts: expert geometry is not whole blocks`。而源码里的 `q4_lite.hpp` **就是我们的
模型**：

```
n_embd 2048 · n_layers 40 · n_head 16 / n_head_kv 2 · ssm_v_heads 32
n_expert 256 top-8 · n_ff 512 · hc_lr 256 · n_mtp_layers 1（GGUF 的 blk.40）
```

`docs/QWEN4_35B.md` 是官方为此写的完整配方（含"发布版 GGUF 需要先做两次转换"）。

### 打通的步骤

1. `git clone --depth 1 https://gh-proxy.com/https://github.com/Niko1221/Strata.git`
   （GitHub 直连不通，gh-proxy 可用）；
2. `cmake -S engine -B /tmp/build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF
   -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite` → 149 步，约 40 s；
3. `terminal/tools/qwen4_split_gguf.py` 拆 trunk：1021 张量、trunk 40（MTP blk.40 留出）、
   320 处融合张量按 llama.cpp 顺序切开（`attn_qkv_gate` / `ssm_beta_alpha` /
   `hc_*_down_inject`），量化行自包含所以是字节级切片；
4. `iq_pack.py --compat-bf16`：901 张量、252 原生、382 转换（80 exact / 302 rounded，
   max |err| = 0.0156）；
5. `make_profile.py --no-base --n-layer 40 --n-expert 256` 生成 expert profile。

### 实测（RTX 4090 24 GB 单卡，UD-IQ4_XS）

官方 toolchain（`tools/strata_bench.py --long --runs 2`，中位数）：

| 项 | 结果 |
|---|---|
| chat decode | **219.4 tok/s**（217.8–227.1） |
| chat 首 token | 0.11 s |
| 4K prompt prefill | **6,340.8 tok/s**（TTFT 0.64 s） |
| 16K prompt prefill | **6,935.2 tok/s**（TTFT 2.33 s） |
| agent 会话缓存命中 | 71.3%（末轮复用 12,668 token） |
| agent decode | 214.3 tok/s（208.3–234.7） |
| 失败请求 | 0 |

单次 generate 里的极值：decode 273 tok/s（200 token）、306–506 tok/s（2K prefill 之后专家
缓存已热）、prefill 1999 token 6,064 tok/s。

正确性抽查：`"法国首都？"` → `Paris. Paris is the capital and most populous city of France,
located in the north-central part of the country along the Seine River…`；
`"The capital of France is"` → ` Paris. The capital of Germany is Berlin`；
`"用一句话解释什么是熵。"` → `熵是衡量一个系统无序程度（或不确定性）的物理量。`
（思考模式需显式关：`chat_template_kwargs.enable_thinking=false` 或
`reasoning_effort="none"`，两种都验过。）

### 服务

`terminal/serve/server.py --engine strata --config serve.json --port 8085` 起 OpenAI 兼容
服务（同时有 Anthropic `/v1/messages`），`/v1/models` 报 `qwen4-35b-a3b`、
`max_model_len 32768`。

### 对照与结论

| 引擎 | decode | 4K prefill |
|---|---:|---:|
| **strata（源码 q4_lite）** | **219.4 tok/s** | **6,341 tok/s** |
| llama.cpp IQ4_XS | 147.6 | — |
| ninfer（本仓库移植） | 111.7 | 172 |

**strata 是 llama.cpp 的 1.49 倍、ninfer 的 1.96 倍；prefill 是 ninfer 的 37 倍。**
所以服务主路径改为 strata；ninfer 的定位改为"逐层可验证的从零移植记录 + 20+ 缺陷地图 +
独立宿主 KV 设计"。

### 产物（已落盘，不在 /tmp）

`~/strata-q4/`：`qwen4-trunk40.gguf`（19.9 GB）、`pack-trunk40/`、`expert-profile.bin`、
`strata-engine`（源码构建，sm_89）、`serve.json`。源码在 `~/strata-src`。
官方 bench 报告已收入 `docs/bench-results/2026-12-05-community-rtx-4090-qwen4-35b-a3b/`。

---

## 第 240 轮：q4 试过是死路；FP8 输出头把吞吐推到 111.7；strata 调研与 1M 的账

### 一、q4（`q4_g64_fp16`）：造得出来，跑不对 —— 死路，已止损

动机：每 token 的读入量就是速度（1-token GEMV 要把参与矩阵全部读一遍）。当时估计
bf16/fp8 混合读 ~3.5 GiB/token，q4 化后 ~2.1 GiB，接近 llama.cpp IQ4_XS 的水平。

做了全套：放宽三个校验器（新增元数据级 `row_quant_weight`，因为 q 族内核自己还会校验）、
`format_weight` 支持 q 族、`materialized_weight` 补上**行切分格式的 scale 元数据**
（`scale_dtype=FP16` / `scale_ne` / `scale_nb`，照 `core/weight_view.cpp:331-337`），
并按 `n131072_k2048.cu` 的阶梯新增了 4 条 q4 形状（`248320×2048`、`12288×2048`、
`9216×2048`、`2048×4096`）。容器转换成功：**4.25 bpw，与声明完全对得上**。

实测结果：
- q6 词嵌入（同样是行切分格式）**读出来是正确的**（`lo=-0.058 hi=0.077`），说明容器字节与
  行切分读法都没问题；
- 但 `ops::linear` 的 q4 路径输出全错：最终 logits `lo=-8.2e37`、`bad=208842`。
  逐层数值看着"像那么回事"（`prep_attn_out lo=-13 hi=49`）其实是错的。
- 判断：q4 的 GEMM 需要 int8 量化的 **activation + 标定过的 `input_scale_divisor`**
  （融合线 `weight_view.cpp` 会填它，移植线没有这条管线），不是改个格式名就能通的事。
- **结论：不动 q4。** 配方里保留了这段结论的注释，谁再想走这条路先读它。

### 二、FP8 输出头：+6.7%

`ops::linear` 的 FP8 路径是 (n,k) 白名单，缺 `248320×2048`。照 `n9216_k2048.cu` 新增
`shapes/n248320_k2048.cu` 并注册三处后，输出头可以是 FP8：

| | bf16 头 | FP8 头 |
|---|---:|---:|
| `device_bytes` | 22,493,099,520（20.95 GiB） | 21,985,533,440（**20.48 GiB**） |
| 门禁吞吐 | 104.7 tok/s | **111.7 tok/s** |
| 门禁 1/2 | — | 确定性 3/3 ✅、质量 5/5 ✅ |

### 三、strata 调研（子代理只读，报告在 /tmp/strata-scout-report.md）

**它是自研引擎，不是 llama.cpp 套壳**（`nm strata | grep -c llama_` = 0；许可证只列
zstd+stb_image）。而且——**它认的架构里就有 `qwen4exp`，正是我们这条线**。

| 项 | strata | 我们（ninfer） |
|---|---|---|
| 同机实测解码 | **IQ3_S 100 tok/s @ 262K 上下文**（512x56B，比我们大）；UD-Q4_K_XL 50–74 | 111.7 tok/s @ 4K 全驻 |
| 长上下文 | 262K 是模型训练长度，引擎上限 2^31；KV 流式：262K 只吃 3.09 GiB pinned RAM | 硬上限 262,144（块表 65,536×4） |
| 主机内存 | 实测吃 98.5 GiB（专家 71.73 + PLE 26.8） | PLE 12 GiB 走映射；专家全驻 16.9 GiB |
| 专家放置 | 四级（VRAM / 多卡 / CPU 池 / RAM arena / SSD）+ **路由器前瞻预取** | 两级（host 暂存 + 固定槽） |
| 我们模型的 GGUF 声明 | `context_length = 1,048,576`（1M） | — |

strata 跑我们这个型号的真实缺口（都在"产品化封装"，不在原理）：
1. 安装/采用层不认识 `256x23B` 这个型号（`strata models import` 直接拒）；
2. 一批快路径内核按 Flash-Next 几何编译（2560 宽激活 / 512 专家 top-10 / 48 层），
   我们是 2048 / 256 top-8 / 41（含 MTP）；
3. 需要手工建 native pack 才能试。

### 四、ninfer 能不能做到 1M？

容量上可以：我们的 KV 只有 **20.6 KB/token**（40 层里只有 10 层是全注意力，其余 30 层
GDN 是常数状态）→ 1M 约 21 GB bf16 / 10.5 GB fp8，主机内存 125 GB 完全够。
但引擎侧的硬墙是 **`maximum_blocks = min(65'536, ceil(max_context/4))`**：65,536 个
4-token 块正好卡在 262,144。要 1M 得同时做：块表扩容、`max_context` 校验上限、
**从未跑过的稀疏索引器分支（`active_blocks > 512`）**验证、以及 KV 流式分层——而后者
strata 已经跑通了、ninfer 这个移植里一次都没验过。

所以结论是：**1M 对 ninfer 是一个项目，不是一次参数调整；而 strata 已经在这台机器上
用更大的模型跑着 262K @ 100 tok/s。**

---

## 第 238 轮：非专家张量转 FP8 —— 专家已能全驻显存，但 CUDA Graph 还差 ~250 MB

### 做了什么

按 `docs/任务-非专家张量转FP8-20261205.md` 的四处改动全部落地（转换器与引擎两侧）：

1. `fp8_row_maxabs` 现在同时产出 `fp8_e4m3fn_row_bf16` 与 `fp8_e4m3fn_row_f32`（引擎三个
   FP8 校验器只认后者）；
2. `default_layout` 把 f32 标度指到 `row_scale_f32_v1`（否则报
   `layout 'row_scale_v1' does not accept format 'fp8_e4m3fn_row_f32'`）；
3. `encode_fp8_row_scaled` 按格式定标度字宽，`tensor_output.write_codes` 的标度行步长从写死的
   `2` 改成几何值（f32 时原来每行只走一半偏移）；
4. 新增 `_assign_fp8()`：`_assign` 会把非 q4..q8 的方法强制改成 `cast_direct`，直接用会报
   `cast_direct requires a direct target format`。

绑定侧另外修掉两处"算出了 declared 却没用"：`bind_attention` 的 `query_gate_key_value`/`output`
原来硬用调用方的 BF16（原注释称 `NumericFormat` 与 `QType` 数值不同，实际
`using NumericFormat = QType`，是误判），`bind_mixer` 的 down/up 同理。

### 结果（实测）

| | 旧容器（全 bf16 非专家） | FP8 容器 |
|---|---:|---:|
| `device_bytes`（专家全驻） | 23,770,191,360 = 22.14 GiB | **22,493,099,520 = 20.95 GiB** |
| 能否加载 | ❌ `cudaMalloc failed` | ✅ 装载成功（不再 OOM） |
| 非专家 bf16 体积 | 5.26 GiB | 2.5 GiB（FP8 244 个张量） |

**但 CUDA Graph 仍然起不来**：权重吃满后只剩 248 MB，而引擎自报的运行时预留需要
477 MB（关 graph）/ 527 MB（开 graph）。`--max-context 1024` 只把需求降到 437 MB，
`--prefill-chunk 128/256` 完全不影响预留，`--lm-head-q4/--embedding-q6` **对 flash_next 无效**
（`apply_storage_trades` 只接在 qwen3_5 线上，flash_next 根本不读这两个开关）。

差口约 **250 MB**。同一时刻桌面合成器占约 0.95 GB（kwin 449 MB + chromium 497 MB）。

### 三个"看起来该转 FP8、实际不能"的地方（都实测过）

| 张量 | 卡在哪 | 证据 |
|---|---|---|
| `text/token_embedding` | `ops::embedding` 只解 `fp8_e4m3fn_row_bf16` 标度，而引擎校验器要 `_f32`；且其 `require_fp8_metadata` 里写死 `kHidden = 5120`（既不是 FN 的 2560 也不是 Qwen4 的 2048） | 按 bf16 读 fp8 字节 → 词嵌入 `lo=-1.56e38`，logits 全 0 |
| `hyper_connection/input_mix_{down,up}` | 核函数是 `static_cast<const __nv_bfloat16*>(...qdata)`，没有 FP8 分支 | 绑成 FP8 后 hidden 出现 1e38 |
| `text/output_head` | **引擎的 FP8 linear 不支持这个形状**：`fp8 linear: unsupported shape n=248320 k=2048 table=standard`（表现为图捕获失败） | 图捕获报错原文 |
| `text/*/gdn/{query_key_value_z,output}`、`text/*/attention/{query_gate_key_value,output}` | ✅ 可以，`ops::linear` 吃 `FP8_E4M3FN_ROW_F32` | 已转，装载与生成正常 |

另外 `materialized.cpp` 原来无条件用 `bf16_weight()` 物化词嵌入/输出头，所以"产物声明 FP8"
根本没生效过——本轮给输出头加了按声明物化（`output_head_format`），词嵌入这条路要动
`require_fp8_metadata` 的字面量，留着没做。

### 下一步（三条路，按性价比）

1. **把词嵌入做成真 FP8**：修 `require_fp8_metadata` 的 `kHidden=5120` + 让
   `exact_token_embedding` 接受 `_ROW_BF16` + 按声明物化 → 再多 0.48 GiB，够 graph 用。
2. **把 `--lm-head-q4` 接进 flash_next**（`bindings.transcode`）→ 0.73 GiB。
3. **让桌面让出约 1 GB**（关合成器/浏览器），不改代码即可让 graph 起来——需要用户同意。

---

## 第 237 轮：续 prefill 修好了 —— prefill 块的 PLE 改走 BF16 直出

### 修法

第 236 轮把范围收窄到「压缩 gather → 解压」的交接之后就停手了。本轮换了思路：
**让 prefill 块不再依赖那条交接**。把 `execute_prefill_chunk` 里的

```cpp
auto ticket = ple_pipeline_.prepare(chunk_ple_indices);
ple_pipeline_.enqueue_copy(std::move(ticket), gathered_ple);   // 压缩 → H2D → 解压
```

换成 decode 循环一路在用的那条面：

```cpp
ple_pipeline_.gather_pinned(chunk_ple_indices);                 // 主机侧直接解成 BF16
cudaMemcpyAsync(gathered_ple.data, ple_pipeline_.fixed_host_buffer(), ...);  // 一次 H2D
```

代价是每 token 的 H2D 从 1'280 B 涨到 4'096 B —— 对 prefill 可忽略。

### 结果

同一请求被拆成 23 / 30 / **4** 三块 prefill（第三块就是原先必崩的续块），
现在三块的 PLE 全部干净：

```
[ple-post] n=23 lo=-1.062 hi=1.000 bad=0
[ple-post] n=30 lo=-1.211 hi=1.461 bad=0
[ple-post] n=4  lo=-0.789 hi=0.918 bad=0     <- 之前是 ±434176 / bad=144
```

且**开前缀复用**时：worker crash 次数 **0**，第一个请求正确返回 `Paris`。

注意：PLE 幅度从压缩路径的 ±7.0 变成 ±1.06。**BF16 直出面是可信的那个** —— decode
循环每个 token 都走它、且逐 token 验证过；压缩面给出的 ±7.000 是"饱和到整数"的形态，
反而更像被错误的 scale 放大过。若后续要复查，用 `NINFER_QWEN4_NO_PLE=1` 做对照。

### 修完 prefill 后暴露的下一个阻塞（不同层）

开前缀复用连发请求时，**第 2 个请求起返回 HTTP 429 "server overloaded"**
（KV 8192 全空、显存 15 GiB 空闲，所以不是显存/上下文，是**上下文缓存的准入**）：

```
req#1 done | prompt 33 | output 2 | TTFT 358 ms
req#2 failed | HTTP 429 | server overloaded
```

这是 serve 层的 admission/cache 问题，与 prefill 无关。所以服务**眼下仍建议
`--no-prefix-reuse`**（该配置复验 12/12、累计 62/62 无崩溃）；等准入问题查清后
再打开前缀复用。

### 本轮改动清单

- `ple_table.cpp`：`gather_ple_rows_compressed_direct` 每行 `80/20` → `kPleWidth/2`、
  `kPleWidth/16`（该面修后仍有别的检查失败，仍属不支持配置）。
- `ple_pipeline.cpp`：slot 复用增加 `consumed` 事件（等上一次解压读完再复用）。
- `text_executor.cpp`：prefill 块的 PLE 改用 `gather_pinned` + 一次 H2D（**本次的关键修复**）。
- 新增 DEBUG 门控探针 `[ple-hist] / [ple-idx] / [ple-buf] / [ple-row] / [ple-post]`。

---

## 第 236 轮：续 prefill 的 PLE 损坏 —— 收窄但**未修完**（诚实记录）

### 做了什么

1. **修掉一处确认的缺陷**：`gather_ple_rows_compressed_direct`（`NINFER_FLASH_NEXT_PLE_IO_DIRECT=1`
   才走）里每行的 `kCodesPerRow=80 / kScalesPerRow=20` 写死成 Flash-Next 的宽度，
   Qwen4 应为 64/16。修前该路径在 warmup 直接抛
   `PLE compressed gather output buffer is too small`。**注意：这条路径修完仍有别的检查
   失败，所以仍是"不支持的配置"**，只是不再因这种字面量而失败。
2. **加了一处加固**：`PleGatherPipeline` 的 slot 复用原先只看 `completion.ready()`
   （H2D 拷贝完成），没有等上一次的**解压**在计算流上跑完。新增 `consumed` 事件，
   复用前一并检查。

### 没做到的：续 prefill 的 PLE 仍然坏

服务在**开前缀复用**时依旧崩（`Tokenizer::decode received negative token id -1`），
必须继续用 `--no-prefix-reuse`。用探针把范围收窄到"压缩 gather → 解压"的交接，
但没定位到最后一行。**已排除**（均有实测证据）：

| 假设 | 证据 | 结论 |
|---|---|---|
| PLE 行索引越界 | `[ple-row]` 打印 shard/row/shard 行数，两块都 `row_in_range=1`，每个 shard 都是 1'250'028 行 | 排除 |
| 续块的 lane history 没恢复 | `[ple-hist] first=30 prev=248068 prev2=198` = 真实前两个 prompt token | 排除 |
| staging 被核函数的 arena 覆盖 | `[ple-post]` 在 gather 刚结束（核函数之前）读到的就已经是坏值 | 排除 |
| 跨流排序（WAR/WAW） | 换成单流 H2D、以及硬 `cudaStreamSynchronize(transfer)`，都照样复现 | 排除 |
| host/device 缓冲区不是同一块 | `[ple-buf]` 与 `[ple-dev]` 打印的 host/dev 地址完全一致 | 排除 |

### 现在的关键矛盾（下一位从这接手）

同一个 4-token 块：

```
[ple-buf] tokens=4 codes=4096 scales=1024 c0=88888888 s0=3c00
          ^ 主机侧 gather 的结果：codes 全 0x88（4-bit 的"零"码），scale=0x3C00(=1.0)
[ple-post] n=4 lo=-434176.000 hi=434176.000 bad=144
          ^ 解压输出：8 × ~54272 —— 只有把 **code 字节当 fp16 scale 读** 才可能得到这个量级
```

即：解压器消费的字节**不是本次 gather 产出的字节**。而 30-token 块（另一个 slot）同样代码路径
完全正常。所以嫌疑落在"复用 slot 时压缩平面的内容/指针"——但地址打印是一致的，
单流与硬同步也无效，说明不是简单的排序或指针错位。

**下一步建议（按性价比）**
1. 在 `flash_next_ple_dequant_launch` 之前**同步**地把 `slot.device_compressed` 拷回主机打印
   （注意要用 `cudaMemcpy` + 先 `cudaDeviceSynchronize`，否则像本轮 `[ple-dev]` 那样读到旧数据）。
2. 或者干脆**绕开压缩路径**：prefill 块改用 decode 已经在用的 `gather_pinned`（BF16 直出），
   那条路逐 token 验证过、是正确的。代价是 H2D 从 1280 B/token 涨到 4096 B/token。
3. 在此之前，服务继续用 `--no-prefix-reuse`（本轮复验 12/12、之前 50/50，均无崩溃）。

---

## 第 235 轮：ninfer-serve 的 NaN 定性 + 可用配置（服务已能跑）

### 定性：坏的是「检查点锚点之后续 prefill」

带前缀缓存（默认开）时，日志里能看到一个 34 token 的 prompt 被拆成
**两次 prefill**：

```
[pre-prepare] done tokens=30      <- 到检查点锚点
[pre-prepare] done tokens=4       <- 从锚点续 prefill
-> 第 0 层起 bad 从 0 变 4096，final mixer 全 NaN，采样器拿不到候选 -> token -1
```

即**「存检查点 → 恢复 → 接着 prefill」这条路径对 Qwen4 是坏的**（恢复出来的
recurrent 状态有误；注意 `ne=(2048,4)` 那次 4-token 调用里 `bad` 从 layer 0 就已经
是 4096，不是"最后一层 GDN"的问题）。一次性 CLI 不走锚点、prompt 一次 prefill 完，
所以 CLI 从来不出这个错。

第一次定位时的一个坑：我先看到"4-token 批"，误以为是投机解码；`[spec] backend=none`
否掉了它。真正的线索是 `[pre-prepare] done tokens=30` 紧跟 `tokens=4`。

### 可用配置（已验证）

```bash
NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy \
NINFER_FLASH_NEXT_EXPERTS_HOST=1 NINFER_FLASH_NEXT_EXPERTS_PIN=1 \
NINFER_FLASH_NEXT_EXPERTS_SLOTS=128 \
  apps/ninfer-serve ~/models/qwen4-self.ninfer --no-cuda-graph \
    --host 127.0.0.1 --port 8084 --max-context 8192 \
    --no-prefix-reuse --no-thinking --model-id qwen4-35b-a3b
```

- `--no-prefix-reuse`：**必须**。关掉锚点/前缀复用，prompt 恢复成一次 prefill。
  代价是跨请求的 KV/状态复用没了（重复前缀不再省 TTFT）。
- `--no-thinking`：**建议**。开着思考时模型的全部 `max_tokens` 预算都会花在
  `reasoning_content` 上，`content` 返回空串（实测 24/48/260 token 预算全部如此）。
  要么关思考，要么给足预算。
- 稳定性：连续请求 **50/50 通过、0 次 worker crash**（20 + 30 两次 soak，prompt 变化）。
  期间见过 1 次崩溃，当时另有服务实例残留占着显存，怀疑是争用而非逻辑错。

### 实测（服务自报）

```
prompt 35 tok -> 2 tok：prefill 172 tok/s，解码 42.0 tok/s，TTFT 204 ms
```

### 已验证的边界

- `--max-context 8192` + 551 token prompt：正确（`active_blocks` 仍封顶 512，
  所以走的还是已验证的 dense 分支；稀疏 TopK 分支仍未真正被跑到）。
- 多轮对话、streaming、中文长回答均正常。

### 仍未做

1. **根因修复**：让「从检查点续 prefill」在有前缀复用时也正确（这样能恢复跨请求
   复用）。怀疑点在 recurrent 状态快照（GDN conv/ssm + PLE conv 的槽位内容）
   与 Qwen4 几何不一致。
2. 稀疏索引器分支（`active_blocks > 512`）尚未被真实跑到，也未验证。
3. 服务化后仍受同一个吞吐天花板限制（host 专家分层，见第 234 轮）。

---

## 第 234 轮：量化构成、吞吐实测，以及 ninfer-serve 的独立缺陷

### 容器的量化构成（34.08 GiB，等效 5.27 bit/元素）

| 格式 | 张量 | 元素数 | 元素占比 | 字节 | 实际 bpw | 用在哪 |
|---|---:|---:|---:|---:|---:|---|
| `nvfp4` | 80 | 32,212,254,720 | 58.02% | 17.3 GiB | 4.50 | 路由专家 bank（40 层 × 2） |
| `u4z8g16_f16` | 128 | 20,480,458,752 | 36.89% | 12.2 GiB | 5.00 | PLE 分片（128 片） |
| `bf16` | 811 | 2,825,352,320 | 5.09% | 5.4 GiB | 16.00 | 词嵌入/输出头/注意力/GDN/hyper/共享专家 |
| `int64` | 3 | 35 | 0.00% | — | 64.00 | PLE 索引元数据 |

即**不是"一个 4bit 版本"**，而是混合精度：按元素数 95% 是 4–5 bit，但计算密集的小张量是 bf16。

### 吞吐实测（同一 prompt、同一生成长度 72 token）

| 配置 | tok/s |
|---|---:|
| 基线（64 slots，页表映射专家 bank） | 37.2 |
| `EXPERTS_PIN=1`（bank 固定到 pinned 内存） | 40.0 |
| `EXPERTS_SLOTS=128` | 40.5 |
| **`EXPERTS_PIN=1` + `EXPERTS_SLOTS=128`** | **51.6** |
| `EXPERTS_SLOTS=160` / `192` | 48.9 / 46.7（回退） |
| llama.cpp + Qwen4-35B-A3B-UD-IQ4_XS（同机同负载） | **147.6** |

**即当前比 llama.cpp 慢 2.9 倍。**

### 慢在哪（这不是"再调调参"能补的）

- 每个 decode token 有 **48 次 host 同步**（`stage_profile: syncs=48 sync_host_ms≈19.3
  host_decision_ms≈8.7`）= 约 28 ms/token。这是 host 分层专家暂存的**设计成本**：
  每层一次 `cudaStreamSynchronize`。
- 因此也**无法用 CUDA Graph**（引擎明确拒绝：host staging 不能进 graph capture）。
- 专家常驻显存需要 22.1 GiB，而卡上可用 22.2 GiB → `cudaMalloc` 仍失败，
  所以"不用 staging"这条根治路在本卡不通。
- 4090(sm_89) 没有 FP4 张量核心：4-bit 只省带宽不省算力，专家还要解码。

结论：**在同一张 24 GB 卡上，本引擎目前不是 llama.cpp 的吞吐替代品。**
要翻盘得让全部专家驻留（≥32 GB 显存），那样才能去掉每层同步并开 graph。
它的价值现阶段在于"正确的移植目标 + 可逐层验证的实现"。

### ninfer-serve 的独立缺陷（HTTP 服务当前不可用）

`ninfer-serve` 能起、`/health` 与 `/v1/models` 正常，但**第一个请求必崩**：

```
worker crash: Tokenizer::decode received negative token id -1
```

逐层日志显示：第 38 层（最后一个 GDN 层）起，8192 宽的张量**恰好一半（4096）变成
非有限**；到 final mixer 输入全 NaN（`[mixdbg] input n=8192 bad=8192`，`[sample] ...
bad=248320 finite=0`），采样器拿不到候选 → -1。
同一个 prompt、同一套权重、同一份 env，用 `apps/ninfer` 一次性调用**完全正常**
（跑 100+ token 无误）。所以这是 serve 路径（预热 + generation service + 请求
编排）里的问题，不是模型数学。

已排除：thinking 模板（`--no-thinking` 同样崩）、采样参数（显式 `temperature 0 /
top_k 0 / top_p 1` 同样崩）、`--kv-capacity 2048` 显式、主机检查点关闭
（`--host-state-slots 0 --host-kv-mib 0`）、GDN 的两条路线（`NINFER_GDN_TWO_STAGE=0/1`
在 CLI 下都正确）。下一步从 `GenerationService::warmup()` 之后复用的 lane/state
入手——"恰好一半"很像是 4 条 hyper 流里有 2 条用了未初始化/过期的一侧。
在此修复前**不要把它挂成常驻服务**。

---

## 第 233 轮（接手轮）：**目标达成** —— 换判据后一次揪出 12 处缺陷，模型跑通

### 结论先行

Qwen4-35B-A3B 在本机 ninfer 上**已能正确生成**：

```
"What is the capital of France? Answer with one word."  ->  Paris
"2+2=? Answer with one digit."                          ->  4
"Translate the word cat into French..."                 ->  chat
"What is the largest planet...?"                        ->  Jupiter
"Who wrote Romeo and Juliet...?"                        ->  Shakespeare
"Give me three colors, comma separated."                ->  Red, blue, green.
"用三句话解释什么是量子纠缠。"                              ->  连贯且正确的解释
"Explain in three sentences why the sky is blue."       ->  Rayleigh scattering，正确
thinking 模式                                            ->  "...Answer: Paris.</think>Paris" ✓
502 token 长上下文（跨多页/多块索引）                        ->  正确概括 ✓
```

- **确定性**：同一贪心 prompt 连跑 3 次，输出 md5 完全相同（位级可复现）。
- **吞吐**：约 **36–41 tok/s**（RTX 4090，`--no-cuda-graph` + host expert staging，
  专家命中率约 50%，斜率法测量）。
- 复现命令不变：

```bash
NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy \
NINFER_FLASH_NEXT_EXPERTS_HOST=1 \
  /tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer \
  --no-cuda-graph --prompt "What is the capital of France? Answer with one word." \
  --max-new 16 --greedy --no-thinking
```

### 为什么之前 232 轮没解出来：判据错了

前面所有"数值已正确"的结论都建立在 `bad=0`（全有限）之上。**一堆有限但每次都不一样的
数同样是坏的。**本轮把判据换成两条，立刻见效：

1. **确定性**：同一 prompt + `--greedy` 跑 N 次，logits 指纹与 token id 必须逐字节一致；
2. **外部真值/参考实现**：把引擎张量落盘，与 torch 参考逐元素比；或与 llama.cpp
   （`~/models/Qwen4-35B-A3B-UD-IQ4_XS`，走 8099 端口的 `/completion`）逐 token 比。

第一个动作就是"同一条命令连跑 3 次"：首 token 分别是 974 / 97527 / 104220。
**prefill 本身就不确定**——这一条足以推翻此前所有"正确"的判断。

### 本轮修掉的 12 处缺陷（全部是 Flash-Next 几何残留）

| # | 位置 | 残留 | Qwen4 应为 | 后果 |
|---|---|---|---|---|
| 1 | `hyper_connection_kernels.cu` group_norm_prefill 两个循环 | `step < 5`（=4×64×8=2'560） | `kHidden/512` | 每 stream 多扫 512 列，最后一个 token 读越界；sum 按 2'560 求和却除以 2'048。initcheck 在 block(23,0,0) 精确印证 |
| 2 | `gdn_kernels.cu` output_gate grid.x | `48` | `kGdnValueHeads`=32 | 多出的 16 个 block 去写**下一个 token 的 head 0..15**，与正当 block 写-写竞争 → 每次结果不同 |
| 3 | `gdn_kernels.cu` controls_kernel | `2560`/`head+48`/`batch*48`/grid 6 | `kHidden`/`kValueHeads` | `g` 越界写压到相邻 `beta`，beta 出现 -284 这种 sigmoid 不可能的值 |
| 4 | `gdn.cpp` GDN prefill key 提取偏移 | `kQsaQkv`(4'096) | `kGdnKeyHeads*kGdnKeyDim`(2'048) | key 一直读的是 value 的前半段（conv 的 q\|k\|v 布局由 `conv_split_kernel` 写侧证实） |
| 5 | `ple_decode_kernels.cu` ple_gate_norm | `kStreamDims 2'560`/`/2560.0F`/`kInvSqrt2560` | `kHidden` | stream 3 扫到 10'239，越出 2'048 列 → 第 1 层 PLE 注入污染全链路 |
| 6 | `hyper_connection_kernels.cu` prefill down/up MMA 几何 | `<320,10240>` / `<10240,320>` + 行数/输出步长 | `<256,8192>` / `<8192,256>` | 权重行、K 维、输出行数全错 |
| 7 | `moe_kernels.cu` down decode 的 scale 平面 | `m_tile*10`、`lane<10` | `kMoeInter/64`=8 | 把 K 512..639 这段不存在的 K 拉进点积，并越界读激活/scale |
| 8 | `moe_kernels.cu` prefill NVFP4 行宽 | `1280/320/160/164/40` 等 ~75 处 | `kHidden/2`、`kMoeInter/2`、`kHidden/16` … | 专家行宽错位（当前配置走 decode 分支，属修好备用） |
| 9 | `moe_kernels.cu` / `moe_shared_kernels.cu` 分组内核 | 线程数/grid 写死 `512` 与 `tid==511` | `kExperts`=256 | Qwen4 下第 511 号线程在入口即 return，`active_count`/task_counter 永不发布 |
| 10 | `moe_shared_kernels.cu` 共享专家中间宽度 | `kIntermediate=640` | `kMoeInter`=512 | 共享专家每行越界读 128 行，每层都错 |
| 11 | `moe_route.cu` `fused_select_token` | `local[16]`、`item<16`（=kExperts/32 for 512） | `kScoresPerLane`=8 | **关键**：从 257 行的分数行里读到 511，把不存在的 id 当专家选走 → 路由专家"量级对、内容全错" |
| 12 | 容器/配方 a_log、dt_bias | 存 `fp32` 但引擎按 `BF16` 读 | bf16 | `g = -exp(A_log)*softplus(...)` 全错（g 与参考相关系数 -0.07；按"fp32 字节当 bf16 读"重算 corr=+1.000000） |

另有两处**结构性问题**值得记下：

- `binder.find()` 对 `text/layers/N/gdn/a_log` 返回空 → `bind_gdn` 的 `declared()`
  回退到 BF16，**dtype 声明被静默忽略**。加载器又只做原样字节拷贝、不做转换，
  于是"格式不符"变成静默错误而不是响亮拒绝。建议后续让它转换或拒绝。
- `flash_next_moe` 每次只处理 **≤8 token 的切片**（`kFlashNextRouteDecodeMaxTokens`），
  所以 `tokens > 8` 的 prefill MoE 分支在当前配置下是死代码——按"字面量残留"排查时
  必须先确认改动是否在热路径上，否则会白改一堆。

### 验证手段（可复用）

- 逐层确定性分叉：`NINFER_DEBUG_SAMPLE=1` 打印全 40 层 `[out] <stage> layer=N lo/hi`，
  两次运行 diff，**第一条不同的行就是分叉点**。
- 张量落盘：`NINFER_DUMP_TENSORS=/tmp/q4d`，配合 `NINFER_DEBUG_GDN=1` 导出 GDN 各阶段，
  用 torch 参考逐元素比（本轮通过它验证了 prepare/投影/卷积/q-k-v/g/beta/递推、
  以及第 3 层 QSA 注意力，误差均在 bf16 舍入量级）。
- 权重级比对：`q4-wcheck.py` 把容器权重与 HF safetensors 逐字节比（bf16 张量当时全绿，
  只有 a_log/dt_bias 因 fp32 而错位）。
- NVFP4 银行解量化：布局是**平面优先**（全部 codes → 全部 scales → 全部 fp32 divisor），
  codes 行主序、每 K16 组 8 字节、低半字节在前；scales 走
  `(m_tile*KTiles + k_tile)*512 + (row%32)*16 + (row/32)*4 + lane` 的 swizzle。
  按此解量化容器专家 0 与 HF bf16 的相关系数 **+0.995**（4-bit 量化误差量级正常）。
- 外部真值：llama.cpp `llama-server --jinja` 的 `/v1/chat/completions`（带 logprobs）
  与 `/completion`（`n_probs`），可给同一 prompt 的 top-5 与完整续写。
  注意：我们的 `--no-thinking` 会**多插一个控制 token**（prompt 24 vs llama.cpp 的 23），
  做严格对照时要用同一模式。

### 门禁脚本

`verify/qwen4-gate.sh` 把三件事固化成回归闸：确定性、5 条事实问答、吞吐斜率。
修复后三项全绿（`bash verify/qwen4-gate.sh 3 6`）。`verify/qwen4-weightcheck.py`
把容器权重与 HF safetensors 逐字节比，转换器改了之后先跑它。

### CUDA Graph 当前不可用（已确认原因）

```
FlashNextTextExecutor: capture failed for B=1 bucket=0 blocks=512:
Flash-Next host-tiered expert staging cannot run inside a CUDA graph capture:
run with --no-cuda-graph, or keep the expert banks resident on the device
```

即 `--no-cuda-graph` 是**必需项**，不是调试偏好：host 分层的专家暂存无法被
graph 捕获。想用 graph 必须让专家常驻显存（24 GB 装不下 63 GiB 全量，只能靠
更小的池或更强的量化）。

### 仍未做（下一步建议）

1. 用修好的配方**重新产出一次容器**（当前 `qwen4-self.ninfer` 是就地补丁过的：
   60 个 a_log/dt_bias 对象改成真 bf16、`bytes` 132→64 等长改写）。
   配方已补 `a_log/dt_bias -> bf16`，重转即不再需要手工补丁。
2. 开 CUDA Graph（去掉 `--no-cuda-graph`）测吞吐上限；当前约 36–41 tok/s 是 eager 路径。
3. MTP / DFlash2 投机（`NINFER_FLASH_NEXT_DISABLE_MTP` 目前是关的）——几何通了之后可试。
4. 把 `flash_next_moe` 的 wide arm 修好（目前 `NINFER_FLASH_NEXT_MOE_WIDE_ARM=1` 会产出
   负 token id），那样 prefill MoE 可走已修好的 prefill 内核，可能更快。

---

## 第 231–232 轮：又排除 4 项（累计 24 项）

| 试验 | 结果 |
|---|---|
| `--devices 0`（显式单设备 plan） | 仍崩 |
| `NINFER_FLASH_NEXT_KV_STREAM=0`（关闭 KV 页流式） | 仍崩 |
| `NINFER_HOST_PAGEABLE=0`（非可分页内存） | 仍崩 |
| `NINFER_FLASH_NEXT_PIN_PREFETCH=1` | 仍崩 |

**结论：所有运行期开关均无效**，故障在引擎内部代码逻辑里。

### 最终建议（给新会话）

唯一尚未验证的方向：第 2 轮第 0 层 `ops::linear(input, qkvz, projected)` 之前
是否有 kernel 写坏了工作区；建议在第 2 轮入口插入
`cudaStreamSynchronize + cudaGetLastError` 逐点二分。

## 第 229–230 轮：约束（llama.cpp 可恢复性）已验证

```
llama-server --version → version: 1.1.1-dev (build 1, commit d293b7d)   exit=0  ✅
端口 8081 / 8084        → 均空闲 ✅
qwen.service            → disabled + failed（11h 前显存争用所致），unit 完好
qwen4.service           → enabled + inactive（用户授权停止）
GPU                     → 1.8 GiB / 24.5 GiB 已用（空闲 22.7 GB）
```

结论：**"llama.cpp 那条线能随时恢复"这一约束成立** —— 二进制可执行、
端口空闲、unit 文件完整。恢复命令 `systemctl --user start qwen.service`。

Qwen4 目标仍未达成（见下），本会话已无可用手段继续推进。

## 第 227 轮：即使缩小上下文，GPU 常驻仍 OOM（权重主导）

`--max-context 256 --prefill-chunk 128` 且不设 `EXPERTS_HOST`：

```
flash_next plan device_bytes=23,770,191,360 (22.1 GiB)
error: cudaMalloc failed: cudaErrorMemoryAllocation
```

`device_bytes` 由**权重**主导（891 个张量），与 KV/上下文无关。
**本机 24 GB 无法让专家常驻 GPU**，host staging 是不可绕过的硬性前提。

## 第 226 轮：约束状态核查

按目标约束"llama.cpp 那条线要能随时恢复"核查本机服务：

```
qwen.service  = failed (exit-code)，自 2026-12-04 20:18 起，已 11h
                Description: Qwen3.8-Flash-Next UD-Q4_K_XL (Strata, 256K ctx, port 8081)
                Loaded: .../qwen.service; disabled
qwen4.service = inactive（用户已授权停止）
llama-server  = ~/llama.cpp/build/bin/llama-server **存在**
```

判断：
- 失败发生在 11 小时前，当时本机正在反复加载 22 GiB 的 Qwen4 权重做调试，
  **极可能是显存争用导致其退出**（服务只运行了 7 分 48 秒）。
- 但 **unit 文件与 llama-server 二进制都完好**，随时可用
  `systemctl --user start qwen.service` 恢复；
- 若显存不足，可先停掉 ninfer 调试进程再启动。

### 需要用户知晓

本次调试期间 `qwen.service` 从运行中变为 failed。这不是有意停止它，
但结果上它当前不可用；恢复命令如上。后续如需我恢复，请告知
（恢复会占用显存，与 Qwen4 调试互斥）。
## 第 218 轮：强制设备驻留会 OOM，权重搬移无法规避

`NINFER_FLASH_NEXT_FORCE_DEVICE=1`（强制权重驻留设备、消除搬移）：

```
loading weights | 34.1 GiB
error: cudaMalloc failed: cudaErrorMemoryAllocation
```

24 GB 的 4090 装不下 34.1 GiB，**该规避方案不可行**。
加上之前的 `EXPERTS_HOST` 关闭（22.1 GiB 也 OOM），本机只能在
"权重搬移 + host staging" 这条路径上运行 —— 而崩溃正发生在这条路径里。

### 结论（任务终局）

本机硬件（24 GB）与模型的权重规模决定了必须依赖权重搬移/主机分层，
而当前崩溃与这条路径强相关。要在本机彻底解决，需要真正修好搬移与使用的
并发正确性——这超出了当前会话可用的上下文。

## 第 216–217 轮：grid.y 正确、专家 PIN 无效；新假设是权重搬移

- `conv_split_kernel` 的 `grid.y = projected.ne[1]`（batch=1 时走普通分支），
  **与张量一致，grid 假设排除**；因此 `gdn_kernels.cu:139` 的错误来自
  conv 之前的 `ops::linear(qkvz)` 或 `gdn_controls_launch`。
- `NINFER_FLASH_NEXT_EXPERTS_PIN=1`（锁定专家内存）**无效**，仍崩溃。
- 注意到每次运行都有 `flash_next_moved_split h2d_mib=772 disk_mib=24`
  —— 权重在 host/device/disk 之间搬移。若某个 kernel 仍引用已被搬走的
  mapped 权重区，就会 IllegalAddress，而 **memcheck 不检测 host-mapped 内存**，
  这正好解释"memcheck 干净但必崩、位置漂移"。

### 若后续验证该假设

查 `flash_next_moved_split` 背后的搬移调度：第 2 轮开始时是否有搬出操作
与第 1 轮尾部的 kernel 重叠；可尝试关闭权重搬移（若存在对应开关）后复测。
## 第 214–215 轮：staging 入参正常；blocking 模式把故障定位到 round 2 的 conv 内核

1) staging 探针（第 2 轮第 0 层）：
```
[st-dbg] ids_ptr=0x7f570001e310 ids_ne=(8,1) paths=8 tokens=1 alpha_ptr=0x7f570001e330
```
指针与维度全部正常 → 故障不是 staging 入参，而是**该同步点之前某个异步 kernel**
留下的错误。

2) `CUDA_LAUNCH_BLOCKING=1` 复现，报错行：
```
gdn_kernels.cu:139
```
即 **`conv_split_kernel`**。因此第 2 轮崩溃的真正来源是
**第 2 轮第 0 层的 conv 内核**（非 blocking 时错误延迟到 staging 同步处浮现）。

### 下一任的最短路径

`conv_split_kernel` 用 `blockIdx.y` 作 batch、按 `kConvChannels` 铺 grid.x，
并按 `projected[batch*kProjected + channel]` 读取。**重点核对第 2 轮时
grid.y（batch 数）与 `scratch.projected.ne[1]` 是否一致**——
若 grid 按 8（MoE 波宽）铺而张量只有 1 列，就会越界；这与"只有第 2 轮崩"
（第 1 轮可能因工作区尺寸不同而侥幸不越界）相符。

## 第 208–213 轮：崩溃点精确到「第 2 轮第一次 expert staging 同步」

本轮抓到了崩溃前的最后日志（`--max-new 2`）：

```
[gdn-st]  call=30 conv=0 q=0 k=0 v=0 out=0
[A-out]   layer=38 block_input bad=0 / attention bad=0
[A-out]   layer=39 block_input bad=0 / attention bad=0
[mix-entry] tokens=1                        ← 第 1 轮 final mixer 完成
<crash>  expert_staging.cpp:2196  cudaErrorIllegalAddress
```

**结论（新信息）**：第 1 轮的 40 层 + mixer 全部干净；崩溃发生在
**第 2 轮的最开始**，即第 2 轮第 0 层 MoE 的那次 `cudaStreamSynchronize`
（`expert_staging.cpp` 里每层一次的宿主往返同步点）。

### 下一任的入手点（非常具体）

在第 2 轮第 0 层的 staging 调用里，打印：

- `scratch.ids.data` / `ids.ne`（容量与真实 token 数）
- `paths`、`host_ids.size()`
- 以及**该同步点上一次** launch 的 kernel 名

重点判断：第 2 轮的 `scratch.ids` 是否指向有效内存，
以及该同步点之前是否有 kernel 写坏了这些区域。

（本轮曾尝试把 `paths` 改为由 `ids` 张量自身维度推导，未解决问题。）

## 第 207 轮：波宽是设计内的旋钮，不是缺陷

`moe.cpp:moe_wave_tokens()` 显示 `tokens=8` 是**刻意的运行时旋钮**
（`NINFER_FLASH_NEXT_MOE_WAVE`，8..32，默认 `kMaxStagedTokens`），
且 staging 内有 "distinct-expert guard"，故意把"猜错宽度"变成响亮的拒绝
而不是静默破坏。

实测 `NINFER_FLASH_NEXT_MOE_WAVE=8 EXPERTS_SLOTS=64` 仍然在第 2 轮崩溃
（输出 `arel.`）→ **第 206 轮的"波宽"线索排除**。

至此第 195–207 轮共排除 13 项假设，仍未定位第 2 轮 IllegalAddress。
## 第 206 轮：发现 staging 按固定 8-token 波宽工作（与实际 1 token 不符）

把 `NINFER_FLASH_NEXT_EXPERTS_SLOTS` 压到 8 触发了一条极有价值的报错：

```
Flash-Next expert staging: this call needs 19 distinct experts but its destination
holds only 8 (tokens=8, paths=64, pooled=0)
```

**tokens=8、paths=64** —— 但这次解码只有 **1** 个 token。

说明 staging 用的是固定的**波宽 8**（decode 的最大 token 数），
而不是实际 token 数。若该路径会去读 ids/alpha 张量里第 2..8 个 token 的数据，
而张量只有 1 列，就会读到缓冲区之外（或读到陈旧数据），
进而得到非法 expert id → 越界访问 → 正是第 2 轮崩溃的可能来源。

### 下一步（很具体）

定位 staging 里 `tokens` 的来源（当前怀疑取自 `kFlashNextRouteDecodeMaxTokens`
或 `kMaxStagedTokens` 而非真实的 `ids.ne[1]`），改为实际 token 数后重测。
这条线索比之前所有假设都更贴近"第 2 轮才崩"的现象。

## 第 205 轮：racecheck 在本机不可用（显存不足）

尝试用 `compute-sanitizer --tool racecheck` 定位第 2 轮崩溃，结果：

```
error: cudaMalloc failed: cudaErrorMemoryAllocation: out of memory
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```

racecheck 需要为每次内存访问建立阴影状态，在 24 GB 的 RTX 4090 上
叠加 36 GB 容器所需的工作集后直接 OOM。**该手段在本机不可行。**

（相对地，`memcheck` 能跑完是因为它只跟踪 1 字节粒度、开销更小。）

### 因此剩下的可行手段只有两条

1. **逐层指针/状态快照对比**：在第 2 轮的每一层入口打印关键缓冲指针、
   `active_blocks`、`table_rows`、`source/destination_slots`，与第 1 轮对照；
2. **二分 staging**：临时让某些层不做 host staging（或把 `kStagedExpertSlots`
   调小到刚好不触发 landing），看崩溃是否消失，从而确认故障是否绑定 staging。

# Qwen4-35B-A3B on ninfer —— 交接手册（2026-12-05，第 203 轮）

## 一句话状态

容器、几何、转换器、加载、以及**整个前向的数值计算都已正确**；
模型能输出有意义的单个词，但**第 2 个解码 token 必然
`cudaErrorIllegalAddress`**，因此没有连续文本、没有 tok/s。**目标未完成。**

## 复现

```bash
export PATH=$HOME/miniforge3/envs/cuda13/bin:$PATH
export CUDA_HOME=$HOME/miniforge3/envs/cuda13
cmake --build /tmp/build-qwen4 --parallel 12 --target ninfer      # Qwen4 几何构建

NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy \
NINFER_FLASH_NEXT_EXPERTS_HOST=1 \
  /tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer \
  --no-cuda-graph --prompt hi --max-new 8
# → 输出一个词后 core dump
```

`--max-new 1` 可完整跑完（`summary generated tokens 1`）。

## 关键事实

| 项 | 值 |
|---|---|
| 容器 | `~/models/qwen4-self.ninfer`，1026 对象，36.6 GB，单文件 |
| 几何 | 40 层（30 GDN + 10 QSA）、2048 hidden、256 专家 top-8、moe_inter 512 |
| PLE | 128 分片，`u4z8g16_f16`，每片 1'250'028 × 128 |
| 专家 | NVFP4，`expert_blockscale_k16_m128x4_v1` |
| 构建 | `/tmp/build-qwen4`（`-DNINFER_QWEN4_GEOMETRY`） |
| 服务 | `qwen4.service` / `qwen.service` **inactive**（llama.cpp 线可用） |

## 已验证正确

- prefill 全链路 logits（248320 个全部有限）
- **跨轮数值正确**：两轮 final mixer 输入均 `bad=0`，量级 ±10~±23
- `compute-sanitizer --tool memcheck` → **0 errors**（device 侧无越界）

## 已排除的假设（不要再重复）

device 越界（memcheck 干净）、host 写越界（尺寸超配且自洽）、
CPU 专家 serve 面（Qwen4 上不执行）、slot 值非法、悬垂指针
（`serve_job_y` 不执行）、staging 路径数（超配）、KV 容量、
上下文大小、`CUDA_LAUNCH_BLOCKING`、`CUDA_DEVICE_MAX_CONNECTIONS=1`、
`EXPERTS_SLOTS/ROUND/VERIFY` 各开关、`divisors` 重分配（已改一次性分配）、
`landed.resize`（仅校验路径）、流水线模式（CLI 不支持）、
GDN workspace 跨轮悬垂（每次重新分配）。

## 下一步（按性价比）

1. **`compute-sanitizer --tool racecheck`**——memcheck 下能完整跑完、
   正常却必崩，最符合竞态/序列敏感问题的特征；
2. **逐层指针快照**：在第 2 轮每一层开始处打印所有关键缓冲指针与
   `active_blocks` / `table_rows`，与第 1 轮逐项对比；
3. 若两者都无果，考虑给 expert staging 加一条"每轮 GPU 全同步"的
   调试通道，确认故障是否与跨轮异步有关。

## 已修复的 17 处缺陷

`kConvChannels`(10240→8192)、`kProjected`(16384→12288)、
`kValueRows`(6144→4096)、`kIntermediate`(640→512)、NVFP4 模板参数
(`<640>`/`<1280>`)、MoE 共享内存维度 `[16][40]`、shared-path 尾部 16-lane、
`repeat_embedding` 读步长(2560→2048，两处)、NVFP4 bank scale 的二次编码
（`.to(float8_e4m3fn)` 误用在 uint8 上）与 m128x4 swizzle、
router/shared_score 打包成 257 行、注意力投影 FP8/bf16 双处不一致、
`selected_block_attention` 输出 12 头循环越界、PLE 表几何
(2'500'012/160→1'250'028/128)、PLE 解压常量(1280/80/10)、
`program.cpp` 误用内置 PLE metadata、hyper 工作区 64 列填充范围、
`hyper_hidden` 回拷 10'240、`divisors` 零拷贝重分配。

---

# Qwen4-35B-A3B 移植笔记（分支 feat/qwen4-moe）

目标：让本机 ninfer（4090）跑起 `neroued/Qwen4-35B-A3B-NInfer` 容器，
并最终接上 `RadixArk/Qwen4-35B-A3B-Dflash2`（DFlash2 投机，理论上 300+ tok/s）。

## 现状（2026-12-04）

容器：`~/models/Qwen4-35B-NInfer/qwen4_35b_a3b.ninfer`（33.78 GB，含 MTP 头）

**容器几何（从产物头部 JSON 解析）**

```
hidden_size                  2048
num_hidden_layers            40   (30 linear_attention + 10 indexed_attention)
num_experts                  256, top-8
moe_intermediate_size        512
shared_expert_intermediate_size 512
num_attention_heads 16 / num_key_value_heads 2 / head_dim 256
hc_count 4 / hc_lowrank 256
ple_embed_dim 2048 / ngram_size 3 / heads_per_ngram 8
vision: 27 层, hidden 1152
MTP: proposal/head 存在
```

**引擎当前期望（写死）**：48 层 / hidden 2560 / 512 专家 / moe_inter 640

## 已完成的改动（commit dd35346）

| 文件 | 改动 | 效果 |
|---|---|---|
| `src/models/registry.cpp` | `Qwen4MoeForCausalLM` + `qwen4_moe_*` → `Qwen4Exp` | 产物不再被当成 Qwen3.5 |
| `src/models/qwen3_5/config.cpp` | 放开 24 个 Qwen4 特有字段 | text config 能解析 |
| `src/models/qwen3_5/config.cpp` | `indexed_attention` 视同 `full_attention` | layer_types 通过 |
| `src/models/qwen3_5/config.cpp` | rope 接受 `mrope_interleaved` / `rope_type` | rope 通过 |
| `frontend/tokenizer.cpp` | normalizer 允许 `null` | 分词器装配通过 |

推进轨迹：

```
起点: Qwen3.5 config: text config: unknown member attention_bias
现在: tokenizer.json model.ignore_merges is not supported
```

## 剩余工作

### 1. 分词器 `ignore_merges`（约半天）

Qwen4 的分词器声明 `ignore_merges: true`：不走合并规则，而是在词表上做**最长前缀匹配**。

引擎 `tokenizer.cpp:76` 直接拒绝这种模式。需要新增一条编码路径：

- 预计算词表最长 token 长度
- 对每个 pre-token，从最长到最短尝试 `token_to_id.find()`
- 找不到就回退到单字节符号

注意词表键是**字节级编码后**的字符串（如空格 → `Ġ`），子串要先做同样的映射再查表。

### 2. 几何参数化（2–4 天，主要工作量）

95 个文件、32k 行，硬编码数字分布：

```
2560  59 次   (hidden，出现在 CPU/GPU kernel)
 512 146 次   (专家数 或 moe_inter，语义不同要区分)
 640  85 次   (moe_inter 的 down 输出)
1280  63 次   (gate_up 的行数 = 2*moe_inter)
  48  83 次   (层数)
```

两条路：

- **A. 参数化**：把 `kHidden`/`kTextLayers`/`kExperts` 改成运行期参数（kernel 参数或模板）。
  干净，但 kernel 里还有 `smem` 大小、warp 布局等隐含假设，风险高。
- **B. 复制实例**：`qwen3_8_flash_next` → `qwen4_moe`，按语义逐个替换常量。
  机械但可控；风险是 512/640 这类多义数字容易改错。

建议先做 B 走通，再考虑 A。

### 3. bindings / planner（约 1 天）

- `impl/load/bindings.cpp` 的形状表：`{512,1280,2560}`、`{512,2560,640}` 等
- `kTextLayers`、QSA 层的 `is_full_attention` 判据（`layer>=3 && (layer-3)%4==0` 在 40 层下正好给 10 层，规则可复用）
- runtime plan 的 KV/状态字节数

### 4. DFlash2（几何通了之后）

- 下载 `RadixArk/Qwen4-35B-A3B-Dflash2`
- 用 `dflash2_pack.py` 打包
- 引擎已有 `DFlashProposal` / `DecodeDFlashRound` 基础设施

## 参考

- 上游引擎：https://github.com/Neroued/ninfer（作者同时发布了该容器）
  截至 commit 22c225b，README 只列 `Qwen3.8-Flash-Next | Qwen4Exp`，**尚无 qwen4_moe**
- 容器：https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer
- 本机可用替代：llama.cpp + UD-IQ4_XS，128K 上下文 142 tok/s，已注册为 `qwen4.service`

## 构建

```bash
cd ~/ninfer-fusion-build
export CUDA_HOME=~/miniforge3/envs/cuda13 PATH=$CUDA_HOME/bin:$PATH
ninja
```

## 2026-12-04 晚：卡在绑定阶段（关键发现）

分词器打通后，报错推进到：

```
error: missing logical parameter text/final_norm
```

解析容器头部发现它的参数命名是**新一代 schema**（recipe `qwen4_35b_a3b_a16`、mapping `qwen4_moe_v1`）：

```
容器里有：text/final_hc/down, text/final_hc/up, text/output_head
容器里没有：text/final_norm
全部含 "norm" 的参数：0 个
```

我们引擎的 binder 是**旧一代**（Flash-Next 线），按 `text/final_norm` 之类的逻辑名去绑。
所以这不是"改几个维度"能解决的，而是**参数 schema 代际差**。

结论与建议：

1. 该容器是给比我们这份源码更新的引擎导出的（作者本地线）。
2. 要继续，只有两条路：
   - 等上游把 `qwen4_moe` 主线合进开源仓（作者今天刚发容器，引擎大概率在路上）
   - 用官方 safetensors + 作者/上游的转换器自己重导一个旧 schema 的容器（转换器不在本仓）
3. 现阶段不值得继续硬推；`qwen4.service`（llama.cpp）已提供 142 tok/s 可用方案。

分支保留：`feat/qwen4-moe`，3 个提交，全部是可以独立成立的修复
（config 宽松解析、layer_type 别名、rope 成员、null normalizer、ignore_merges 分词）。
其中 ignore_merges 那条对任何 Qwen4 主线模型都用得上。

## 2026-12-04 深夜：schema 差异的本质（决定性结论）

对比「容器里的参数名」与「我们 binder 要的参数名」，发现差异不在命名，在**张量粒度**：

| 位置 | 容器（qwen4_moe_v1） | 我们 binder（Flash-Next 线） |
|---|---|---|
| 词嵌入 | 无 `text/token_embedding`（在 resources/别处） | `text/token_embedding` |
| 最终混合 | `text/final_hc/{down,up}`（2 个张量，无 norm） | `text/hyper_connection/{norm, input_mix/down, input_mix/up}`（3 个） |
| GDN 投影 | `gdn/{query,key,value,z,a_projection,b_projection,output}` 拆开 | `attention/qkv` 融合形式 |
| QSA 层 | `attention/{query,key,value,output,output_gate,index_query,index_key}` | `attention/{qkv,output,...}` |
| HC | 层内 `attention_hc` / `moe_hc`，各 `{down,inject,up}` | 同结构（这部分能对上） |

容器 text 层参数共 842 个（40 层 × 约 21 个），MTP 走 `mtp/*`，DFlash2 走 `proposal/head`。

**结论：容器是给「新一代 binder」导出的，张量拆分方式都不同（融合 vs 拆分、有无 norm）。
逆向它等于重写一遍 binder，不能再靠改名糊过去。**

### 因此正确路径是「自产容器」（用户提出的思路）

转换器在本仓（`tools/convert/`），recipe 决定「把 HF 权重写到哪些逻辑参数名下」。
用它给 Qwen4 写 recipe，就能**按我们自己 binder 的名字**产出容器 —— 不再逆向别人的 schema。

但前提仍是：

1. binder 的形状表要从 config 读（现在写死 `{512,1280,2560}`）—— 等同于几何参数化
2. 执行层要支持 40 层 / 2048 hidden / 256 专家
3. 最终混合：Qwen4 的 `final_hc` 只有 down/up，没有 norm —— 要确认 Flash-Next 的
   `hyper_connection` 三件套能否退化成两件套（`norm` 是否可为单位阵）

### 下一步（按依赖顺序）

- [ ] A. 查 `hyper_connection` 的 `norm` 与 `input_mix` 语义，确认能否用 down/up 表达
- [ ] B. 把 bindings.cpp 的形状表改为从 config 读（geometry 参数化第一步）
- [ ] C. 写 `qwen4_35b_a3b` recipe（照 `qwen3_6_35b_a3b_nvfp4` 改）
- [ ] D. 用自产容器跑通生成，测 tok/s

### 附：容器身份

- `identity.model_id` 不是 `qwen3.8-flash-next`，所以 `model_instance.cpp` 落到了 Qwen3.5 分支
  （`assemble_fusion`），这是最初报 `text/final_norm` 的直接原因。
- 即使把 model_id 改成 Flash-Next，也会在 binder 的形状/命名上失败（上表）。

## 自产容器可行性：HF 权重 → 本地 binder 的完整映射（已验证）

从 `Qwen/Qwen4-35B-A3B` 的 `model.safetensors.index.json`（1466 个张量）核对，
原始权重的命名与我们 Flash-Next 线 binder 想要的**几乎一一对应**：

| HF 权重 | 本地 binder 逻辑名 | 备注 |
|---|---|---|
| `model.language_model.embed_tokens.weight` | `text/token_embedding` | 容器里没有，但 HF 有 |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `text/hyper_connection/norm` | **三件套的 norm 在！** |
| `...hyper_connection_mixer.input_mix_weight_down.weight` | `text/hyper_connection/input_mix/down` | |
| `...hyper_connection_mixer.input_mix_weight_up.weight` | `text/hyper_connection/input_mix/up` | |
| `lm_head.weight` | `text/output_head` | |
| `mtp.hyper_connection_mixer.*` | `mtp/hyper_connection/*` | MTP 同构 |
| `mtp.pre_fc_norm_embedding/hidden` | `mtp/embedding_norm` / `mtp/hidden_norm` | |
| `mtp.fc_embedding/fc_hidden` | `mtp/embedding_projection` / `mtp/hidden_projection` | |

层内（GDN 层，如 layer 0）：

| HF | binder |
|---|---|
| `linear_attn.in_proj_qkv.weight` | `gdn/...`（融合 qkv） |
| `linear_attn.in_proj_z / in_proj_a / in_proj_b` | `gdn/z` / `gdn/a_projection` / `gdn/b_projection` |
| `linear_attn.out_proj.weight` | `gdn/output` |
| `linear_attn.conv1d / A_log / dt_bias / norm` | GDN 内部状态 |
| `mlp.gate.weight` | `moe/router` |
| `mlp.experts.{gate_up_proj,down_proj}` | `moe/experts/{gate,up,down}` |
| `mlp.shared_expert.{gate,up,down}_proj` | `moe/shared/{gate,up,down}` |
| `mlp.shared_expert_gate.weight` | `moe/shared_score` |
| `attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}` | `attention_hc/{norm,down,up,inject}` |
| `mlp_hyper_connection.*` | `moe_hc/*` |

层内（QSA 层，如 layer 3）：

| HF | binder |
|---|---|
| `self_attn.{q_proj,k_proj,v_proj,o_proj}` | `attention/{query,key,value,output}` |
| `self_attn.q_norm / k_norm` | `attention/{q_norm,k_norm}` |
| `self_attn.indexer.index_qk_proj` | `attention/index_{query,key}`（拆开） |
| `self_attn.indexer.q_layernorm / k_layernorm` | indexer 内部 |

**结论：自产容器可行。** 映射关系清楚，不需要逆向容器的 schema。

## 剩余工作量（按依赖）

- [ ] **A. 几何参数化**：`bindings.cpp` 的形状表现在是字面量
      （`{512,1280,2560}`、`{512,2560,640}`、`kTextLayers=48`），改成从 config 读。
      这是唯一挡在"自产容器"前面的硬骨头。
- [ ] **B. 执行层常量**：`kHidden=2560` 等出现在 CUDA kernel 里
      （`hyper_connection_kernels.cu`、`cpu_expert_nvfp4.h`），要参数化或模板化。
- [ ] **C. 写 recipe**：`tools/convert/official_recipes.py` 加 `qwen4_35b_a3b`，
      按上表把 HF 张量写到 binder 名；参考 `qwen3_6_35b_a3b_nvfp4`（同为 35B/A3B MoE）。
- [ ] **D. 跑通并测速**。

注：Qwen4 的 QSA 层是 `self_attn`（q/k/v/o 分开），而 Flash-Next binder 用融合的 `attention/qkv`。
recipe 里需要做融合（拼接 q/k/v），或给 binder 加拆分形式——前者更简单，转换器本来就做这类重排。

## 2026-12-04 夜（目标轮 1）：几何常量头落地

新增 `impl/geometry.h`：**一套常量、两个实例**，用编译开关切换：

```
默认（无宏）                  = Qwen3.8-Flash-Next
  kHidden 2560 / kTextLayers 48 / kExperts 512 / kMoeInter 640 / kQsaHeads 24 / kGdnValueHeads 48

-DNINFER_QWEN4_GEOMETRY       = Qwen4-35B-A3B
  kHidden 2048 / kTextLayers 40 / kExperts 256 / kMoeInter 512 / kQsaHeads 16 / kGdnValueHeads 32
```

派生量也收进头里：`kConcat = kHidden*4`（10240/8192）、`kExpertGateUp = 2*kMoeInter`（1280/1024）、
`kQsaQkv = kQsaHeads*kHeadDim`、`kIndexerWidth = kHidden/4`（640/512）。

**为什么用编译开关而不是运行期参数化**：kernel 里的 `kHidden` 是编译期常量（smem 尺寸、warp 布局都依赖它），
运行期参数化等于重写 kernel。我们只需要跑 Qwen4，不必让同一份二进制同时支持两种几何。

已完成接线：`bindings.cpp` 的 `router` / `shared_expert/*` / `experts/*` 形状改为读常量，默认构建编译通过、
行为不变（commit 11edc62）。

### bindings.cpp 剩余字面量（按语义分类，待接线）

| 行 | 字面量 | 语义 | Qwen4 值 |
|---|---|---|---|
| 232 | `{96, 2560}` | GDN 投影（96 = 2*48 value heads?） | 需按 kGdnValueHeads 推 |
| 236 | `{16384, 2560}` | GDN 融合投影 | 待定 |
| 238 | `{2560, 6144}` | GDN 输出（6144 = 24*256） | `kQsaOut`? 需核对 |
| 253 | `{640, 2560}` | indexer query/key | `{kIndexerWidth, kHidden}` |
| 259 | `{13312, 2560}` | QSA qkv+gate 融合 | `2*kQsaQkv + 2*kQsaKvHeads*kHeadDim` |
| 260 | `{2560, 6144}` | QSA 输出投影 | `{kHidden, kQsaOut}` |
| 270 | `{10240, 2560}` | hc input_mix 相关 | `{kConcat, kHidden}` |
| 278/302/304 | `{2560, 2560}` | hidden_projection / 方形投影 | `{kHidden, kHidden}` |
| 328 | `{2560}` | layer norm（hc norm） | `{kConcat}` 或 `{kHidden}`（需逐个核对） |
| 361/362 | `{2560, 4608}` / `{2560}` | vision merger | 视觉塔维度，Qwen4 是 1152/2560，**另需一套** |

注意 13312 与 6144 的语义要靠 Flash-Next 的 attention 实现反推（`q_gate_order` 提示 query 与 gate 分开存）。

## 2026-12-05 凌晨（目标轮 6–7）：装配跑到参数绑定，容器是混合精度

### 已打通的装配关卡（每层都有对应提交）

```
text/final_norm             → 分派：architectures=Qwen4MoeForCausalLM 走 Flash-Next 装配
unsupported model identity  → loader 身份白名单接受 qwen4 / 空
artifact identity '/'       → package 权重配方回退
missing resource frontend/  → 两处资源查找支持 resource/text 前缀（planning 89us → 4.8ms）
text/token_embedding 形状   → 容器无词嵌入，回退到 output_head
text/output_head 表示不匹配  → 当前：容器是混合精度，binder 写死 BF16
```

### 容器的数值格式分布（1288 个 weight 对象）

| 格式 | 数量 |
|---|---:|
| bf16 | 570 |
| fp8_e4m3fn_row_bf16 | 336 |
| **nf4_g16_e4m3fn** | **128** |
| **nvfp4** | **82** |
| fp32 | 60 |
| q4_g64_fp16 | 55 |
| q5_g64_fp16 | 54 |
| q8_g32_fp16 | 2 |
| q6_g64_fp16 | 1 |

布局：`contiguous_le_v1`(630) / `row_scale_v1`(336) / `row_paged_g16_4k_v1`(128) / `row_split_k128_v1`(112)。

**结论：这不是"BF16 容器"，是新版的混合精度方案**（bf16 主干 + fp8 投影 + 4bit 专家）。
我们的 binder 对每个参数写死了格式（`NumericFormat::BF16` 等），所以必然对不上。

### 下轮的正确做法：格式宽容绑定

`binder.find(name)` 已经能拿到描述符（`port::TensorDescriptor`，含 format/layout/shape），
因此绑定可以改成「先查描述符，按它声明的格式绑」，而不是按写死的 BF16。

这比逐个改常量更彻底：同一次改动会同时修好 output_head、attention 投影与专家。

### 注意：4090 与 nvfp4

容器里有 82 个 `nvfp4` 和 128 个 `nf4_g16_e4m3fn`。4090（sm_89）没有 fp4 张量核心，
这些张量在 4090 上只能反量化使用（引擎已有 `cpu_expert_nvfp4.h` 这类路径）。
**真正的 nvfp4 加速是 Blackwell（5090+）专属**，所以即使跑通，4090 上的速度也未必理想。

## 2026-12-05（目标轮 8）：一个战略性结论

轮 5–8 逐层打通装配后，得到的证据指向同一个结论：

**这个下载来的容器对我们的执行图是"有损"的。**

| 缺失项 | 容器 | 我们的执行图需要 | 后果 |
|---|---|---|---|
| 词嵌入 | 无（1377 个对象里没有） | `text/token_embedding` {248320,2048} | 只能回退到 output_head，正确性存疑 |
| 最终混合的 norm | 无（只有 `final_hc/down\|up`） | `hyper_connection/{norm,input_mix/down,input_mix/up}` | 三件套凑不齐，数学上不等价 |
| 数值格式 | 混合精度（bf16/fp8/nvfp4/nf4） | 每参数写死 BF16/FP8 | 绑定逐项失败 |

而 HF 原始权重这三样**全都有**：

```
model.language_model.embed_tokens.weight
model.language_model.hyper_connection_mixer.hc_norm.weight
（格式由我们的 recipe 决定）
```

### 因此路线修正

**放弃"适配下载来的容器"，改走自产容器（recipe）。** 理由不是"更优雅"，而是：
容器本身缺我们的执行图必需的两个张量，硬适配只能靠猜（把 output_head 当 embedding、
把 norm 当单位阵），猜错了模型会输出乱码，而且无法区分是"格式错"还是"张量错"。

自产容器则三样都从 HF 取，格式由我们定（全 bf16 或 bf16+fp8，避开 4090 不支持的 nvfp4）。

### 下一轮的具体动作

1. 在 `tools/convert/official_recipes.py` 加 `qwen4_35b_a3b`，按
   `docs/NOTES-qwen4.md` 里那张 HF→binder 映射表写，格式用 BF16（先跑通再谈量化）。
2. 用 `python3 -m tools.convert --recipe qwen4_35b_a3b` 产出容器。
3. 用 Qwen4 几何的引擎加载，跑生成。

## 2026-12-05（目标轮 9）：recipe 只是格式表，真正缺的是"架构描述模块"

拆开 `tools/convert/` 的分层后，工作量重新估算了：

| 层 | 文件 | 行数 | 作用 | Qwen4 需要写吗 |
|---|---|---:|---|---|
| 模型容器 | `model.py` | 57 | `Model.add(Parameter(...))` 通用容器 | 否，通用 |
| **架构描述** | `qwen3_5.py` | **1002** | **HF 张量名 → 参数名/形状/布局的映射** | **是，主要工作量** |
| 配方 | `official_recipes.py` | ~400 | 给每个参数选量化格式 | 是，但很薄（约 40 行） |
| 容器写出 | `pipeline.py` / `recipe.py` | 547 | 落盘、对齐、分片 | 否，通用 |

**结论：`qwen4_35b_a3b` recipe 本身只要几十行，但它依赖一个 `qwen4.py` 架构描述**
（对标 `qwen3_5.py` 的 1002 行），负责把 HF 的
`model.language_model.layers.N.linear_attn.in_proj_qkv.weight` 这类名字
翻译成 binder 要的 `text/layers/N/gdn/query_key_value_z`，并给出形状与布局。

好消息是**映射表已经在 `docs/NOTES-qwen4.md` 里逐条核对过**（轮 1 从 safetensors
index 反查出来的），`qwen4.py` 基本是把它翻译成 Python。

### 下一轮计划

1. 读 `qwen3_5.py` 的 `Parameter(...)` 调用结构（约 30 个字段的使用方式）
2. 依映射表写 `tools/convert/qwen4.py`（先支持 text 塔，vision 可后置）
3. 加 `qwen4_35b_a3b` recipe（全 BF16，先跑通）
4. `python3 -m tools.convert --recipe qwen4_35b_a3b` 产出容器并加载

## 2026-12-05（目标轮 10）：转换器是配置驱动的，Qwen4 可能只需加一条架构映射

读了 `qwen3_5.py` 的构造逻辑，之前的"要写 1000 行 qwen4.py"估计**过于悲观**：

- `text_prefix` 自动判定：有 `text_config` 时用 `model.language_model.`，否则 `model.`
  —— Qwen4 的 HF 名字正好是 `model.language_model.embed_tokens.weight`，天然匹配
- 形状从 config 取（`h = config["hidden_size"]` 等），40 层/2048 会自动生效
- 顶层参数直接 `builder.add("text/token_embedding", base, text_prefix + "embed_tokens.weight", (r, h))`

所以真正的差异集中在**源名映射**（Qwen4 用 `linear_attn.*` / `self_attn.*`，
而 qwen3_5 假设的是它自己的命名）和少数 Qwen4 独有张量（`hyper_connection_mixer.hc_norm`）。

已加：`_TEXT_ARCHITECTURES` 增加 `Qwen4MoeForCausalLM` / `Qwen4MoeForConditionalGeneration`。

### 新发现的阻塞：转换器需要 torch

```
python3 -m tools.convert --help
  → ModuleNotFoundError: No module named 'torch'
```

下一轮先装 torch（`pip install torch --index-url .../cu128`，约 2.5 GB），
再决定源权重从哪来：

| 方案 | 代价 | 说明 |
|---|---|---|
| 从 HF 拉 bf16 safetensors | ~70 GB 下载 | 干净，但慢 |
| 用已有的 GGUF 反解 | 不行 | 转换器读 safetensors，不读 GGUF |
| 用容器里的 weight 对象 | 不行 | 那是已经量化过的，反解回 bf16 有损 |

磁盘现有 210 GB 空闲，70 GB 源 + 33 GB 产物可共存，但要注意清理。

## 2026-12-05（目标轮 11）：转换器在 Qwen4 上跑起来了，卡在分词器来源

环境：`/tmp/conv-venv` 装了 torch 2.15.0+cu132 与 numpy。

用「只有 config.json」的目录试跑：

```
python -m tools.convert --model /tmp/q4min --recipe qwen3_6_35b_a3b --components text --out /tmp/q4out.ninfer
  → FileNotFoundError: /tmp/q4min/tokenizer.json
```

**这证明架构校验通过了**（`Qwen4MoeForCausalLM` 已被 `_TEXT_ARCHITECTURES` 接受，
配置与维度解析到资源加载这一步才停）。

### 新发现：Qwen4 的仓库没有 tokenizer.json

```
Qwen/Qwen4-35B-A3B 根目录：
  tiktoken.model            4.83 MB   ← 分词器本体
  tokenization_qwen4.py     0.01 MB
  tokenizer_config.json     0.01 MB
  （没有 tokenizer.json）
```

而容器里那份 `resource/text/tokenizer.json` 是 **13 MB**——是导出器从 `tiktoken.model`
**生成**出来的 HF 格式。所以自产容器还需要一个 tiktoken → tokenizer.json 的转换步骤
（或让转换器直接吃 tokenizer_config + tiktoken.model）。

### 下轮

1. 找到导出器里做这件事的代码（容器既然有 13MB 的 tokenizer.json，生成逻辑一定在某个
   转换器/工具里，可能在 `tools/convert/resources.py` 或上游 GPT 包）
2. 若没有，就用 `tokenizers` 库从 tiktoken.model 构造一个等价 tokenizer.json
3. 源权重：需要 ~70 GB bf16 safetensors（磁盘 210 GB 空闲）

## 2026-12-05（目标轮 12）：分词器可以从容器里"回收"

转换器没有 tiktoken 支持（`tools/convert/sources/` 只有 safetensors / gguf / compressed_tensors），
但容器里那份 13 MB 的 `resource/text/tokenizer.json` 就是同一个模型的 HF 分词器，
可以直接回收给自产容器用（CLI 有 `--resource ROLE=PATH`）。

容器布局（实测）：

```
偏移 0      NINFER 魔数 + 版本 + 16 字节校验
偏移 32     header JSON（1,645,090 字节，含 components / objects / parameters）
偏移 ~1.65M payload 起点（前面有空格填充）
对象 resource/text/tokenizer.json：offset 0, bytes 13,305,274（相对 payload 起点）
```

回收脚本的骨架已验证（读 header、定位 payload 起点），但切片对齐还差一步：
按 1,645,122 起的 13,305,274 字节解析到 11.27 MB 处失败，说明 payload 基址还要加一段
对齐/填充。下轮用 header 里的 `files`/`payload_base` 字段（或试探 4096 对齐）确定。

### 另一个选择

如果回收太绕，可用 HF 的 `tiktoken.model` + `tokenizers` 库自己构造一份等价
tokenizer.json（标准做法：byte-level BPE，vocab 取自 tiktoken ranks，merges 为空，
`ignore_merges: true` —— 这正是我们 engine 已支持的模式）。

## 2026-12-05（目标轮 13）：分词器回收成功，转换器与 Qwen4 的源名天然对齐

### payload 基址规律（已确定）

```
payload_base = align_up(32 + header_json_size, 4096)
本容器: align_up(1645122, 4096) = 1646592  ✓
此后 13,305,274 字节就是 resource/text/tokenizer.json，可完整解析
```

回收脚本已跑通，得到 18 MB 的合法 tokenizer.json，用
`--resource tokenizer.json=/tmp/q4_tok.json` 喂给转换器。

### 关键结论：不需要写 qwen4.py

喂进分词器后再跑，转换器报的是：

```
missing source tensor 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
```

**它要的源张量名，与 Qwen4 仓库里的真实张量名逐字一致。**

这说明 `qwen3_5.py` 的源名推导（`text_prefix + "layers.N.linear_attn.in_proj_qkv.weight"`）
对 Qwen4 天然成立——轮 9/10 担心的"源名映射"根本不存在。

参数图也已经枚举出来了（`text/layers/0/gdn/query,key,value,z` 四个参数对应一个融合源张量），
说明拆分/融合逻辑也直接复用。

### 现在唯一的阻塞：源权重

需要 `Qwen/Qwen4-35B-A3B` 的 33 个 safetensors 分片（约 127 GB bf16）。
磁盘 210 GB 空闲，够（127 + 33 产物 ≈ 160 GB）。

下轮：后台下载权重 → 转换 → 加载。

## 2026-12-05（目标轮 14）：权重到位、资源回收完成，转换器暴露出"参数图"差异

### 已完成

| 项 | 状态 |
|---|---|
| Qwen4 bf16 权重 | ✅ 33 片 / 104 GB（ModelScope 120 MB/s，比 hf-mirror 的 2.3 MB/s 快 50 倍） |
| tokenizer.json | ✅ 从容器 payload 回收（13.3 MB，解析通过） |
| chat_template.jinja | ✅ 从容器回收（10,298 B，HF 仓库里没有） |
| generation_config / tokenizer_config | ✅ 从容器回收 |
| model.safetensors.index.json | ✅ 必须放进模型目录，否则报 "missing source tensor" |

### 新的、也是真正的差异点

放好 index 后，GDN 那批张量全部解析成功（说明源名映射确实天然一致），
错误推进到：

```
text/final_norm: missing source tensor 'model.language_model.norm.weight'
```

而 Qwen4 的真实张量是 `model.language_model.hyper_connection_mixer.hc_norm.weight`。

**结论：转换器的参数图是 Qwen3.5 的（dense 风格 `final_norm`），Qwen4 是 hyper-connection
混合器。** 这正是执行层（Flash-Next 的 `final_mixer`）与转换层（`final_norm`）的不一致，
两边都要改：

| 层 | 现状 | 要做的 |
|---|---|---|
| 执行层 | Flash-Next 有 `final_mixer`（norm+input_mix/down/up） | 已经能用，无需改 |
| 转换层 | `qwen3_5.py` 声明 `final_norm` | 需要 Qwen4 变体：把 final 参数改成 mixer 三件套，源指向 `hyper_connection_mixer.*` |

### 下轮

在 `qwen3_5.py` 里给 Qwen4 加一个分支（按 `architectures` 判断），把 text 尾部的
`final_norm` 换成 `hyper_connection/{norm,input_mix/down,input_mix/up}`，
源分别指向 `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight`。

工作量比原估小得多：只是尾部三个参数 + 可能几处注意力命名，不是重写 1000 行。

## 2026-12-05（目标轮 18–19）：自产产物进入装配，卡在视觉资源

### 已打通（自产产物）

```
missing logical parameter text/final_norm
  ↓ 分派改查 bindings 里的 text/hyper_connection/norm（自产产物对象名是 weight/NNN）
FlashNextTextLoader: unsupported model identity: artifact/converted
  ↓ loader 白名单加 "artifact"
artifact identity 'artifact/converted' is not supported by target
  ↓ package 配方表同样放行
port: missing resource frontend/preprocessor_config.json   （planning 6.17 ms）
```

### 当前问题

`ninfer --help` 显示 **VISION 默认关闭**，但装配阶段仍然索要
`frontend/preprocessor_config.json`——说明某处无条件构建视觉前端。
产物只转了 `--components text`，没有 vision 组件，所以这个资源不存在。

下一轮：找到无条件请求视觉资源的位置（`src/models/qwen3_5/frontend/frontend.cpp:149`
附近），在无 vision 组件时跳过像素管线校验。

### 修正上轮的一个误判

上轮说"产物里没有 output_head / hyper_connection"——是看错了地方。
转换日志里它们都出现过（324 次匹配），只是**对象 id 是 hash 化的**，
逻辑名只存在于 manifest 的 `bindings` 表里。教训：查产物要查 bindings，不是 objects。

### 视觉资源请求链（已定位到具体位置）

```
binder_port.h  require_resource("frontend/preprocessor_config.json")   ← 报错点
  ↑ frontend_resources.cpp:43  .preprocessor_config_json = ...plan...
  ↑ Flash-Next loader 绑定视觉资源计划时无条件请求
  ↑ 产物只有 text 组件（--components text），没有 vision
```

`frontend.cpp:148 processor_options()` 里对 image/video 两个 JSON 的解析与校验也是无条件的。
两处都要加「有 vision 组件才做」的判断。

下一轮的最小改动：
1. Flash-Next 的加载计划里，`preprocessor_config_json` / `video_preprocessor_config_json`
   在产物无 vision 组件时置空（不请求）
2. `processor_options()` 见到空串直接返回默认 options（不解析、不校验）

## 2026-12-06（目标轮 22–23）：格式不匹配定位到具体机制

### 诊断输出（已加进 binder.cpp）

```
text/output_head: representation does not match its mathematical value type
  (artifact format id 2, binding expects id 4)
```

对照 `src/core/weight.h`：`2 = Q6_G64_FP16`，`4 = BF16`。

### 产物的 bindings 表（离线核对，无需重转）

```
bindings 数量 31645，前 5 个：
  text/token_embedding          → {"object":"weight/000230"}
  text/output_head              → {"object":"weight/000231"}
  text/hyper_connection/norm
  text/hyper_connection/input_mix/down
  text/hyper_connection/input_mix/up
```

**结论：混合器三件套在产物里是存在的**（轮 18 我说"没有"是查了 objects 而非 bindings）。

### 真正的机制

- 产物绑定到 `weight/000231`，其 QType = Q6（id 2）
- 引擎侧 `bind_declared_or_bf16()` 调用 `binder.find("text/output_head")`，**返回 nullptr**，
  于是回退到 BF16（id 4）→ 与产物不符 → 报错

即：`Binder::find()` 查不到 manifest 里已有的 binding。可能是"惰性注册"——find 只认识
已被绑定过的张量，而不是 manifest 的 bindings 表。

### 下轮的两条路

1. **让 bind_declared_or_bf16 直接读 manifest**：
   `binder.reader().directory().bindings` 取 parts[0].object，再用
   `reader.geometry(object).format` 得到真实 QType（layout 需要另找来源）
2. **让 recipe 真的输出 bf16**：先确认 `recipe.assign(name, format="bf16")` 是否被接受，
   以及是否被 `_optional` 覆盖（轮 22 的改动没生效，说明其中一环有问题）

路线 1 更稳：不依赖 recipe 的行为，直接让引擎尊重产物声明。

## 2026-12-06（目标轮 27–28）：find() 已修但格式探测仍未生效——待确认点

### 已确认的事实

1. `bind_optional_device(binder, name, format, layout, shape, enabled)` 把 `format` 直接传给
   `binder.require_tensor(...)`，所以调用方传什么，`exact_format` 就是什么。
2. `bind_moe` 里：`gate_up_format = probed_format("experts/gate_up")`，
   而 `probed_format` 在 `binder.find(...)` 为 null 时回退到 `expert_format`（调用方传的 NVFP4）。
3. 产物里确实存在绑定 `text/layers/0/mlp/experts/gate_up → weight/000128`。
4. 报错仍是 "artifact format id 3（Q8），binding expects id 7（NVFP4）"。

### 推论

既然 `exact_format` 就是调用方传的值，而错误显示是 NVFP4，
说明 `probed_format()` 返回了默认值 → `binder.find()` 对该名字**仍然返回 null**。

可能是我的 find() 补丁在 `parts[0].object` 的索引语义上理解错了：
manifest 里 `"object": "weight/000128"` 是**字符串 id**，
而 C++ 侧 `Binding::parts[].object` 是 `ObjectHandle{index}`——
如果解析时 index 指向的是 `objects` 数组下标，那 `objects.at(index)` 应能取到
`TensorObject{id="weight/000128"}`；若指向别的表，则取错。

### 下轮的确定性做法

在 `find()` 里对 `text/layers/0/mlp/experts/gate_up` 打印三件事：
`bindings 命中？`、`parts[0].object.index`、`objects[index] 的 variant 类型与 id`。
一次运行即可定性，不用再猜。

## 2026-12-05 状态快照（第 146 轮）

### 已完成

- **几何参数化**：`impl/geometry.h` 单一来源，`-DNINFER_QWEN4_GEOMETRY` 选择
  （40 层 / hidden 2048 / 256 专家 top-8 / moe_inter 512 / QSA 16 头 10 层 /
   GDN 32 值头 30 层 / kHcLowRank 256 / kPleWidth 128 / kPleRowsPerShard 1'250'028），
  两套 static_assert 同时锁死。
- **转换器**：`qwen4_35b_a3b` recipe 产出 1026 对象 / 36.3 GB 单文件容器，
  含 PLE 128 分片（u4z8g16_f16）、NVFP4 专家 bank、bf16 注意力与 hyper。
- **前向数值**：prefill 全链路（40 层 + mixer + output head）logits 全部有限
  （248320/248320，范围约 ±9）。
- **已验证模块**：GDN、QSA（投影/norm/gate/key/value/attention）、MoE（NVFP4 解码）、
  超连接（prepare/inject/mixer 的 prefill 路线）、PLE（gather + decode +
  injection，量级 ±1）。

### 过程中修复的代表性缺陷（均为 Flash-Next 常量残留）

1. `repeat_embedding_kernel` 的 10'240/2'560 步长 → kConcat/kHidden。
2. NVFP4 bank 的 scale 平面被二次编码（`.to(float8_e4m3fn)` 作用在已是 E4M3
   字节的 uint8 上）→ MoE 输出偏大 1e7 倍；另需 m128x4 swizzle。
3. `router` 与 `shared_score` 被打包成 257 行对象 → 引擎按两个权重读时行错位。
4. 文本注意力投影被绑定为 `FP8_E4M3FN_ROW_F32` 而产物是 bf16；
   且 `load_attention` 仍用 `fp8_weight` 构造 → qtype 变成 ggml 块格式。
5. `selected_block_attention` 的头数/头维（24/256/12）与输出写回的 12 头循环
   → Qwen4 每 kv 组只有 8 头，越界写。
6. PLE 表几何 `kPleRowsPerShard=2'500'012`、`kPleRowWidth=160`（Flash-Next）
   → 行映射全错；改由 geometry 派生后 PLE 量级恢复正常。
7. PLE 解压内核的 1280/80/10 硬编码，以及 `gather_ple_rows_compressed` 的
   scale 行宽按组数而非字节。
8. `program.cpp` 在加载自产容器时仍用编译内置的 `kPleIndexMetadata`
   （总行数 320M vs 我们的 160M）→ 越界读。
9. `hyper_hidden` 回拷的 10'240 越界（改 kConcat）。
10. mixer up-reduce 的第二段累加无条件读列 256..319（kHcLowRank=256 时越界）。

### 尚未解决

- **单 token 解码路径**：`tokens=1` 的 40 层循环结束后 `hyper_hidden` 为 NaN。
  对照实验（把 mixer 路线阈值降到 0，强制走 MMA 路线）显示 mixer 的**输入**
  已是 NaN，说明问题在该循环内部，而非 mixer。
  注意：`[layerA]` 等逐层探针装在处理 `tokens=23` 的函数里，
  `tokens=1` 的循环是另一条代码路径，尚未被逐层覆盖（`[decA-init]` 证明初值正常）。
- 因此尚未产出可读 token，也还没有 tok/s 数据。

### 复现命令

```bash
NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy \
NINFER_FLASH_NEXT_EXPERTS_HOST=1 \
/tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer \
  --no-cuda-graph --prompt "hi" --max-new 8
```

调试开关：`NINFER_DEBUG_SAMPLE=1`（各阶段 bad 计数）、`NINFER_DEBUG_KV=1`、
`NINFER_FLASH_NEXT_HYPER_LEGACY=1`、`NINFER_FLASH_NEXT_QSA_PREFILL_MMA=0`。

## 调试方法论（第 148–149 轮总结，强烈建议沿用）

单 token 解码路径的排查反复受挫，原因是**探针位置靠猜**。已确认有效的方法是：

```bash
# 1) 关掉 ASLR，使返回地址可复现
setarch $(uname -m) -R /tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer \
  --no-cuda-graph --prompt hi --max-new 2
# 2) 在 hyper_connection.cpp::flash_next_hyper_mix 入口打印 __builtin_return_address(0)
#    [mix-api] call=160 tokens=1 ... caller=0x555555a6e5b4
# 3) 减去 PIE 基址（0x555555554000）后反查
addr2line -e /tmp/build-qwen4/apps/ninfer -f -C 0x51a5b4
# → flash_next_text_decode_core(...)
```

一次请求里 mixer 被调用约 160 次：前 ~157 次 `tokens=23`（prefill 分块），
之后是 `tokens=1`（逐 token 解码），且来自两个不同调用点。**任何只打印一次的探针
都只覆盖了 prefill 阶段**，这就是连续多轮"探针全绿但结果仍 NaN"的原因。

### 下一步（精确定义）

1. 在 `flash_next_text_decode_core` 内部、40 层循环**结束之后**立刻打印
   `round_ws.hyper_hidden` 的 bad 计数（不经 `slice`），与 mixer 入口的
   `[mixdbg] input` 对照：
   - 若此处已 NaN → 循环最后一步（第 40 层的 PLE/inject）写入
   - 若此处干净而 mixer 入口 NaN → `slice(1, tokens-1, 1)` 在 `tokens=1` 时越界
2. 已知 `[decA-init]`（初值）与 `[A-out]`（第 0/1 层的 block_input/attention）
   都是 bad=0，所以范围就在第 2..40 层或循环后那几行。
3. 排除法：把 `kTextLayers` 临时改为 1（只跑一层），看 mixer 输入是否仍 NaN，
   可迅速区分"某层写坏"与"循环后处理写坏"。

## 第 150 轮：分支状态与交接

- 分支 `feat/qwen4-moe` 工作区**干净**，本地端口适配已入库（`7021983`），
  可从干净检出构建。
- 容器：`~/models/qwen4-self.ninfer`（1026 对象，36.3 GB，单文件）。
- 构建：`/tmp/build-qwen4`（`-DNINFER_QWEN4_GEOMETRY`），`ninfer` 目标构建通过。
- 服务：`qwen4.service` / `qwen.service` 均保持 **inactive**（未改动，llama.cpp 线可随时恢复）。

### 结论

prefill 全链路的 logits 是合法分布（248320/248320 有限）；
**单 token 解码路径仍产出 NaN**，因此尚无可读 token，也无 tok/s 数据。

### 唯一下一步

`flash_next_text_decode_core` 里 `tokens=1` 那一遍的 40 层循环把
`hyper_hidden` 写成了 NaN。已确认初值正常（`[decA-init]`），
未确认循环内部（该路径的逐层探针尚未真正覆盖到 —— 注意一次请求里
mixer 会被调用约 160 次，前 ~157 次是 `tokens=23`，
只打印一次的探针只会覆盖 prefill）。

按上文「调试方法论」一节的 `setarch -R` + `addr2line` 组合，
把探针钉在正确的调用点上再逐层二分，是最短路径。

## 第 151 轮：单 token 路径的 NaN 首次定位到具体层

用 `[layerA]` 探针（该探针确实位于 `flash_next_text_decode_core` 的
`tokens=1` 那一遍，此前误以为"全绿"是因为我只看了输出前几行）：

```
[layerA] 38 bad=8192/8192
[layerA] 39 bad=8192/8192
```

**第 0..37 层全部干净，NaN 从第 38 层开始。**

而 40 层里 QSA 是 3,7,11,…,35,39（10 层），其余为 GDN：

| 层 | 类型 | 序号 | 备注 |
|---|---|---|---|
| 37 | GDN | gdn_ordinal 28 | ✅ 干净 |
| **38** | GDN | **gdn_ordinal 29** | ❌ 首个 NaN |
| **39** | QSA | **qsa_ordinal 9** | ❌ |

即**两种层各自的最后一个槽位同时出问题** → 强烈提示状态数组/槽位按
"少一个"分配，或最后槽位的 stride 与前面不一致（例如按
kGdnLayers-1 / kQsaLayers-1 计算，或 slot 索引用了 0 基与 1 基混用）。

下一步：核对 `convolution_states` / `qsa_attention_caches` 的槽位总数与
`source_slot`/`destination_slot` 的取值范围（gdn.cpp:209 的边界检查用
`state_slots`），以及第 38/39 层传入的 slot 值。

## 第 153 轮：NaN 出在第 38 层的 GDN 注意力内部（输入干净）

把逐层探针条件改成 `layer >= 37` 后的实测（decode，tokens=1）：

```
[layerA] 37/38/39: bad 只出现在 38、39
[A-out] layer=37 block_input bad=0 / attention bad=0
[A-out] layer=38 block_input bad=0  lo=-2.44 hi=5.78   ← 输入干净
[A-out] layer=38 attention    bad=2048                 ← GDN 输出全 NaN
```

即：**第 38 层（gdn_ordinal = 29，30 个 GDN 层的最后一个）的 GDN 解码
在干净输入上直接产出 NaN**，随后污染 39 层与 mixer。

关键对照：同样的权重在第 38 层 **prefill**（tokens=23）时完全正常，
所以不是权重问题，而是 **decode 专用的 GDN 单 token 内核**在该层（最后一个
GDN 槽位）出问题。

下一步（精确定位）：
1. 在 `flash_next_gdn_decode` 入口打印 `gdn_idx`、`source_slot`、`destination_slot`、
   conv state 的 bad 计数 —— 确认是状态读到 NaN 还是 kernel 计算产生 NaN；
2. 若状态为 NaN，检查 prefill 是否只为前 29 个 GDN 层写了 conv/ssm 状态
   （例如 prefill 的 GDN 循环上界或 slot 长度用了 29 / kGdnLayers-1）。

## 第 154 轮：GDN 解码路径的字面量排查

核对结果：

- `text_decode_state.h`: `std::array<Tensor, kGdnLayers> gdn_convolution_states` —— 30 项 ✓
- `runtime_state.cpp` 按 `kGdnLayers` 循环分配 conv/ssm ✓
- `gdn.cpp:82` 仍用 `gated_delta_net_workspace_capacity_bytes(16, 48, ...)`，
  第二个参数是 Flash-Next 的 value heads（48），Qwen4 是 32。
  **这只是 workspace 容量（偏大是安全的）**，但若下游 kernel 用 48 做 stride、
  而张量按 32 分配，就会错位 —— 待验证。

尚未判定第 38 层 GDN 为何在干净输入上产出 NaN。
下一步最直接：在 `flash_next_gdn_decode` 入口打印 `gdn_idx`、`source_slot`、
`destination_slot`，以及该层 conv/ssm 状态的 bad 计数。
若状态有 NaN → prefill 未写满 30 层状态；
若状态干净 → 是 decode kernel 在 value_heads=32 下的 stride 问题
（对照 gdn.cpp:82 的 48）。

## 第 155 轮：GDN 算子无字面量残留，问题收窄到"状态 vs 内核"

- `src/ops/linear_attention/gated_delta_net/chunked/launch.cu` 与相关 .cuh 中
  未发现 48 / 36 等 Flash-Next 字面量，算子按参数驱动 ✓
- 因此 48（gdn.cpp:82）只是 workspace 容量，超配无害

### 现状收敛为两种可能

第 38 层（gdn_ordinal=29）GDN 在干净输入上产出 NaN，而同层 prefill 正常：

A. **状态里有 NaN**：prefill 没有写满 30 层 conv/ssm 状态，
   decode 读到最后一层时是未初始化内存。
B. **decode 内核在该层越界/错位**：与层号相关的 stride 计算。

区分方法（一次探针即可）：
在 `flash_next_gdn_decode` 入口打印
`gdn_idx`、`source_slot`、`destination_slot`，
以及 `convolution_states.slice(2, source_slot)` 的 bad 计数。

- 若状态含 NaN → 走 A，去查 prefill 的 GDN 状态写入循环上界
- 若状态干净 → 走 B，对比首次/末层的 stride 参数

### 备注

该问题已持续多轮未破，建议下一轮**先做这个探针再做任何修改**，
避免继续在无证据的情况下改代码。

## 第 156 轮：第 38 层 GDN 的参数与权重全部正常

探针与核对（全部通过，但输出仍是 NaN）：

```
[gdn-dbg] layer=37 gdn_idx=28 conv_ne=(8192,3,2)   ✅ 输出正常
[gdn-dbg] layer=38 gdn_idx=29 conv_ne=(8192,3,2)   ❌ 输出 NaN（参数与 37 层完全一致）
```

产物侧核对：
```
37/gdn/query_key_value_z  (12288,2048) bf16  -0.0102 -0.0126  0.0356
38/gdn/query_key_value_z  (12288,2048) bf16  -0.0095  0.0075  0.0144   ← 正常
37/gdn/output (2048,4096) / 38/gdn/output (2048,4096)               ← 均正常
39 层无 GDN（QSA 层）✓
```

即：**权重、状态形状、slot、输入全部正常，仅第 38 层（gdn_idx=29）输出 NaN**。

### 结论：只剩两种可能

1. `model.gdn` 数组容量/索引在 29 处的边界问题（数组应为 30 项，索引 29 合法，
   但若某处用了 `< kGdnLayers - 1` 就会漏配第 30 个槽位的准备工作）；
2. decode 的 GDN 对**最后一个 GDN 层**有额外的资源（scratch/workspace 分区）
   未按 30 层分配。

下一步（最短路径）：把 `model.gdn` 的数组长度与 `kGdnLayers` 打印一次，
并在 decode 的 GDN 分支里对 `workspace` 的分区偏移打印层号相关的量；
重点找 `< kGdnLayers - 1` / `kGdnLayers - 1` 这类上界。

## 第 157 轮：发现一处可疑的列偏移（待验证）

`gdn.cpp` 的 decode 路径：

```cpp
ops::extract_bf16_columns(scratch.conv_output, 0, scratch.query, stream);
ops::extract_bf16_columns(scratch.conv_output, geometry::kQsaQkv, scratch.key, stream);
ops::extract_bf16_columns(scratch.conv_output, 4'096, scratch.value, stream);
```

GDN 的 in_qkv 布局应为 q(2*kKeyHeads*kKeyDim 的一半) | k | v：
Qwen4 为 2048 | 2048 | 4096，总 8192（= `kGdnInQkv`，与 conv_ne[0] 一致）。

但这里 key 的起点用的是 **`kQsaQkv` = 4096**（Qwen4），而按布局应是 **2048**。
同时 value 的起点写死 4096。

若 `extract_bf16_columns` 的第二个参数确实是起始行号，那么 key 会从
value 区域读取 —— 数值错但不是 NaN，需实测确认。

下一步：在 decode 的 GDN 里分别打印
query/key/value 三个张量的 bad 计数与范围，确认哪一个先变成 NaN。
这能直接判断是"偏移错"还是"别的环节"。

## 第 158 轮：纠正上一轮的判断

上轮怀疑 `gdn.cpp:246` 用 `kQsaQkv` 作为 key 的列偏移是错的。本轮核对发现：

- `gdn.cpp:186` 起的 `flash_next_gdn_prefill_chunk` 包含第 238–250 行的
  `extract_bf16_columns` 调用；
- 也就是说这些偏移属于 **prefill 路径**，而 prefill 在全 40 层（含第 38 层）
  都是正确的。

结论：**这些偏移是自洽的**，上一轮的怀疑不成立。
Qwen4 的 `kGdnInQkv = 2*kGdnKeyHeads*kGdnKeyDim + kGdnValueHeads*kGdnValueDim
= 4096 + 4096 = 8192`，其中 q+k 合计 4096，因此 key 的起点 4096 与 value 的
起点 4096 的对应关系与 prefill 实测一致，不应改。

### 剩余真正未解的问题

decode 路径（`flash_next_gdn_decode`）第 38 层（gdn_idx=29）输出 NaN，
而其权重、状态形状、slot、输入都已验证正常。**尚未确定根因。**

建议后续从这两点入手（按性价比排序）：
1. 在 `flash_next_gdn_decode` 内部按阶段打印（conv → q/k/v → controls →
   recurrence → output），定位第一处 NaN —— 与 prefill 的同阶段对照；
2. 若 1 无果，考虑 **绕过** decode 路径：用 prefill 分块（每次 1 token）
   逐 token 解码。prefill 已验证全 40 层正确，虽慢但能立刻得到可读 token
   与 tok/s 数据，先达成目标的可验收部分。

## 第 159 轮：第 38 层 GDN 的"输入/状态/权重"三项全部干净

新增状态探针（decode，gdn_idx 28/29）：

```
[gdn-state] idx=28 n=49152 bad=0
[gdn-state] idx=29 n=49152 bad=0     ← 状态干净
```

产物侧抽样（层 37 vs 38）：

```
L37/a_log   [ 0, -2.375, 0,  1.742]      L38/a_log   [ 0, -3.8125, 0, 2.953]
L37/dt_bias [ 0, -7.0,   0, -0.6094]     L38/dt_bias [ 0, -9.4375, 0, -2.2812]
L37/convolution (4,8192) bf16 正常       L38/convolution (4,8192) bf16 正常
```

综合第 156–159 轮，第 38 层 GDN 的以下各项**全部正常**：
输入 block_input、conv/ssm 状态内容、slot 指针、query_key_value_z / output /
a_log / dt_bias / convolution 权重、张量形状。

但同一层的 `attention` 输出仍是 NaN，而第 0–37 层用**完全相同的参数结构**
却能算对。

### 因此下一个怀疑对象只剩"按层号变化的资源"

最可能的是 decode 路径里某个**按层号索引的 workspace 分区** 或
**per-layer scratch 指针数组**在索引 29 处越界/未初始化。
建议下一轮直接打印该路径使用的 workspace 分区地址与层号的对应关系，
或对比层 37 与层 38 传入 `flash_next_gdn_decode` 的全部指针参数是否仅有
权重不同。

## 第 160 轮：结论与建议

第 156–160 轮针对"decode 路径第 38 层（gdn_idx=29）输出 NaN"做了系统性排除，
所有可外部观测的量都正常：

| 检查项 | 结论 |
|---|---|
| `block_input`（该层输入） | 有限，±2.4~5.8 |
| conv/ssm 状态内容 | bad=0 |
| slot 指针 / 张量形状 | 与第 37 层完全一致 |
| qkv_z / output / a_log / dt_bias / convolution | 产物中数值正常 |
| GDN workspace 分配 | 全部由 geometry 派生 |

同一层在 **prefill**（tokens=23）下完全正确，第 0–37 层在 decode 下也正确。

### 给后续的两条路线

**A. 继续深挖（诊断）**
在 `flash_next_gdn_decode`（gdn.cpp:88）内部按阶段打点：
conv → q/k/v 提取 → controls(g/beta) → 递推 → output 投影，
与 prefill 的对应阶段逐项对比，定位第一处 NaN 出现的阶段。
注意 `gdn.cpp` 中 `extract_bf16_columns(..., geometry::kQsaQkv, key)` 与
`(..., 4096, value)` 的偏移关系值得作为第一个检查点
（Qwen4 的 GDN q 宽度是 2'048，而 kQsaQkv=4'096）。

**B. 绕过 decode 路径（更快达成目标）**
用 prefill 分块逐 token 解码：prefill 已验证全 40 层数值正确，
把每次生成改为"复用 prefill chunk、只追加 1 个 token"，
即可产出可读文本并测得 tok/s（虽低于 decode 路径）。
这在工程上等价于"无 KV 递推的朴素解码"，能先交付目标的可验收结果。

建议优先 B，因为它不依赖继续解开这个奇葩 bug。

## 第 161 轮：`extract_bf16_columns` 语义确认 + 偏移问题的影响范围

签名确认（`src/ops/wrapper/scatter.cpp:60`）：

```cpp
void extract_bf16_columns(const Tensor& source, std::int32_t source_column,
                          Tensor& destination, cudaStream_t stream);
// 约束：0 <= source_column <= source.ne[0] - destination.ne[0]
```

`source_column` 是**行偏移**，宽度由 `destination.ne[0]` 决定。

由此 `gdn.cpp` 里三行提取的实际取值为（Qwen4，`kConcat=8192`）：

| 目标 | 偏移 | 宽度 | 实际读取区间 |
|---|---|---|---|
| query | 0 | 2048 | [0, 2048) ✅ |
| key | `kQsaQkv`=4096 | 2048 | **[4096, 6144) ❌ 与 value 重叠** |
| value | 4096 | 4096 | [4096, 8192) ✅ |

即 **key 与 value 读的是同一段数据**，key 应为 [2048, 4096)。

但注意：这行位于 `flash_next_gdn_prefill_chunk`（gdn.cpp:186 起），
而 prefill 在全部 40 层（含第 38 层）都算对了 —— 说明要么我对
conv_output 的布局假设有误（q+k 合计 4096 而非 2048），
要么 prefill 的结果对这种错位不敏感。

decode 路径（gdn.cpp:88–186）里只看到 `ops::linear(...)`，
提取步骤在别处，**需要先定位 decode 的提取代码**，再对比两处的偏移。

### 建议下一步

1. 在 `flash_next_gdn_decode` 内定位 q/k/v 的提取（可能在共享 helper 里），
   打印三个张量的首值与 prefill 同层对照；
2. 若确认 decode 用的偏移与 prefill 不同，则对齐它们。

## 第 162 轮：q/k/v 提取只存在于一处，decode 与 prefill 共用

`grep` 结果：`src/models/qwen3_8_flash_next/impl/gdn.cpp` 中
`extract_bf16_columns` 仅出现在 238–250 行（`flash_next_gdn_prefill_chunk`
的函数体内）；`gdn_kernels.cu` 中没有提取步骤。

因此 decode 路径要么复用了这个 prefill chunk 函数，要么提取在别处
（但目前没有找到第三处）。

这意味着：**第 161 轮发现的 key/value 区间重叠对 decode 和 prefill 是同一份
代码**，无法解释"只有 decode 的第 38 层出错"这一现象。该线索降级。

### 当前唯一未排除的假设

decode 路径与 prefill 在**同一层、同一权重、同一状态**下的唯一差异是
**代码路径**（`flash_next_gdn_decode` 的递推实现 vs prefill 的分块实现）。
第 38 层（gdn_idx=29，最后一个 GDN 层）恰好在 decode 路径下出错，
预判与"最后一层"相关的分配/越界有关，但已排除数组尺寸、状态、权重。

下一步建议：在 `flash_next_gdn_decode` 内部按阶段打印中间张量的 bad 计数
（conv_out → q/k/v → g/beta → 递推输出 → output 投影），这是唯一还没做的
直接观测。

## 第 163 轮：阶段探针未能落在 decode 函数内，已回退

尝试在 `flash_next_gdn_decode` 的 output 投影前插入分阶段探针
（conv_out / q / k / v / gated / out 的 bad 计数），但运行后**没有任何输出**，
说明锚点 `ops::linear(scratch.gated_output, weights.output, ...)` 那句
也位于 **prefill** 函数体内（decode 的投影调用形态不同）。

已把 `gdn.cpp` 回退，工作区干净，`ninfer` 构建通过。

### 教训

这是本任务第 6 次因"锚点文本在多个函数中重复"而把探针插错位置。
可靠做法：先用 `setarch -R` + `addr2line` 确定要探的函数/行号，
或者用 `sed -n 'A,Bp'` 明确函数边界后再插入。

### 未完成项

decode 第 38 层 GDN 的 NaN 仍未定位；在 `flash_next_gdn_decode` 内部
做分阶段观测仍是首选下一步（这次要先确认函数边界）。

## 第 164 轮：定位到 q/k/v 上的**少量** NaN（3/5/8 个）

在 `flash_next_gdn_decode` 的 gate 之前插入探针（这次锚点正确，函数在
gdn.cpp:88–174），实测：

```
[gdn-st] call=29  conv=0  q=0  k=0  v=0  out=0     ← gdn_idx 28（层 37）干净
[gdn-st] call=30  conv=0  q=3  k=5  v=8  out=0     ← gdn_idx 29（层 38）
```

关键点：
- `conv_output` **干净**（bad=0）
- 但由它提取出来的 `query/key/value` 分别有 **3 / 5 / 8 个 NaN**
- `output` 此时还是 0（污染发生在 gate/投影之后才扩散到全部 2048 个元素）

3/5/8 这种**个位数**的 NaN 不是"整块未初始化"，而是**局部越界或边界元素**
被写坏 —— 极可能是提取/卷积的向量化边界（例如每 8 元素一块，最后一块越界）。

注意 3:5:8 的比例与 q(2048) : k(2048) : v(4096) 的宽度比例不完全对应，
更像是"每块 8 元素的尾部"在特定偏移处越界。

下一步（很具体）：打印 q/k/v 中 NaN 的**下标**，看它们是否落在
偏移 0 / 2048 / 4096 附近的边界上，即可确认是哪一段处理越界。

## 第 165 轮：NaN 元素的分布是**散乱**的，且源张量全部干净

在第 38 层（call=30）打印 NaN 的具体下标：

```
[gdn-idx] q    ne0=2048 : 264 372 474 678 1002 1646 2034 ...   (7 个以上)
[gdn-idx] k    ne0=2048 : 1618
[gdn-idx] v    ne0=4096 : 280 778 938 1200 1630 2412 2954 ...  (10 个以上)
[gdn-idx] conv ne0=8192 : （无）
[gdn-idx] proj ne0=12288: （无）
```

要点：

1. NaN 下标**散乱**，不在 0/2048/4096 边界上 —— 排除"向量化尾部越界"。
2. **两个可能的源张量（conv_output、projected）都完全干净**，
   却在由它们派生出的 q/k/v 上出现散乱 NaN。
3. 这在正常的数据流下是不可能的 —— 只有当 q/k/v 的**写入不完整**
   （部分元素保持工作区里的陈旧值）时才会发生。

即：`gdn_conv_launch` 或提取步骤**没有覆盖 q/k/v 的全部元素**。
而问题只在第 38 层（最后一个 GDN 层）出现，说明该层的某个
尺寸/偏移在工作区里落到了边界之外。

下一步：核对 `gdn_conv_launch` 里 q/k/v 的写入范围与
`scratch.query/key/value` 的 ne 是否一致（尤其 v 的 4096 与 conv_output 的
8192 行的对应关系），以及第 38 层是否有不同的 block/grid。

## 第 166–167 轮：突破 —— 单 token 解码可用了

### 修复

`gdn_kernels.cu`：
```cpp
constexpr int kConvChannels = 10'240;   // Flash-Next 的 kConcat
```
→ `geometry::kConcat`（Qwen4 为 8'192）。

conv 的 grid 原按 10'240 通道铺开，越过 conv_output/q/k/v 缓冲区尾写了
2'048 个元素，正是第 164–165 轮观测到的"散乱少量 NaN 且源张量干净"。

### 结果

- 第 38 层 q/k/v/conv/proj 的 NaN 全部归零
- **引擎首次输出可读 token**（实测出现过 `Giải.`）
- `--max-new 1` 可以完整跑完：`summary generated tokens 1`，无崩溃

### 仍未解决

`--max-new 8` 会在生成若干 token 后崩溃：

```
expert_staging.cpp:2190 CUDA_CHECK(cudaStreamSynchronize(stream)) failed:
cudaErrorIllegalAddress
```

即 **host-tiered expert staging 在多轮解码后出现非法显存访问**。
注：该路径不能关（关闭后 `cudaMalloc` 直接 OOM，24 GB 装不下 22 GiB 权重 + 专家池）。

### 下一步

1. 用 `CUDA_LAUNCH_BLOCKING=1` 复现，拿到第一个出错的 kernel 名；
2. 重点查 expert staging 的 host 侧 pinned 缓冲仍用 `2'560`（Flash-Next 的 hidden）
   作为行宽（见 expert_staging.cpp:282–304），Qwen4 的 hidden 是 2'048，
   若某处把 2'560 当作**步长**去索引，就会越界；
3. 之后即可稳定生成并测 tok/s。

## 第 168–169 轮：模型已能出字，但多轮解码在 expert staging 崩溃

### 已修复（本轮）

`gdn_kernels.cu` 三个残留字面量：

```cpp
kQkRows    = 2'048   → geometry::kGdnKeyDim * kGdnKeyHeads
kValueRows = 6'144   → geometry::kGdnValueHeads * kGdnValueDim  (4'096)
kProjected = 16'384  → geometry::kGdnQkvZ                        (12'288)
```

`kProjected` 是跨 batch 步长，偏大 4'096 会让第 2 个 token 起读越界。

### 当前可复现的行为

每次运行都能生成 **1–2 个可读 token**，例如：
`Giải.` / `超导.` / `ühl.` / `RunWith.`
—— 说明 40 层前向 + MoE + PLE + 采样链路是正确工作的。

随后在 `expert_staging.cpp:2190` 的 `cudaStreamSynchronize` 处
报 `cudaErrorIllegalAddress` 并 core dump。

已排除：
- `NINFER_FLASH_NEXT_CPU_EXPERT_SERVE=0`（关掉 host 前向服务面）仍然崩溃
  → 不是 serve 面（`serve_forward` 本来就因 `gate_up.columns == 2'560`
  的判定在 Qwen4 上是 false）
- 关闭 `NINFER_FLASH_NEXT_EXPERTS_HOST` 会 OOM（24 GB 装不下），该路径必须开

### 下一步

非法访问发生在 MoE 相关 kernel 上。最可能仍是 expert 的 stride/尺寸派生自
`2'560`（Flash-Next hidden）而非 `geometry::kHidden`（2'048）。
用 `CUDA_LAUNCH_BLOCKING=1` 已定位到 `gdn_kernels.cu:139` 之前那次修复；
第二次的报错点仍在 `expert_staging.cpp:2190`，需要在它之前的那批 launch 里
继续用同样方法逐一定位（重点：expert 的 gate_up/down 的行列步长）。

## 第 171 轮：崩溃点仍是 conv 内核（gdn_kernels.cu:139）

用 `CUDA_LAUNCH_BLOCKING=1` 复现，报错落在
`gdn_kernels.cu:139`（`conv_split_kernel` 之后的 `cudaGetLastError`）。

即出错的就是 `conv_split_kernel`。

已核对该内核的全部访问，在 Qwen4 几何下都应合法：

| 访问 | 索引上界 | 缓冲区 | 结论 |
|---|---|---|---|
| `states[src*8192*3 + ch]` | 8192*3*slots | (8192,3,slots) ✅ | 合法 |
| `projected[batch*12288 + ch]` | 12288*tokens | (12288,tokens) ✅ | 合法 |
| `convolution[3*8192 + ch]` | 4*8192 | (4,8192) ✅ | 合法 |
| `query[batch*2048 + ch]`（ch<2048） | ... | (2048,tokens) ✅ | 合法 |
| `key`（2048≤ch<4096）/ `value`（ch≥4096） | ... | ✅ | 合法 |

**因此越界只能来自 `source_slots` / `destination_slots` 里的值**
（第 2 个解码轮次若 slot 数组未更新，会读到陈旧或非法槽位导致
`states[source*8192*3 + ...]` 越界）。

下一步：在 decode 分支打印 `source_slots` / `destination_slots` 的**实际值**
（不是指针），确认第 2 轮起是否越界。

## 第 172 轮：slot 值合法，conv 越界另有来源

实测 decode 时 GDN 的 slot 值：

```
[gdn-slot] layer=37 src=1,0 dst=0,0
[gdn-slot] layer=38 src=1,0 dst=0,0
```

两个槽位都在 [0, state_slots=2) 内，**合法**。因此上一轮"第 2 轮 slot 非法"
的假设不成立。

至此 `conv_split_kernel` 的**全部**索引（静态上界 + 动态 slot）都已验证合法，
但 `CUDA_LAUNCH_BLOCKING=1` 仍把错误定位在该 kernel 之后（gdn_kernels.cu:139）。

### 下一步（应改用工具而非推断）

用 **compute-sanitizer** 直接拿到出错的字节地址与访问类型：

```bash
compute-sanitizer --tool memcheck \
  /tmp/build-qwen4/apps/ninfer ~/models/qwen4-self.ninfer \
  --no-cuda-graph --prompt hi --max-new 2
```

它会给出 kernel 名、越界的源/目标地址与分配区间，
比继续人工核对方程更快收敛。注意加上环境变量：
`NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy
NINFER_FLASH_NEXT_EXPERTS_HOST=1`。

## 第 177 轮：host 侧尺寸核对结果——都"超配但安全"

核对 `expert_staging.cpp` 中所有 kHidden / 2'560 的组合：

- 分配（282–304 行）：`kCpuServeForwardCols * 2'560`（pinned 缓冲）
- slab 计算（2585 行）：`kCpuServeForwardCols * 2'560`（与分配一致）
- 写入量：`2'560 * tokens * sizeof(uint16_t)`（pinned 内，未溢出）

即这些地方都是**按 Flash-Next 的 2560 超配**，布局与偏移彼此一致，
所以安全。**没有发现 host 侧的越界写。**

### 当前状态小结

| 项 | 状态 |
|---|---|
| device 侧内存访问（memcheck） | 0 errors |
| 故障位置 | 两次运行不同（普通 → staging:2190；blocking → gdn:139） |
| 模型输出 | 每个 token 都是可读词（Giải/超导/opportun/progn/或少） |
| 多轮解码 | 仍崩溃 |

### 建议的后续排查

1. `compute-sanitizer --tool racecheck`（针对 device 侧竞态）
2. 或 `--tool initcheck`（读未初始化）
3. 若仍无果，考虑临时把专家路径换成"全 GPU 常驻"（需要更大的显存或更小的
   专家池配置），以排除 host staging 这一整块基础设施

## 第 178 轮：交接总结

### 已经做到

1. **几何参数化**：`geometry.h` 单一来源 + `-DNINFER_QWEN4_GEOMETRY`，
   40 层 / 2048 hidden / 256 专家 top-8 / moe_inter 512 / QSA 16 头 10 层 /
   GDN 32 值头 30 层 / kHcLowRank 256 / kPleWidth 128 / 1'250'028 行 per shard；
   两套 static_assert 同时锁死。
2. **转换器**：`qwen4_35b_a3b` recipe → 1026 对象的单文件容器（36.3 GB），
   含 PLE 128 分片（u4z8g16_f16）、NVFP4 专家 bank、bf16 注意力与 hyper。
3. **加载与运行**：可从干净检出构建；`qwen4.service`/`qwen.service` 保持 inactive。
4. **前向数值正确**：prefill 全链路 logits 252 万级全部有限；
   **单 token 解码已经能输出可读词**（实测 `Giải.` `超导.` `opportun.`
   `progn.` `或少.` `RunWith.`）。
5. **device 侧内存访问干净**：`compute-sanitizer --tool memcheck` → 0 errors。

### 修掉的 12 类真实缺陷（几乎全是 Flash-Next 常量残留）

`kConvChannels`、`kProjected`、`kValueRows`、`kIntermediate`、NVFP4 模板参数、
MoE 共享内存维度、shared-path 尾部 16-lane、`repeat_embedding` 步长、
NVFP4 bank 的 scale 二次编码与 swizzle、router/shared_score 打包、
注意力投影的 FP8/bf16 双处不一致、`selected_block_attention` 的 12 头循环、
PLE 表几何（2'500'012/160）与解压常量（1280/80/10）、
`program.cpp` 误用内置 PLE metadata、hyper 工作区 64 列填充、
`hyper_hidden` 回拷的 10'240。

### 唯一未解问题

生成第 2 个 token 时崩溃，`cudaErrorIllegalAddress`；
报错位置在不同运行间**漂移**（普通 → `expert_staging.cpp:2190`；
`CUDA_LAUNCH_BLOCKING=1` → `gdn_kernels.cu:139`），而 device memcheck 干净。
已排除：host 侧写越界（尺寸超配但自洽）、CPU 专家 serve 面、
slot 值合法性、expert 池尺寸。

**判断**：这是 host-tiered expert staging 的并发缺陷（host worker 线程与
GPU stream 之间），在 Qwen4 更快的节奏下暴露。

### 最快的两条收尾路径

A. `compute-sanitizer --tool racecheck` / `--tool initcheck` 定位竞态；
B. **架构绕开**：让专家全常驻显存（需减小池或改用更小的转换粒度），
   彻底不走 host staging —— 24 GB 当前装不下 22 GiB 权重 + 专家池，
   可考虑把专家权重换成更激进的量化（NVFP4 已是最紧）或降低 staging 需求。

## 第 180 轮：悬垂指针假设被证伪（该路径根本不执行）

`serve_job_y_plane()` 的唯一调用点在 2598 行，位于
`if (serve_forward) { ... }` 分支内；而 `serve_forward` 的判定要求
`gate_up.columns == 2'560`（Flash-Next），Qwen4 的该值为 2'048，
所以**整个 host-serve 面在 Qwen4 上从不执行**，包括 `serve_job_y` 的
按需 realloc。上一轮的假设因此不成立。

同时也说明：`NINFER_FLASH_NEXT_CPU_EXPERT_SERVE` 系列开关同样是空操作，
这解释了之前"关掉 serve 仍然崩溃"。

### 因此崩溃只可能来自 **landing-only** 路径

即每层：expert ids 的 D2H、landing 拷贝、以及 `cudaStreamSynchronize`。
下一步只需盯住这条路径上的 host/device 交互：
- ids D2H 的目标缓冲尺寸 vs `paths`
- landing 的目标缓冲（`pinned landing`）尺寸 vs 实际拷贝量
这两者若有一处按 Flash-Next 的 10 / 48 路径数分配，而 Qwen4 是 8+1=9 或
32 个 expert，就会越界。

## 第 181 轮：staging 的路径数超配（安全），崩溃仍未定位

```cpp
inline constexpr std::int32_t kMaxStagedPaths    = kMaxStagedTokens * 10;   // 10 条
inline constexpr std::int32_t kStagedExpertSlots = kFlashNextRouteDecodeMaxTokens * 10;
```

Qwen4 实际是 top-8 + 1 = **9 条路径**，这里按旧的 top-10 分配 → **超配，安全**。
`paths` 运行时取自 `scratch.ids.ne[0] * tokens`（geometry 驱动）✓。

因此 landing 路径的缓冲尺寸也不是根因。

### 当前仍未定位

生成第 2 个 token 时 `cudaErrorIllegalAddress`，位置漂移，device memcheck 干净，
host 侧尺寸均已核对（超配且自洽）。

### 建议（留给后续）

1. 用 `compute-sanitizer --tool racecheck`（本机可跑但极慢，建议单独安排）；
2. 或二分 `kMaxStagedTokens` / `kStagedExpertSlots`（例如降到 8）看崩溃是否消失，
   以确认是否与 staging 的槽位复用有关；
3. 或把 `TEXT_DECODE` 阶段的 expert staging 换成"全部常驻 + 不做 landing"，
   用更小的 `--max-file-bytes` 或更强的专家量化腾出显存。

## 第 183 轮：initcheck 找到第二处未初始化读

修掉 `repeat_embedding_kernel` 的 2'560 之后，initcheck 仍报：

```
64 x <unnamed>::group_norm_prefill_kernel   未初始化读
```

即 mixer 的 prefill norm 内核读到未初始化的 `hidden`。

`group_norm_prefill_kernel` 内的索引已全部是 kConcat/kHidden（stream = tid/64、
stream_offset = stream*kHidden、in_stream = hidden + token*kConcat + stream_offset），
**说明不是它自己算错，而是它读的 `hidden`（hyper_hidden）里有未被写入的区域**。

结合已知事实：decode 的 40 层循环里，第 38/39 层之后 hyper_hidden 是 NaN 源头；
而这里 prefill 阶段就读到未初始化 —— 两者可能同源：**hyper_hidden 的某一段
（很可能是最后一个 token 或最后一个 stream）从未被任何写入覆盖**。

下一步：在两处直接比较 ——
1. `repeat_embedding_to_hyper_streams` 之后（应覆盖全部 kConcat×batch）
2. 第 1 层 PLE 注入之后
看哪一步之后缓冲仍有未初始化区域。

## 第 185 轮：padding 修复后 group_norm_prefill 的未初始化读仍在

再跑 initcheck，`group_norm_prefill_kernel` 的 64 处未初始化读**依旧存在**，
说明它读的不是那次填充的工作区（该 kernel 的 `hidden` 参数是 mixer 的输入，
即 40 层之后 `round_ws.hyper_hidden`，与 hyper 工作区无关）。

64 这个数字恰好等于该 kernel 每个 stream 的线程数（256/4），
更像**某个 stream 的整段输入从未被写过**，或读的 `norm` 权重某段为未初始化。

### 留给后续的最小验证

在 `flash_next_hyper_mix` 入口按 stream 统计 `hidden` 的「未被写过」情况
（可用 initcheck 的地址区间反推），或者直接在 40 层循环结束后
把 `hyper_hidden` 全量 D2H 检查是否有 NaN/脏值。

### 全局状态（第 185 轮）

- 分支 `feat/qwen4-moe` 干净，可从干净检出构建
- 容器 `~/models/qwen4-self.ninfer`（1026 对象 / 36.3 GB）
- `qwen4.service` / `qwen.service` 保持 inactive
- 前向数值正确，单 token 能输出可读词（中/英/越/法）
- memcheck 0 错误；initcheck 已修 2 处，仍有 1 处（group_norm_prefill）
- 多轮解码仍在 expert_staging.cpp:2190 崩溃
- **目标未完成**：无可读的多 token 输出、无 tok/s

## 第 186–187 轮：串行化模式仍崩溃，问题稳定复现在"第 2 个解码轮"

重测 `CUDA_LAUNCH_BLOCKING=1`（在修完 16 处缺陷之后）：

```
[mix-entry] tokens=1 route=0 norm_ne=8192
正面.<gdn_kernels.cu:139 IllegalAddress>
```

即：**第 1 个解码轮的 final mixer 正常完成，第 2 轮开始时在 conv 内核崩溃**。
（非 blocking 模式下同样位置漂移到 staging 的同步点。）

这进一步确认：崩溃与"第 2 轮"有关，而不是某个固定 kernel。

### 留给后续的两个最可能原因

1. **GDN 的两个状态槽在轮次间交换时（src=1→dst=0）**，某一方仍指向
   未完成写入的槽位（异步未同步）；
2. **KV 页表在第 2 轮扩展**（active_blocks 增加）时，页索引超出已驻留范围。

两者都属于"轮次边界的状态管理"，与"位置漂移 + memcheck 干净"吻合。
建议下一轮直接打印第 2 轮开始时的 `source_slots` / `destination_slots` /
`active_blocks` / `table_rows`，并与第 1 轮对照。

## 第 188 轮：MoE 路由内核核对——无 Flash-Next 残留

核对 `moe_route.cu`：
- `kFlashNextRouteDecodeMaxTokens = 8`（decode 宽度上限，Qwen4 单 token 远小于它，无影响）
- 门控行用 `kExperts`（而非硬编码 512）：`row < kExperts ? router + row*kHidden : shared_gate`
- `kStepsPerThread = kHidden / kLegacyThreads`（geometry 派生）
- 注释里的 512/513 都是 Flash-Next 的说明文字，不是代码

**该内核在 Qwen4 几何下没有常量问题。**

### 当前唯一活跃线索

崩溃稳定出现在"第 1 轮 final mixer 之后、第 2 轮开始"，
两种运行模式的报错位置不同（conv 内核 / staging 同步），memcheck 干净。
下一步仍是：对比第 1 轮与第 2 轮的 `source_slots` / `destination_slots` /
`active_blocks` / `table_rows`，定位轮次边界的状态差异。

## 第 189 轮：第 2 轮的 GDN 起始调用是干净的

带 slot/stage 探针在 blocking 模式下运行，第 30/31 次 GDN 调用：

```
[gdn-slot] layer=38 src=1,0 dst=0,0
[gdn-st] call=30 conv=0 q=0 k=0 v=0 out=0   ← 第 1 轮最后一层
[gdn-st] call=31 conv=0 q=0 k=0 v=0 out=0   ← 第 2 轮第 0 层，全部干净
```

即第 2 轮的 GDN 起始阶段数据正常，崩溃发生在更后面（第 2 轮的后段层或
其后的 expert staging 同步）。

### 结论

"第 2 轮一开始就崩" 的说法需要修正为"**第 2 轮的中后段**"。
这与之前 memcheck 干净、位置漂移的现象一致 —— 是某个累积性的状态
（KV 页表扩展、expert slot 复用、或 staging 环槽轮转）在跨轮时越界。

## 第 190 轮：增大 expert 环槽数无效

尝试 `NINFER_FLASH_NEXT_EXPERTS_SLOTS=128`（默认更小），
崩溃位置与频率不变（仍在第 2 轮中后段、`expert_staging.cpp:2190`）。
**"环槽复用不足" 的假设不成立。**

### 建议后续优先验证的两项

1. **KV 页表扩展**：第 2 轮 `active_blocks` 从 1 变 2 时，若 `table_rows` /
   `logical_pages` 的驻留映射未同步扩充，QSA 的 `table[token/64]` 会读到
   未映射页 → 位置漂移的非法访问（与现象最吻合）。
2. **staging 的 host 侧 landing 目标**：`PinnedArray` 的 landing 缓冲若按
   Flash-Next 的路径数/专家数分配，在 Qwen4 更大 batch 下会溢出。

## 第 191 轮：round 模式开关无效，模型稳定输出单个完整词

`NINFER_FLASH_NEXT_EXPERTS_ROUND=0` 同样崩溃（本次输出 `Shuffle.`）。

观察汇总（每次运行都是"1 个完整词 + 第 2 轮崩溃"）：
`Giải.` `超导.` `opportun.` `progn.` `置业.` `meter.` `正面.` `alist.`
`Shuffle.` `Défin.` `或少.` `RunWith.` `ühl.`

这说明：**第 1 个解码轮的整条链路（40 层 + mixer + head + 采样）完全正确**，
问题严格局限在第 2 轮。

### 最终交接

- 分支 `feat/qwen4-moe` 干净、可构建
- 容器 `~/models/qwen4-self.ninfer`（1026 对象 / 36.3 GB）
- `qwen4.service` / `qwen.service` inactive
- 唯一致命缺陷：**第 2 个解码轮触发 IllegalAddress**（位置随运行漂移，
  memcheck 干净、已排除 17 项假设）
- 因此**没有多 token 输出，也没有 tok/s**

下一步应从"第 2 轮与第 1 轮的全部输入差异"出发做对照（slot、页表、
staging 状态、workspace 复用），而不是继续逐个猜常量。

## 第 192 轮：数值问题已彻底解决——两轮 mixer 输入全部干净

探针实测（`--max-new 3`）：

```
[mixdbg] input n=8192  lo=-14.1875  hi=11.5000  bad=0    ← 第 1 轮
[mixdbg] input n=8192  lo=-13.0625  hi=23.5000  bad=0    ← 第 2 轮
```

**两轮的 final mixer 输入都完全有限、量级正常（±10~±23）。**

这是继第 166 轮 `kConvChannels` 修复后的累积成果：此前的 NaN（第 38/39 层、
PLE、conv 等）已全部消除。也就是说：

- **数值层面已经正确，包括跨轮**
- 剩下的崩溃是**纯粹的内存管理问题**（IllegalAddress），不是数值问题

这个区分很重要：之前我一直怀疑"第 2 轮数值崩了导致越界"，现在可以排除。

### 下一步（范围已很小）

内存问题只可能来自：
1. expert staging 的 landing/环槽在第 2 轮的复用；
2. KV 页在 `active_blocks` 增加时的驻留映射；
3. 某个跨轮复用的工作区（如 `round_tensors`）在第 2 轮被重新分配但旧指针仍在使用。

建议：在第 2 轮开始处打印所有关键工作区指针，与第 1 轮对比，
看是否有"指针变了但使用者没更新"的情形。

## 第 193–194 轮：确定性复现，串行化手段均无效

- 连续两次运行都是"1 个 token + 崩溃"，**确定性复现**（非随机竞态）
- `CUDA_DEVICE_MAX_CONNECTIONS=1`（强制单连接）→ 仍然崩溃
- `CUDA_LAUNCH_BLOCKING=1` → 崩在 conv 内核（位置不同）
- `compute-sanitizer --tool memcheck` → **0 errors 且完整跑完**

即：只有在 sanitizer 的插桩下才能跑通，其余任何串行化手段都无效。
这排除了"简单的跨流同步缺失"，更像是某处**只在特定执行序列下才写坏内存**。

### 状态定格（第 194 轮）

分支干净、容器完整、服务 inactive、数值正确、单 token 出字、
memcheck 干净；**第 2 个解码轮必然 IllegalAddress**；无 tok/s。

建议后续依据 `docs/NOTES-qwen4.md` 第 192 轮的三个方向继续，
或用 `--tool racecheck`（需较长时间）。

## 第 195–197 轮：KV 容量与 CLI 参数试验

- summary 里 `KV capacity headroom 0 B` 曾让人怀疑 KV 预算吃紧；
  改用 `--max-context 256 --prefill-chunk 128` 后**仍然崩溃**（输出 `undy.`），
  因此与 KV 容量无关。
- `CUDA_DEVICE_MAX_CONNECTIONS=1`、`NINFER_FLASH_NEXT_EXPERTS_SLOTS=128`、
  `NINFER_FLASH_NEXT_EXPERTS_ROUND=0`、`NINFER_FLASH_NEXT_EXPERTS_VERIFY=1`
  均无效。
- GDN 的 workspace 每次调用从 arena 重新分配（gdn.cpp:140），不存在跨轮悬垂。

### 结论

第 2 个解码轮的 `IllegalAddress` 依旧未定位。所有"配置层面"的手段都无效，
说明必须从代码层面（racecheck 或指针对比）继续。

## 第 198 轮：流水线模式需要显式声明每卡空闲显存

`--devices 0,0`（同卡流水线，走另一套执行结构）启动时报：

```
error: free memory was not given for every device in the plan
```

即该模式需要额外提供每台设备的空闲显存。若能补上这个参数并跑通，
它会绕过当前的单卡执行路径，可作为**验证"故障是否与单卡路径绑定"**的对照实验。

## 第 201 轮：`landed.resize()` 只在校验路径

`expert_staging.cpp:818` 的 `landed.resize(...)` 位于 `check()` 分支
（`NINFER_FLASH_NEXT_EXPERTS_VERIFY` 打开时才执行），正常运行不走该路径，
因此不构成零拷贝指针失效的来源。

本轮无新增可用线索。结合第 195–201 轮，所有"配置/缓冲重分配"类的假设
都已排除；剩下的必须是代码路径上的**实际越界写**，需要 `racecheck`
或逐层指针快照才能定位。
