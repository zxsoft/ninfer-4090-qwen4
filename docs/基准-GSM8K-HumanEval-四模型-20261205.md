# 标准基准横评：GSM8K + HumanEval（四模型，各 100 题）

同机（RTX 4090 24 GB / i9-13900KF / 125 GB RAM），**一次只跑一个**，同一套题、同一判分器、
同一批数据（`openai/grade-school-math` 的 test.jsonl、`openai/human-eval` 的 HumanEval.jsonl，
经 gh-proxy 取回并校验：GSM8K 1319 行、HumanEval 164 行）。

判分口径（四家完全一致，必须这么看才可比）：

| | 口径 |
|---|---|
| GSM8K | **零样本 + greedy**：题目后接"逐步求解，最后一行写 `#### <数字>`"，取 `####` 后（或最后一个）数字与金标数值比较；前 **100** 题 |
| HumanEval | **greedy**，模型补全函数；把「补全 + 官方 `test` + `check(entry_point)`」拼成程序，**真实执行**，8 秒超时内 exit 0 记为通过；前 **100** 题（HumanEval/0–99） |
| 速度 | 基准运行期间的真实 decode 吞吐（completion tokens / 墙钟），同时反映模型与引擎 |

## 结果

| 模型 | 参数量/形态 | 量化 | 引擎 | GSM8K | HumanEval | 能力均值 | decode tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | MoE 35B（3B 激活） | UD-IQ4_XS 动态 4.55 bpw | strata | **90.0%** | 91.0% | **90.5** | **215.7** |
| **Ternary-Bonsai-2-27B** | dense 27B | **三值 PQ2_0** | ninfer | 65.0% | **94.0%** | 79.5 | 92.3 |
| **Qwen3.8-Flash-Next** | MoE 512x56B | UD-Q4_K_XL | strata | 57.0% | 94.0% | 75.5 | 47.0 |
| **Coder390-27B** | dense 27B coder 微调 | q4_k/q5_k/q6_k 混合 | ninfer | 58.0% | 93.0% | 75.5 | 40.5 |

### 综合分（能力 × 速度，也就是"每秒能拿到多少正确产出"）

| 模型 | 能力均值 | decode | 综合 |
|---|---:|---:|---:|
| **Qwen4-35B-A3B** | 90.5 | 215.7 | **195.2** |
| Ternary-Bonsai-2-27B | 79.5 | 92.3 | 73.4 |
| Flash-Next | 75.5 | 47.0 | 35.5 |
| Coder390-27B | 75.5 | 40.5 | 30.6 |

**Qwen4 的综合分是第二名的 2.7 倍、是 Coder390 的 6.4 倍。**

## 几个反直觉的结论

1. **三值（2-bit）的 Bonsai2 不是最弱的，反而第二**——它 GSM8K 65%，把 512x56B 的
   Flash-Next（57%）和 coder 微调的 Coder390（58%）都压在下面。用户的先验（"它智力最弱"）
   被数据推翻：三值量化损失的是精度，不是推理链；而且它 9.5 GB、92 tok/s，性价比最高。
2. **HumanEval 在这四家身上已经饱和**（91%–94%），**完全区分不出能力**。HumanEval 只有
   164 题且高度见于训练数据，greedy 下几乎都能过。要评代码能力必须换更硬的（MBPP+、
   或给真实仓库的多文件任务）。
3. **Coder390 并没有在 HumanEval 上赢**（93% vs 94%），因为题太容易；它真正的主场
   （长代码、跨文件修改）这套基准根本没考。
4. **速度差距主要来自引擎与显存布局，不只是模型**：Flash-Next 的 71.7 GiB 专家在内存里
   靠缓存换入（命中率 32.5% 时只有 37.7 tok/s），Coder390 走 ninfer（同模型同卡比 strata
   慢一档）；Qwen4 + strata 是唯一"全部专家常驻显存 + 现代内核"的组合。

## 真实性边界（必须一起看）

- **这不是发表口径**：GSM8K 用的是**零样本**而不是标准的 8-shot CoT，数字显著低于论文
  （Qwen4 的 90% 在同口径 8-shot 下通常会更高，别拿这个和公开榜比）；
- HumanEval 是 **greedy 前 100 题**，不是 pass@1 采样 164 题；
- 四家**量化不同**（4.55 bpw / 三值 2-bit / ~4.5 / 混合），不是同精度对比；
- 判分器是"取 `####` 后数字"，模型啰嗦时会误判（少量），失败样例已存进各自 `res_*.json`；
- 没有考：长上下文（另文有 353K/682K/1,048,379 的 needle）、多轮 agent、工具调用。

## 复现

```sh
# 数据（gh-proxy）
curl -o /tmp/bench/gsm8k_test.jsonl https://gh-proxy.com/https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
curl -o /tmp/bench/HumanEval.jsonl.gz https://gh-proxy.com/https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz
gunzip -k /tmp/bench/HumanEval.jsonl.gz && mv /tmp/bench/HumanEval.jsonl.gz /tmp/bench/ 2>/dev/null

# 评测（每个模型一次，服务起在对应端口）
python3 /tmp/bench/eval_bench.py --port 8085 --model qwen4-35b-a3b --n 100 --think off --tag qwen4
```

原始结果（每题对错与预测）在 `/tmp/bench/res_{qwen4,run,bonsai,coder390,flashnext}.json`，
本文档的表格由这些文件汇总而来。
