# 硬核数学定论：Qwen4-35B-A3B（本地）vs DeepSeek-V4.1-Flash-a（京东云）

**本文修正了上一份对决报告的结论。上一份说"Qwen4 在难题上赢"，是错的，错在测试本身。**

## 1. 上一份为什么错（两个测试缺陷，都是我这边的）

### 缺陷 A：判分器太弱，把格式差异当成答错

第一版判分是"抽 `\boxed{}` 后做字符串相等"。MATH 的答案天然带格式差异，于是把**正确答案**
判成错：

| 模型答 | 标准答案 | 旧判分 | 实际 |
|---|---|---|---|
| `x=5` | `5` | ❌ | ✅ |
| `72^\circ` | `72` | ❌ | ✅ |
| `12\text{ cm}` | `12` | ❌ | ✅ |
| `11\sqrt{2}` | `11\sqrt2` | ❌ | ✅ |
| `1-\sqrt{19},\ 1+\sqrt{19}` | `1 \pm \sqrt{19}` | ❌ | ✅ |
| `\frac{3\sqrt3}{4}` | `\frac{3\sqrt{3}}{4}` | ❌ | ✅ |

改用 **sympy 等价判定**（LaTeX 归一化 → `\frac`/`\sqrt`/`\pi` 转换 → 去单位/度数/`x=` →
`\pm` 展开 → 多重集比较 → `simplify(P-G)==0` 或数值比较）后，两家 MATH-500 都显著上升。

### 缺陷 B：给 DeepSeek 的 token 预算太小，把它"思考太久"截断了

DeepSeek 是重思考模型，单题可以想 2 万 token。我第一版统一给 **8192**，结果：

- **15 条 AIME 全部 `finish_reason=length`**（占 AIME 的 25%），被计为答错；
- 给到 **24576** 重跑这 15 条 → **14 条答对**（只有 1 条仍超限）。

这一条影响最大：它单独就把 DeepSeek 的 AIME 从 73.3% 拉到 **96.7%**。

## 2. 修正后的最终结果

数据：**AIME 2024 + AIME 2025（60 题）** + **MATH-500 前 100 题**，共 160 题；
答案经三重交叉校验（AIME 与 HuggingFaceH4 / MathArena / opencompass 对齐，MATH 用
MATH-500 的显式 answer 列验证 500/500 逐字符一致）。
两边都开思考、温度 0、要求最后一行 `\boxed{答案}`；DeepSeek 的截断条目用 24576 预算重跑。

| | AIME 24+25 (60) | MATH-500 (100) | **合计 (160)** |
|---|---:|---:|---:|
| **Qwen4-35B-A3B（本地 4090，4.55 bpw）** | 48/60 = 80.0% | 89/100 = 89.0% | **137/160 = 85.6%** |
| **DeepSeek-V4.1-Flash-a（京东云）** | **58/60 = 96.7%** | **91/100 = 91.0%** | **149/160 = 93.1%** |
| 差距 | −16.7 pp | −2.0 pp | **−7.5 pp** |

**结论：在真正难的数学上，云端 DeepSeek-V4.1-Flash 明显更强，尤其 AIME 这种竞赛级题目
（96.7% vs 80.0%）。** 用户此前的直觉是对的，我上一份报告的结论不成立。

## 3. 但代价是真实的（这才是完整结论）

| | Qwen4（本地） | DeepSeek（云） |
|---|---:|---:|
| 每题墙钟 | **8.5 s** | 17.8 s（含重跑） |
| 每题生成 token | 1,835 | ~2,900 |
| 单题最长思考 | ~6.2k token | **24.6k token（仍有 1 题超限）** |
| 首包延迟 | ~0.1 s | 0.57 s（网络 RTT） |
| 成本 | 0（自有硬件） | 按 token 计费 |
| 上下文 | 1,048,379 实测 | 未公开 |
| 数据 | 不出网 | 全部出网 |

**也就是说：Qwen4 用 1/2 的时间、1/3 的上下文开销、零成本，拿到 85.6% 对 93.1%。**
在"本地 24 GB 卡 + 4.55 bpw 量化"这个约束下，这是一个可以接受的位置差异；
但**不能说我们赢了**。

## 4. 教训（写给下一个做评测的人）

1. **数学评测必须用 sympy/等价判定**，字符串相等会把大量正确答案判错；
2. **必须看 `finish_reason`**：截断的条目要单独统计并用更大预算重跑，否则等于在测
   "谁的思考更短"而不是"谁更聪明"；
3. 我上一份报告在样本 160 题、判分器有缺陷、对方被截断 25% 的情况下给出了"我们赢"的
   结论——**这就是不该做的**。修正后结论反转，说明测试缺陷的代价远大于样本量的代价。

## 5. 复现

```sh
# 数据（hf-mirror 或 gh-proxy 都能取；本机 hf-mirror 直连可用）
/tmp/bench/hard_math/{aime_2024,aime_2025,math_500}.jsonl

# 跑分（160 题 = AIME 60 + MATH-500 前 100）
python3 /tmp/bench/hardmath.py --url http://127.0.0.1:8085/v1/chat/completions \
        --model qwen4-35b-a3b --think on --maxnew 8192 --n 160 --tag qwen4
python3 /tmp/bench/hardmath.py --url https://modelservice.jdcloud.com/v1/chat/completions \
        --model DeepSeek-V4.1-Flash-a --keyfile /tmp/jd_key --think on --maxnew 8192 --n 160 --tag jd

# 强判分（sympy）与截断重跑
/tmp/conv-venv/bin/python /tmp/bench/regrade_math.py
/tmp/conv-venv/bin/python /tmp/bench/retry_trunc.py --maxnew 24576
```

原始逐题记录：`/tmp/bench/{hardmath_qwen4,hardmath_jd,regraded_qwen4,regraded_jd,retry_jd_retry}.json`。
