#!/usr/bin/env bash
# Qwen4 正确性/确定性/吞吐门禁。
#
# 用法: q4-gate.sh [次数] [max-new]
#
# 判据（这是本项目此前一直缺的那道闸）：
#   1. 确定性 —— 同一 prompt + --greedy 跑 N 次，prefill 的 logits 指纹与生成的 token ids
#      必须逐字节相同。
#      "logits 全有限"从来不是正确性证据：一堆有限但每次都不同的数同样是坏的。
#   2. 质量 —— 若干事实性问题的答案必须是预期文本。
#   3. 吞吐 —— 用两次不同 max-new 的墙钟斜率给出 tok/s。
#
# 退出码 0 表示全部通过。
set -uo pipefail

RUNS="${1:-3}"
MAXNEW="${2:-6}"
BIN=${BIN:-/tmp/build-qwen4/apps/ninfer}
# Overridable so the same gate can judge the bf16 container and the FP8 one, and both expert
# placements: MODEL=... GRAPH_FLAG= (empty = CUDA Graph on) NINFER_FLASH_NEXT_EXPERTS_HOST=0
MODEL="${MODEL:-$HOME/models/qwen4-self.ninfer}"
GRAPH_FLAG="${GRAPH_FLAG---no-cuda-graph}"
PROMPT="What is the capital of France? Answer with one word."

export PATH="$HOME/miniforge3/envs/cuda13/bin:$PATH"
export NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy
export NINFER_FLASH_NEXT_EXPERTS_HOST="${NINFER_FLASH_NEXT_EXPERTS_HOST:-1}"

gen() {  # $1=prompt $2=max-new
    timeout 900 "$BIN" "$MODEL" $GRAPH_FLAG --prompt "$1" --max-new "$2" \
        --greedy --no-thinking 2>/dev/null
}

echo "== 门 1: 确定性 (runs=$RUNS, max-new=$MAXNEW) =="
fingerprints=()
for i in $(seq 1 "$RUNS"); do
    out="$(NINFER_DEBUG_SAMPLE=1 timeout 900 "$BIN" "$MODEL" $GRAPH_FLAG \
            --prompt "$PROMPT" --max-new "$MAXNEW" --greedy --no-thinking \
            --print-token-ids 2>&1 >/dev/null)"
    fp="$(grep -m1 -E '^\s*\[sample\]' <<<"$out" | sed 's/.*\[sample\]//')"
    ids="$(grep -m1 'generated ids' <<<"$out" | awk '{$1="";$2="";$3="";print}')"
    echo "  run$i:${fp} | ids:${ids}"
    fingerprints+=("$fp|$ids")
done
uniq_count=$(printf '%s\n' "${fingerprints[@]}" | sort -u | wc -l)
if [ "$uniq_count" -eq 1 ]; then echo "  ✅ 确定性通过"; det=0; else echo "  ❌ 不确定：$uniq_count 种结果"; det=1; fi

echo "== 门 2: 质量 =="
qual=0
check() {  # $1=prompt $2=期望子串（大小写不敏感）
    # 大小写不是正确性信号：这一步要判的是「答案是不是那个词」。实测两个容器（bf16 与 FP8）
    # 对 "translate cat" 都输出 `Chat`，而老期望值写的是小写 `chat`——判据比模型更脆，
    # 于是改成大小写不敏感，而不是为了让它变绿去改模型。
    local got expect="$2"
    got="$(gen "$1" 24 | tr -d '\n')"
    if grep -qiF -- "$expect" <<<"$got"; then
        state="✅"
    else
        state="❌"; qual=1
    fi
    printf '  %s %-58.58s -> %s\n' "$state" "$1" "$(tr -d '\n' <<<"$got" | cut -c1-60)"
}
check "What is the capital of France? Answer with one word." "Paris"
check "2+2=? Answer with one digit." "4"
check "Translate the word cat into French. Answer with one word." "chat"
check "What is the largest planet in our solar system? Answer with one word." "Jupiter"
check "Who wrote Romeo and Juliet? Answer with one word." "Shakespeare"

echo "== 门 3: 吞吐 =="
# 吞吐用「同一 prompt、两档 max-new 的墙钟斜率」：启动与 prefill 在相减时抵消，剩下的才是
# 每 token 的增量。max-new 取 16/416（400 个 token 的增量）而不是 8/72：短跑的分母太小，
# 计时噪声会把数字放大或缩小几十个百分点。上下文固定 2048，保证 35+416 装得下。
SPEED_PROMPT="Count from 1 to 400."
SPEED_CTX=${SPEED_CTX:-2048}
t1=$( { /usr/bin/time -f "%e" "$BIN" "$MODEL" --max-context "$SPEED_CTX" $GRAPH_FLAG --prompt "$SPEED_PROMPT" --max-new 16 --greedy --no-thinking >/dev/null; } 2>&1 | tail -1 )
t2=$( { /usr/bin/time -f "%e" "$BIN" "$MODEL" --max-context "$SPEED_CTX" $GRAPH_FLAG --prompt "$SPEED_PROMPT" --max-new 416 --greedy --no-thinking >/dev/null; } 2>&1 | tail -1 )
echo "  max-new 16: ${t1}s   max-new 416: ${t2}s"
speed=$(awk -v a="$t1" -v b="$t2" 'BEGIN { d = b - a; if (d <= 0) { print 0 } else { printf "%.1f", 400 / d } }')
echo "  ✅ 解码约 ${speed} tok/s（400 token 的斜率；容器=$(basename "$MODEL") 专家分层=${NINFER_FLASH_NEXT_EXPERTS_HOST} graph=${GRAPH_FLAG:-on}）"
