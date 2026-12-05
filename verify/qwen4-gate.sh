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
BIN=/tmp/build-qwen4/apps/ninfer
MODEL="$HOME/models/qwen4-self.ninfer"
PROMPT="What is the capital of France? Answer with one word."

export PATH="$HOME/miniforge3/envs/cuda13/bin:$PATH"
export NINFER_FLASH_NEXT_DISABLE_MTP=1 NINFER_LINEAR_ROUTES=legacy NINFER_FLASH_NEXT_EXPERTS_HOST=1

gen() {  # $1=prompt $2=max-new
    timeout 900 "$BIN" "$MODEL" --no-cuda-graph --prompt "$1" --max-new "$2" \
        --greedy --no-thinking 2>/dev/null
}

echo "== 门 1: 确定性 (runs=$RUNS, max-new=$MAXNEW) =="
fingerprints=()
for i in $(seq 1 "$RUNS"); do
    out="$(NINFER_DEBUG_SAMPLE=1 timeout 900 "$BIN" "$MODEL" --no-cuda-graph \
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
check() {  # $1=prompt $2=期望子串
    local got expect="$2"
    got="$(gen "$1" 24 | tr -d '\n')"
    if grep -qF -- "$expect" <<<"$got"; then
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
t1=$( { /usr/bin/time -f "%e" "$BIN" "$MODEL" --no-cuda-graph --prompt "Write a long essay about Rome." --max-new 8 --greedy --no-thinking >/dev/null; } 2>&1 | tail -1 )
t2=$( { /usr/bin/time -f "%e" "$BIN" "$MODEL" --no-cuda-graph --prompt "Write a long essay about Rome." --max-new 72 --greedy --no-thinking >/dev/null; } 2>&1 | tail -1 )
python3 - "$t1" "$t2" <<'PY'
import sys
t1, t2 = float(sys.argv[1]), float(sys.argv[2])
rate = 1.0 / ((t2 - t1) / 64.0)
print(f"  max-new 8: {t1:.2f}s   max-new 72: {t2:.2f}s   解码约 {rate:.1f} tok/s")
PY

exit $(( det | qual ))
