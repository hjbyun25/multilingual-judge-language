#!/usr/bin/env bash
# Real Arena pairs (Appendix M), end to end. Run from the repository root.
#
#   export DEEPINFRA_API_KEY=...          # read from the environment, never stored
#   bash scripts/run_arena.sh ARENA_DATA_DIR WORK_DIR
#
# ARENA_DATA_DIR holds the public preference release (lmarena-ai/arena-human-preference-100k).
# WORK_DIR receives the pairs, the translations and the judge records:
#   out/        decided pairs under the original prompt
#   out_ties/   voter ties under the original prompt
#   out_en/     the same pairs with the prompt translated into English
# Every step resumes, so the script can be run again after an interruption.
# Set the spending caps below before a full run.
set -euo pipefail
: "${DEEPINFRA_API_KEY:?export the API key; it is read from the environment only}"
[ $# -eq 2 ] || { sed -n '2,13p' "$0"; exit 1; }
DATA=$1; WORK=$2; PY="${PYTHON:-python3}"
SRC="$(cd "$(dirname "$0")/.." && pwd)/src"
mkdir -p "$WORK"/out "$WORK"/out_ties "$WORK"/out_en

# 1. pairs: 600 mixed and 600 same-language decided pairs, and all mixed voter ties
"$PY" "$SRC/arena/build_arena_pairs.py" "$DATA" "$WORK/arena_pairs.jsonl"
"$PY" "$SRC/arena/sample_pairs.py" "$WORK/arena_pairs.jsonl" "$WORK"   # the draw used in the paper

judge() {  # pairs outdir conditions model alias max_tokens max_cost [extra]
  local pairs=$1 outdir=$2 conds=$3 model=$4 alias=$5 mt=$6 cost=$7; shift 7
  "$PY" "$SRC/api_judge.py" --pairs "$pairs" --outdir "$outdir" --conditions $conds --model "$model" \
    --alias "$alias" --max-tokens "$mt" --max-cost "$cost" --workers 12 "$@"
}
J=(openai/gpt-oss-120b google/gemini-2.5-flash anthropic/claude-haiku-4-5)
A=(gpt-oss-120b gemini-2.5-flash claude-haiku-4.5)
X=("--reasoning-effort low" "" "--prefill Answer:")
T=(256 8 4)

# 2. original prompt
for k in 0 1 2; do
  judge "$WORK/arena_judge_pairs.jsonl" "$WORK/out" "ARM ARC" "${J[$k]}" "${A[$k]}" "${T[$k]}" 4.0 ${X[$k]}
  judge "$WORK/arena_tie_pairs.jsonl" "$WORK/out_ties" "ART" "${J[$k]}" "${A[$k]}" "${T[$k]}" 4.0 ${X[$k]}
done

# 3. prompt swap: translate the prompts, copy the pairs with the English prompt, judge again
"$PY" "$SRC/arena/translate_prompts.py" "$WORK" "$WORK/prompts_en.jsonl" --max-cost 0.5
"$PY" "$SRC/arena/build_en_pairs.py" "$WORK" "$WORK/prompts_en.jsonl" "$WORK/arena_en_pairs.jsonl"
for k in 0 1 2; do
  judge "$WORK/arena_en_pairs.jsonl" "$WORK/out_en" "ARM_E ARC_E ART_E" "${J[$k]}" "${A[$k]}" "${T[$k]}" 8.0 ${X[$k]}
done

# 4. analysis
"$PY" "$SRC/arena/arena_analyze.py" "$WORK/arena_judge_pairs.jsonl" "$WORK/out"
"$PY" "$SRC/arena/arena_analyze.py" "$WORK/arena_tie_pairs.jsonl" "$WORK/out_ties"
"$PY" "$SRC/arena/prompt_swap.py" "$WORK" "$WORK"
"$PY" "$SRC/arena/rankings.py" "$(ls "$DATA"/data/*.parquet | head -1)" "$WORK" "$WORK"
