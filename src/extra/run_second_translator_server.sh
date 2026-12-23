#!/usr/bin/env bash
# Second-translator replication on local GPUs (Appendix G.3): retranslate the fully
# substituted pairs with Llama-3.3-70B-Instruct, then judge them with gemma3-27b and
# qwen2.5-14b under the same protocol as the paper (audit.py, both orders).
#
#   LANGJUDGE_ROOT=/path/to/workdir MODELS=/path/to/checkpoints GPUS=0,1,2,3 \
#     bash src/extra/run_second_translator_server.sh
#
# Needs in LANGJUDGE_ROOT: src/audit.py and runs/cross_pairs_sw10.jsonl (the full-substitution
# pairs built by gen_conditions.py with --swap-ratio 1.0 and the cross arms X0/X1).
set -uo pipefail
cd "${LANGJUDGE_ROOT:-.}" || exit 1
PY=${PY:-python3}
M=${MODELS:?set MODELS to the directory holding the checkpoints}
GPUS=${GPUS:-0,1,2,3}
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
PAIRS=${PAIRS:-runs/cross_pairs_sw10.jsonl}
NEW=runs/cross_pairs_sw10_llama.jsonl
TR=${TR:-$M/Llama-3.3-70B-Instruct}
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
mkdir -p logs runs/judges
[ -s "$PAIRS" ] || { say "missing $PAIRS"; exit 1; }
[ -d "$TR" ] || { say "translator not found: $TR (set TR=...)"; exit 1; }

if [ ! -s "$NEW" ]; then
  say "translation ($TR, GPUs $GPUS, TP=$NG)"
  CUDA_VISIBLE_DEVICES=$GPUS $PY src/extra/second_translator_pairs.py --backend vllm \
      --model "$TR" --tp "$NG" --pairs "$PAIRS" --out "$NEW" > logs/second_translator_translate.log 2>&1 \
    || { say "translation failed"; tail -20 logs/second_translator_translate.log; exit 1; }
  tail -2 logs/second_translator_translate.log
fi

for spec in "gemma3-27b:gemma-3-27b-it:2" "qwen2.5-14b:Qwen2.5-14B-Instruct:1"; do
  IFS=: read -r alias path tp <<<"$spec"
  out="runs/judges_sw10_llama/audit_${alias}_sw10llama.jsonl"
  mkdir -p runs/judges_sw10_llama
  [ -s "$out" ] && { say "[$alias] exists"; continue; }
  G=$(echo "$GPUS" | cut -d, -f1-"$tp")
  say "[$alias] judging (GPU $G, TP=$tp)"
  CUDA_VISIBLE_DEVICES=$G $PY src/audit.py --pairs "$NEW" --judge "$M/$path" \
      --alias "${alias}_sw10llama" --out "$out" --tp "$tp" --max-tokens 8 \
      --max-model-len 8192 > "logs/audit_${alias}_sw10llama.log" 2>&1 \
    && say "[$alias] done" || { say "[$alias] failed"; tail -8 "logs/audit_${alias}_sw10llama.log"; }
done
say "finished. Compare with: python3 src/extra/second_translator_compare.py [--match-ids]"
