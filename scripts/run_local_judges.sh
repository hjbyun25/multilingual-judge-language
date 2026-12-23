#!/usr/bin/env bash
# Judge a pair file with local open-weight models through vLLM.
#
#   MODEL_ROOT=/path/to/models GPUS=0,1 ./run_local_judges.sh PAIRS OUTDIR JUDGE [JUDGE ...]
#
# JUDGE is "alias:relative/model/path[:tensor_parallel]" and tensor_parallel
# defaults to the number of visible GPUs. Each judge writes OUTDIR/audit_<alias>.jsonl
# and is skipped if that file already exists, so an interrupted run resumes by
# re-issuing the same command.
#
# Decoding is fixed here on purpose. Every arm of a comparison must share it: a
# difference in max_tokens or in whether an empty reasoning block is appended changes
# the output format enough to move the aggregate. See the note on --no-think below.
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT to the directory holding the checkpoints}"
GPUS="${GPUS:-0}"
MAX_TOKENS="${MAX_TOKENS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
# Appends an empty reasoning block after the prompt. Required for reasoning models,
# and it must match whatever the comparison baseline used: the same prompt with and
# without this tail produced 0.84 and 0.37 truncation rates on the same judge.
NO_THINK="${NO_THINK:-0}"
PY="${PYTHON:-python3}"

[ $# -ge 3 ] || { sed -n '2,12p' "$0"; exit 1; }
PAIRS=$1; OUTDIR=$2; shift 2
mkdir -p "$OUTDIR"
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")

for spec in "$@"; do
  alias=${spec%%:*}; rest=${spec#*:}
  model=${rest%%:*}
  tp=${rest#*:}; [ "$tp" = "$model" ] && tp=$NGPU
  out="$OUTDIR/audit_${alias}.jsonl"
  if [ -s "$out" ]; then
    echo "[skip] $alias already has $(wc -l < "$out") records"
    continue
  fi
  flag=""; [ "$NO_THINK" = "1" ] && flag="--no-think"
  echo "[run ] $alias  (GPU $GPUS, tp=$tp, max_tokens=$MAX_TOKENS${flag:+, $flag})"
  CUDA_VISIBLE_DEVICES="$GPUS" "$PY" ../src/audit_tmpl.py \
    --pairs "$PAIRS" --judge "$MODEL_ROOT/$model" --alias "$alias" --out "$out" \
    --tp "$tp" --max-tokens "$MAX_TOKENS" --max-model-len "$MAX_MODEL_LEN" $flag
  echo "[done] $alias  $(wc -l < "$out") records"
done
