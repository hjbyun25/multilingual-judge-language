#!/usr/bin/env bash
# End-to-end example: build the conditions, filter, judge, analyse.
#
#   MODEL_ROOT=/path/to/models CORPUS=/path/to/m-rewardbench.jsonl ./run_pipeline.sh
#
# This is a worked example, not a driver. Each stage is a separate script so that a
# stage can be re-run without the others; read the header of each for its assumptions.
# Nothing here is parallelised across machines: on one node the judging dominates.
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT}"
CORPUS="${CORPUS:?set CORPUS to the source pair corpus}"
RUNS="${RUNS:-runs}"
GPUS="${GPUS:-0}"
PY="${PYTHON:-python3}"
mkdir -p "$RUNS"

echo "== 1. conditions =="
# Writes the A/B/C/P pair file. Condition S is built separately by the mitigation
# scripts because it needs two target-language responses of differing quality.
"$PY" ../src/gen_conditions.py --corpus "$CORPUS" --out "$RUNS/conditions.jsonl"

echo "== 2. contamination filter =="
# Excludes pairs whose two responses are near-identical, and code pairs whose content
# was altered in translation. The flag file is keyed per condition: read flagutil.py
# before looking anything up in it, because a normalised key silently mis-counts.
"$PY" ../src/refilter.py --pairs "$RUNS/conditions.jsonl" --out "$RUNS/pair_flags.json"

echo "== 3. judging =="
# Add or remove judges here. Every arm of a comparison must share the decoding
# settings; see run_local_judges.sh.
MODEL_ROOT="$MODEL_ROOT" GPUS="$GPUS" ./run_local_judges.sh \
  "$RUNS/conditions.jsonl" "$RUNS/judges" \
  "judge-a:Org/Model-A-Instruct:1" \
  "judge-b:Org/Model-B-Instruct:2"

echo "== 4. interventions (optional) =="
# Instructions: adds four variants of the judging prompt alongside an unchanged base
# arm. The base arm must reproduce the main audit, otherwise the variants are not
# comparable to anything.
"$PY" ../src/prompt_intervene.py build --conditions "$RUNS/conditions.jsonl" \
  --out "$RUNS/intervene_pairs.jsonl"

echo "== 5. analysis =="
# Each analysis script names its pair set, baseline and denominator in its header and
# prints the pair counts it actually used. Check those counts against each other: a
# table that mixes a filtered baseline with an unfiltered arm looks plausible.
"$PY" ../src/score_debias.py --dir "$RUNS/judges" --out "$RUNS/summary.txt"
echo "wrote $RUNS/summary.txt"
