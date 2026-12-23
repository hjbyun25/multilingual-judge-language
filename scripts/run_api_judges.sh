#!/usr/bin/env bash
# Judge a pair file through a hosted OpenAI-compatible endpoint.
#
#   export DEEPINFRA_API_KEY=...                 # read from the environment, never stored
#   ./run_api_judges.sh PAIRS OUTDIR MODEL ALIAS [extra args for api_judge.py]
#
# Always pilot before a full run. Model families differ in what they need to emit a
# single letter: some want a larger token budget, some want an assistant prefill, and
# one of them will spend the whole budget on reasoning and return nothing. A setting
# that worked for one judge is not evidence about another.
#
# The pilot below samples evenly across languages and conditions, reports the validity
# rate and the measured unit price, and refuses to continue below MIN_VALID.
set -euo pipefail

: "${DEEPINFRA_API_KEY:?export the API key; it is read from the environment only}"
MIN_VALID="${MIN_VALID:-0.95}"
PILOT_N="${PILOT_N:-100}"
PILOT_COST="${PILOT_COST:-0.50}"
MAX_COST="${MAX_COST:-5.00}"
WORKERS="${WORKERS:-8}"
PY="${PYTHON:-python3}"

[ $# -ge 4 ] || { sed -n '2,15p' "$0"; exit 1; }
PAIRS=$1; OUTDIR=$2; MODEL=$3; ALIAS=$4; shift 4
mkdir -p "$OUTDIR/pilot"

"$PY" - "$PAIRS" "$PILOT_N" "$OUTDIR/pilot/pairs.jsonl" <<'PYEOF'
import json, random, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
n = int(sys.argv[2])
by = defaultdict(list)
for r in rows:
    by[(r.get("lang"), r.get("condition"))].append(r)
rng = random.Random(0)
for v in by.values():
    rng.shuffle(v)
keys, out, i = sorted(by), [], 0
while len(out) < n and any(by[k] for k in keys):
    k = keys[i % len(keys)]
    if by[k]:
        out.append(by[k].pop())
    i += 1
with open(sys.argv[3], "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[pilot] sampled {len(out)} pairs, balanced over language and condition")
PYEOF

echo "[pilot] judging"
"$PY" ../src/api_judge.py --model "$MODEL" --alias "${ALIAS}-pilot" \
  --pairs "$OUTDIR/pilot/pairs.jsonl" --outdir "$OUTDIR/pilot" \
  --max-cost "$PILOT_COST" --workers "$WORKERS" "$@"

"$PY" - "$OUTDIR/pilot" "$ALIAS" "$MIN_VALID" <<'PYEOF'
import glob, json, sys
d, alias, floor = sys.argv[1], sys.argv[2], float(sys.argv[3])
rows = [json.loads(l) for l in open(f"{d}/audit_{alias}-pilot.jsonl")]
cost = sum(json.load(open(f)).get("spent_usd", 0.0)
           for f in glob.glob(f"{d}/cost_{alias}-pilot.json"))
valid = sum(1 for r in rows if r.get("valid"))
rate = valid / len(rows) if rows else 0.0
print(f"[pilot] {len(rows)} pairs  validity {rate:.3f}  cost {cost:.4f}")
print(f"[pilot] unit price {cost / max(len(rows), 1) * 1000:.3f} per 1000 pairs")
if rate < floor:
    sys.exit(f"[abort] validity {rate:.3f} < {floor}. Fix decoding and pilot again.")
print("[pilot] passed")
PYEOF

echo "[full ] judging (cost ceiling ${MAX_COST})"
"$PY" ../src/api_judge.py --model "$MODEL" --alias "$ALIAS" \
  --pairs "$PAIRS" --outdir "$OUTDIR" --max-cost "$MAX_COST" --workers "$WORKERS" "$@"
echo "[done ] $OUTDIR/audit_${ALIAS}.jsonl"
