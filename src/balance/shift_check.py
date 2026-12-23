"""How far judgments move toward the English side when only the prompt's language changes
(Appendix J.4).

For each condition of the balancing run (runs/balance), this measures the change in the rate of
selecting the English side when the prompt moves from the target language to English. It is an
auxiliary analysis that reads the accuracy differences of balance_analyze.py as one movement.

Why selection rate, not accuracy
  In condition B the English side is correct and in condition C it is wrong, so one movement
  toward English appears as a rise in accuracy on B and a fall on C. In selection rate it is
  one shift.

What it checks
  If the shift is one movement, it has the same sign in every condition.
  Condition S has both responses in the target language, so only the prompt differs and no
  response contains English. A shift there would be an effect of the prompt's language by
  itself. No shift means the prompt's language acts only by changing which response agrees
  with the input.

Footing
  Both-orders only (an order-dependent pair counts 0.5), the footing on which the balanced
  score is defined. On the order-consistent footing denominators differ by arm.

Filter
  The final contamination filter of the main experiment and item 273. Flags are looked up with
  flagutil.load_flags on a copy whose id is <lang>_<item>_A, since arm names in the key would
  silently disable the filter.

Intervals
  Item-clustered bootstrap, 10,000 resamples, seed 20261010. The four shifts are computed on
  the same draw.

Usage: python src/balance/shift_check.py   (needs runs/balance and runs/pair_flags_final.json)
"""
import json, sys, collections, os
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flagutil

D = "runs/balance"
SEED = 20261010
NB = 10000
JUDGES = ["qwen2.5-32b", "qwen2.5-14b", "gemma3-27b", "llama3.3-70b-fp8"]
FLAGS = "runs/pair_flags_final.json"

def as_a(r): return dict(r, id=f"{r['lang']}_{flagutil.item_id_of(r)}_A")
def both(r):
    vs = [r.get("vote_te"), r.get("vote_et")]
    return vs.count("english") / 2 if all(v in ("english", "target") for v in vs) else None

print("Change in the rate of selecting the English side when the prompt moves to English")
print("(selection rate, not accuracy; one movement has the same sign in every condition)\n")
print(f"  {'judge':18s} " + "".join(f"{c:>26s}" for c in ("A", "B", "C", "S")))
for j in JUDGES:
    p = f"{D}/audit_{j}.jsonl"
    if not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p)]
    ex, rate = flagutil.load_flags(FLAGS, [as_a(r) for r in rows])
    rows = [r for r in rows
            if flagutil.item_id_of(r) not in flagutil.EXCLUDE_ITEMS
            and not flagutil.is_excluded(as_a(r), ex)]
    g = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    for r in rows:
        v = both(r)
        if v is None: continue
        g[flagutil.item_id_of(r)][r["condition"]][0] += v
        g[flagutil.item_id_of(r)][r["condition"]][1] += 1
    items = sorted(g)
    def rate_of(sel, arm):
        n = sum(g[i][arm][0] for i in sel); d = sum(g[i][arm][1] for i in sel)
        return n / d if d else np.nan
    def shifts(sel):
        return [rate_of(sel, f"{c}_e") - rate_of(sel, f"{c}_t") for c in "ABCS"]
    pt = shifts(items)
    rng = np.random.default_rng(SEED)
    bs = np.array([shifts([items[k] for k in rng.integers(0, len(items), len(items))])
                   for _ in range(NB)])
    out = []
    for k in range(4):
        lo, hi = np.nanpercentile(bs[:, k], [2.5, 97.5])
        out.append(f"{pt[k]:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print(f"  {j:18s} " + "".join(f"{s:>26s}" for s in out))
