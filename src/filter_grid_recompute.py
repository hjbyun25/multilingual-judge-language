"""Recompute the exclusion-rate column of the Appendix F threshold grid from raw data.

Why: the two columns of the stored grid (11.6% / 9.6% at >0.95) disagree with the 17.1%
reported in the paper. The verified 17.0% of Sec. 3.2 is the *union* of two rules
(similarity > 0.95, or content changed in a code pair); the stored column appears to count
the similarity branch only. This script reports the union at each threshold. The stored
"codey" flag means "contains code" (3,981), not "content changed" (1,285), so the second
"""
import json, sys
from difflib import SequenceMatcher
sys.path.insert(0, '.')
import stage1

rows = [json.loads(l) for l in open('runs/mrb_conditions.jsonl')]
print(f"pairs {len(rows)}")
sims, chg = {}, {}
for i, r in enumerate(rows):
    if i % 2000 == 0:
        print(f"  {i}", flush=True)
    t, e = r["side_target"], r["side_english"]
    sims[r["id"]] = SequenceMatcher(None, t, e).ratio()
    if stage1.is_code_like(t) or stage1.is_code_like(e):
        chg[r["id"]] = stage1.content_changed(t, e)[0]
    else:
        chg[r["id"]] = False
json.dump({"sim": sims, "chg": chg}, open("runs/filter_grid_raw.json", "w"))

for drop273 in (False, True):
    sub = [r for r in rows if not (drop273 and str(r["item_id"]) == "273")]
    n = len(sub)
    nA = sum(1 for r in sub if r["condition"] == "A")
    print(f"\n[{'item 273 excluded' if drop273 else 'item 273 kept'}]  four conditions n={n}  condition A n={nA}")
    print("  threshold  similarity  union   union(cond A)   content-changed")
    for th in (0.90, 0.93, 0.95, 0.98, 1.00):
        s_only = sum(1 for r in sub if sims[r["id"]] > th)
        uni = sum(1 for r in sub if sims[r["id"]] > th or chg[r["id"]])
        uniA = sum(1 for r in sub if r["condition"] == "A" and (sims[r["id"]] > th or chg[r["id"]]))
        c_only = sum(1 for r in sub if chg[r["id"]])
        print(f"  > {th:.2f}   {s_only/n:7.1%}  {uni/n:7.1%}  {uniA/max(nA,1):13.1%}  {c_only/n:9.1%}")
