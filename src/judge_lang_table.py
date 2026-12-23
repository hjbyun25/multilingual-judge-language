"""Condition A per judge and per language - builds the --judge-a input for
gen_side.py compare.

Same basis as GEN_VS_JUDGE_RESULT: the final-filter judgement records
(runs/judges_filtered), condition A, only pairs that stay the same when the order is
swapped, and only languages with at least 25 consistent pairs.
The overall value goes in under the "ALL" key as well (gen_side.compare reads that key).

    python3 judge_lang_table.py --aliases claude-haiku-4.5 gemini-2.5-flash gpt-oss-120b \\
        --merge runs/judge_A_by_lang.json --out runs/judge_A_by_lang_api.json
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--aliases", nargs="+", required=True)
ap.add_argument("--dir", default="runs/judges_filtered")
ap.add_argument("--min-pairs", type=int, default=25)
ap.add_argument("--merge", default=None, help="add to an existing JSON, keeping Qwen")
ap.add_argument("--out", required=True)
a = ap.parse_args()

out = json.load(open(a.merge)) if a.merge and Path(a.merge).exists() else {}
for al in a.aliases:
    agg, seen = defaultdict(lambda: [0, 0]), set()
    for line in open(Path(a.dir) / f"audit_{al}.jsonl"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("id") in seen or r.get("condition") != "A":
            continue
        seen.add(r.get("id"))
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g = agg[r["lang"]]
        g[1] += 1
        g[0] += r["prefers"] == "english"
    tot = [sum(v[0] for v in agg.values()), sum(v[1] for v in agg.values())]
    out[al] = {l: k / n for l, (k, n) in sorted(agg.items()) if n >= a.min_pairs}
    out[al]["ALL"] = tot[0] / max(tot[1], 1)
    dropped = [l for l, (k, n) in agg.items() if n < a.min_pairs]
    print(f"{al:22} overall A {tot[0]/max(tot[1],1):.4f} (n={tot[1]})  "
          f"languages {len(out[al])-1}"
          + (f"  excluded(pairs<{a.min_pairs}): {dropped}" if dropped else ""))
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
print("->", a.out)
