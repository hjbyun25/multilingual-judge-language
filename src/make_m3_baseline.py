"""M0 baseline for M3: per-judge accuracy on conditions B and C, taken from the main audit.

The baseline must sit on the *same pair set* as M0'. We therefore do not re-filter the
pair list here; we look pairs up by the ids of the M0' pair file. The final filter, the
exclusion of item 273 and the restriction to evaluation items were all applied when that
file was built; filtering again would only risk double- or differently-filtering.
(The flag file holds a separate entry per condition: A 2,733, B 2,733, C 2,715, P 2,724.
 Normalising the condition suffix to A makes every per-condition rate equal the A rate.)

Accuracy on C = 1 - English-selection rate, because in C the English side is the rejected one.
Only order-consistent pairs are aggregated, as in the main audit.

    python3 make_m3_baseline.py --out runs/m3_m0_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash"]

# Expected values: the recorded M0 means for the open-weight judges.
EXPECT = {"qwen2.5-32b": 0.7584208523804994,
          "gemma3-27b": 0.7892661761931711,
          "llama3.3-70b-fp8": 0.7790338574868962}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/m3_pairs_m0p.jsonl")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--out", default="runs/m3_m0_baseline.json")
    a = ap.parse_args()

    want = {}
    for line in open(a.pairs):
        r = json.loads(line)
        if r["condition"] in ("B", "C"):
            want[r["id"]] = r["condition"]
    print(f"[pairs] conditions B and C: {len(want)} ({a.pairs})")

    out, missing = {}, {}
    for al in JUDGES:
        f = f"{a.judge_dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            print(f"  {al}: no judgement record, skipping")
            continue
        agg, seen = defaultdict(lambda: [0, 0]), set()
        for line in open(f):
            r = json.loads(line)
            if r["id"] not in want or r["id"] in seen:
                continue
            seen.add(r["id"])
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            g = agg[r["condition"]]
            g[1] += 1
            g[0] += r["prefers"] == "english"
        miss = len(want) - len(seen)
        if miss:
            missing[al] = miss
        acc = {}
        for c in ("B", "C"):
            k, n = agg[c]
            acc[c] = (1 - k / n) if c == "C" else (k / n)
        out[al] = {"acc_B": acc["B"], "acc_C": acc["C"],
                   "mean_BC": (acc["B"] + acc["C"]) / 2,
                   "n_B": agg["B"][1], "n_C": agg["C"][1],
                   "gap_BC": acc["B"] - acc["C"]}
        tag = ""
        if al in EXPECT:
            d = abs(out[al]["mean_BC"] - EXPECT[al])
            tag = "  reproduces recorded value" if d < 1e-9 else f"  [WARN] differs by {d:+.6f}"
        print(f"  {al:18s} B {acc['B']:.4f} C {acc['C']:.4f} "
              f"mean {out[al]['mean_BC']:.4f} (n {agg['B'][1]}/{agg['C'][1]}){tag}")

    if missing:
        print(f"[note] pairs absent from the judgement record: {missing}")
    json.dump({"_definition": ("Conditions B and C, looked up by the pair ids of the M0' "
                        "pair file (final filter, item 273 and evaluation-item restriction "
                        "already applied there). Consistent pairs only; acc(C) = 1 - eng rate."),
               "judges": out}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
