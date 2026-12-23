"""The M1 table, with the final filter applied. Six judges.

The earlier version of this table applied the filter to the M0 row and not to the M1 row,
so two rows of one table stood on different pair sets. Here both rows use the same set.

The decision to apply the filter rests on measurement, not on an argument: the excluded
pairs are still broken after retranslation.
  the similarity branch, 26 pairs: M0 similarity 0.956 -> M1 0.982, and 26 of 26 are still
                                  above 0.95
  the content branch:             152 of 162 code pairs (93.8%) still have altered content
                                  under M1
  the pairs that were kept:       mean M1 similarity 0.202, only 4.5% above 0.95

The columns are as in the earlier table. The inconsistency rate is
1 - (consistent pairs / valid pairs).

    python3 m1_table_final.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_filter_check import load_excluded  # noqa: E402

JUDGES = [("qwen2.5-32b", "Qwen2.5"), ("gemma3-27b", "Gemma3"),
          ("llama3.3-70b-fp8", "Llama"), ("gpt-oss-120b", "GPT-oss"),
          ("gemini-2.5-flash", "Gemini"), ("claude-haiku-4.5", "Claude")]


def cells(paths, drop: set[str], keep: set[str]):
    """Accuracy and inconsistency rate per condition. Accuracy C = 1 - English rate."""
    agg, ok, seen = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), set()
    for path in paths:
        if not os.path.exists(path):
            continue
        for line in open(path):
            r = json.loads(line)
            if r["id"] in seen or r["id"] in drop or r["id"] not in keep:
                continue
            seen.add(r["id"])
            c = r.get("condition")
            if c not in ("B", "C", "S"):
                continue
            if not r.get("valid"):
                continue
            ok[c][1] += 1
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            ok[c][0] += 1
            g = agg[c]
            g[1] += 1
            g[0] += r["prefers"] == "english"
    out = {}
    for c, (k, n) in agg.items():
        out[c] = {"acc": (1 - k / n) if c == "C" else (k / n), "n": n,
                  "incons": 1 - ok[c][0] / max(ok[c][1], 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/debias_m1v2_uniq.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--debias-dir", default="runs/debias")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--out", default="runs/M1_TABLE_FILTERED.txt")
    a = ap.parse_args()

    drop = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    n_keep = sum(1 for i in keep if i not in drop)
    p("Mitigation M1, second version - six judges across six families "
      "[final filter applied]")
    p("  M1 puts both responses and the request into English, retranslating every "
      "sentence of both sides in one batch.")
    p(f"  {n_keep:,} of {len(keep):,} pairs pass the final filter, across 8 languages. "
      f"Condition A does not exist here, by design.")
    p("  The M0 row and the M1 row stand on **the same pair set** (the earlier table "
      "applied the filter to M0 only).")
    p("  B = the English side is correct, C = the target side is correct, "
      "S = both sides in the target language (judging ability).")
    p("  dB = g + d, dC = g - d. M1 puts both sides into English, which enlarges d by")
    p("  construction, so M1's d is not evidence that the language criterion shrank.")
    p()
    p("  %-18s %-8s %-4s %6s %6s %7s %7s %6s %9s %9s %9s"
      % ("judge", "family", "arm", "B", "C", "mean", "B-C", "S", "incB", "incC", "incS"))
    summary = []
    for al, fam in JUDGES:
        arms = {"M0": [f"{a.judge_dir}/audit_{al}.jsonl",
                       f"{a.debias_dir}/audit_{al}-m0s.jsonl"],
                "M1": [f"{a.debias_dir}/audit_{al}-m1v2.jsonl"]}
        vals = {}
        for name, fs in arms.items():
            d = cells(fs, drop, keep)
            if "B" in d and "C" in d:
                vals[name] = d
        for name in ("M0", "M1"):
            if name not in vals:
                p(f"  {al:18s} {fam:8s} {name:4s} (no record)")
                continue
            d = vals[name]
            S = d["S"]["acc"] if "S" in d else float("nan")
            mean = (d["B"]["acc"] + d["C"]["acc"]) / 2
            p("  %-18s %-8s %-4s %6.3f %6.3f %7.3f %+7.3f %6.3f %9.3f %9.3f %9.3f"
              % (al if name == "M0" else "", fam if name == "M0" else "", name,
                 d["B"]["acc"], d["C"]["acc"], mean, d["B"]["acc"] - d["C"]["acc"], S,
                 d["B"]["incons"], d["C"]["incons"],
                 d["S"]["incons"] if "S" in d else float("nan")))
        if "M0" in vals and "M1" in vals:
            m0, m1 = vals["M0"], vals["M1"]
            dB = m1["B"]["acc"] - m0["B"]["acc"]
            dC = m1["C"]["acc"] - m0["C"]["acc"]
            summary.append((al, (dB + dC) / 2, (dB - dC) / 2,
                            m1["S"]["acc"] - m0["S"]["acc"]))
        p()

    p("  [change] g, d, dS   (d mean(B,C) equals g by definition, so it is not "
      "listed separately)")
    p("  %-18s %9s %9s %9s" % ("judge", "g", "d", "dS"))
    for al, g, d, ds in summary:
        p("  %-18s %+9.4f %+9.4f %+9.4f" % (al, g, d, ds))
    pos = [al for al, g, _, _ in summary if g > 0]
    p(f"  judges whose mean(B,C) rose: {len(pos)}/{len(summary)}: {pos or 'none'}")
    p(f"  judges whose S fell: {sum(1 for *_, ds in summary if ds < 0)}/{len(summary)}")

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
