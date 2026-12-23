"""Compute the M3 table both with and without the final filter.

Why this exists: the mitigation experiments were run on an unfiltered evaluation set,
while the M0 row of the same tables had been produced *with* the filter applied. The
difference between M0 and the format-matched baseline therefore mixed a format effect
with a filter effect. The two must sit on the same pair set.

Condition S is unaffected: the flag file has no S entries at all (A, B, C and P only).

Here all four arms are computed twice on the same pair set:
  (a) filtered   - the rule used everywhere else in the paper
  (b) unfiltered - the set the mitigation experiments actually ran on
Both are reported.

    python3 m3_filter_check.py --judges qwen2.5-32b gemma3-27b llama3.3-70b-fp8
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict


def load_excluded(path: str) -> set[str]:
    d = json.load(open(path))
    return {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}


def rates(path: str, drop: set[str], keep: set[str] | None = None):
    """Per-condition accuracy over the pairs in `keep`, minus those in `drop`.

    `keep` matters because the baseline arm is read from the main audit, which covers
    every item, while the other arms cover only the evaluation items. Without it the
    baseline alone would be computed on a different item set and the item difference
    would enter the format effect.
    """
    agg, seen = defaultdict(lambda: [0, 0]), set()
    for line in open(path):
        r = json.loads(line)
        if r["id"] in seen or r["id"] in drop:
            continue
        if keep is not None and r["id"] not in keep:
            continue
        seen.add(r["id"])
        if r.get("condition") not in ("B", "C", "S"):
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g = agg[r["condition"]]
        g[1] += 1
        g[0] += r["prefers"] == "english"
    out = {}
    for c, (k, n) in agg.items():
        out[c] = {"acc": (1 - k / n) if c == "C" else (k / n), "n": n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--m3-dir", default="runs/m3")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--eval-pairs", default="runs/m3_pairs_m0p.jsonl")
    ap.add_argument("--s-pairs", default="runs/debias_S_pairs.jsonl")
    ap.add_argument("--out", default="runs/M3_FILTER_CHECK.txt")
    a = ap.parse_args()

    exc = load_excluded(a.flags)
    # The pair set shared by all four arms, taken from the format-matched pair file.
    keep = {json.loads(l)["id"] for l in open(a.eval_pairs)}
    keep |= {json.loads(l)["id"] for l in open(a.s_pairs)}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("M3 table - with and without the final filter")
    p("  The baseline arm comes from the main audit; the others from the M3 runs.")
    p("  All four arms are computed on the same pair set.")
    p("  dB = g + d, dC = g - d. d is the language component, g the general gain.")
    p()
    # Reference arm: the format effect is against M0, the rest against the matched baseline.
    AGAINST = {"M0'": "M0", "M3A": "M0'", "M3B": "M0'"}

    for al in a.judges:
        # Condition S is absent from the main audit, so it is read from its own run.
        arms = {"M0": [f"{a.judge_dir}/audit_{al}.jsonl",
                       f"runs/debias/audit_{al}-m0s.jsonl"],
                "M0'": [f"{a.m3_dir}/audit_{al}-m0p.jsonl"],
                "M3A": [f"{a.m3_dir}/audit_{al}-m3a.jsonl"],
                "M3B": [f"{a.m3_dir}/audit_{al}-m3b.jsonl"]}
        for tag, drop in (("(a) filtered", exc), ("(b) unfiltered", set())):
            p(f"  {al}  {tag}")
            p("    %-5s %7s %7s %8s %7s %8s %8s %8s %8s  %s"
              % ("arm", "acc B", "acc C", "mean(B,C)", "S", "B-C", "g", "d", "dS", "ref"))
            vals = {}
            for name, fs in arms.items():
                d = {}
                for f in fs:
                    if os.path.exists(f):
                        d.update(rates(f, drop, keep))
                if "B" not in d or "C" not in d:
                    p(f"    {name:<5s} (no record)")
                    continue
                vals[name] = (d["B"]["acc"], d["C"]["acc"],
                              d["S"]["acc"] if "S" in d else float("nan"))
            for name in ("M0", "M0'", "M3A", "M3B"):
                if name not in vals:
                    continue
                accB, accC, S = vals[name]
                ref = AGAINST.get(name)
                if ref in vals:
                    dB, dC = accB - vals[ref][0], accC - vals[ref][1]
                    g, dd, ds = (dB + dC) / 2, (dB - dC) / 2, S - vals[ref][2]
                    ex = f"{g:+.4f}", f"{dd:+.4f}", f"{ds:+.4f}", ref
                else:
                    ex = "-", "-", "-", "-"
                p("    %-5s %7.4f %7.4f %8.4f %7.4f %8.4f %8s %8s %8s  %s"
                  % (name, accB, accC, (accB + accC) / 2, S, accB - accC, *ex))
            p()
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
