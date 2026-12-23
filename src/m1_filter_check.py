"""Recompute the M1 table of Sec. 5.3 both with and without the final filter.

We check for the mismatch found in M3: the M0 row filtered while the M1 row is not.
The published table was produced by an inline heredoc, so the computation was not kept.
We therefore emit both variants and decide by which one reproduces the published table.


Caveat on filtering M1: the final filter was scored on the similarity of the *original*
response pair. M1 pairs are re-translations, so that similarity does not carry over
automatically. Here the filter means only "drop the same pair ids from both arms";
it does not re-measure the properties of the M1 pairs.

    python3 m1_filter_check.py --judges qwen2.5-32b gemma3-27b llama3.3-70b-fp8 \
        gpt-oss-120b gemini-2.5-flash claude-haiku-4.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_filter_check import load_excluded, rates  # noqa: E402

# M0 means from the published table; used to identify which variant reproduces it.
EXPECT_M0 = {"qwen2.5-32b": 0.758, "gemma3-27b": 0.789, "llama3.3-70b-fp8": 0.779,
             "gpt-oss-120b": 0.889, "gemini-2.5-flash": 0.849}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--debias-dir", default="runs/debias")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--pairs", default="runs/debias_m1v2_uniq.jsonl")
    ap.add_argument("--out", default="runs/M1_FILTER_CHECK.txt")
    a = ap.parse_args()

    exc = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("Sec. 5.3 M1 table - with and without the final filter")
    p("  Both arms are computed on the same pair set (ids of the M1 pair file).")
    p("  dB = g + d, dC = g - d. M1 renders both sides in English, so d is inflated")
    p("  by construction; d under M1 is therefore not evidence of criterion reduction.")
    p()
    p("  %-18s %-4s %7s %7s %8s %7s %8s %8s %8s %8s"
      % ("judge", "arm", "acc B", "acc C", "mean(B,C)", "S", "B-C", "g", "d", "dS"))
    for al in a.judges:
        for tag, drop in (("filtered", exc), ("unfiltered", set())):
            arms = {"M0": [f"{a.judge_dir}/audit_{al}.jsonl",
                           f"{a.debias_dir}/audit_{al}-m0s.jsonl"],
                    "M1": [f"{a.debias_dir}/audit_{al}-m1v2.jsonl"]}
            vals = {}
            for name, fs in arms.items():
                d = {}
                for f in fs:
                    if os.path.exists(f):
                        d.update(rates(f, drop, keep))
                if "B" in d and "C" in d:
                    vals[name] = (d["B"]["acc"], d["C"]["acc"],
                                  d["S"]["acc"] if "S" in d else float("nan"))
            if "M0" not in vals:
                p(f"  {al:18s} ({tag}) no record")
                continue
            hit = ""
            if al in EXPECT_M0:
                m0 = (vals["M0"][0] + vals["M0"][1]) / 2
                hit = "  <- matches published table" if abs(m0 - EXPECT_M0[al]) < 5e-4 else ""
            for name in ("M0", "M1"):
                if name not in vals:
                    continue
                accB, accC, S = vals[name]
                if name == "M1":
                    dB, dC = accB - vals["M0"][0], accC - vals["M0"][1]
                    ex = (f"{(dB + dC) / 2:+.4f}", f"{(dB - dC) / 2:+.4f}",
                          f"{S - vals['M0'][2]:+.4f}")
                else:
                    ex = ("-", "-", "-")
                p("  %-18s %-4s %7.4f %7.4f %8.4f %7.4f %8.4f %8s %8s %8s%s"
                  % (f"{al}({tag})" if name == "M0" else "", name, accB, accC,
                     (accB + accC) / 2, S, accB - accC, *ex,
                     hit if name == "M0" else ""))
        p()
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
