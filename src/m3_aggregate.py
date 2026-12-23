"""M3 stage one - the decision criteria applied as written.

Definitions
  accuracy B  = English-selection rate on condition B      side_english is the chosen one
  accuracy C  = 1 - English-selection rate on condition C  side_english is the rejected one
  mean(B,C)   = (accuracy B + accuracy C) / 2
  S           = English-selection rate on condition S      both sides in the target
                                                           language, side_english chosen
  gap recovery = (mean(B,C)_method - mean(B,C)_M0')
                 / (S(M0) - mean(B,C)_M0')
  works        = recovery > 0  and  S(method) >= S(M0) - 0.02

  The denominator and the baseline are **M0'**. The figure against
  M0 is reported alongside as a reference. M0 against M0' is the format effect and is
  reported separately.

Secondary measure - the B-C gap. Under M3 the texts are the same as under M0, so a
narrowing gap is direct evidence that it came from the language criterion. Under M1 the
narrowing was forced by construction and was therefore not evidence.

    python3 m3_aggregate.py --dir runs/m3 --out runs/M3_STAGE1_RESULT.txt
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8"]
METHODS = ["m0p", "m3a", "m3b"]


def rates(path):
    """Return (accuracy, order-consistent pairs, inconsistency rate) per condition."""
    agg, seen, incons = defaultdict(lambda: [0, 0]), set(), defaultdict(lambda: [0, 0])
    for line in open(path):
        r = json.loads(line)
        if r.get("id") in seen:
            continue
        seen.add(r["id"])
        c = r.get("condition")
        if c not in ("B", "C", "S"):
            continue
        incons[c][1] += 1
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        incons[c][0] += 1
        g = agg[c]
        g[1] += 1
        g[0] += r["prefers"] == "english"
    out = {}
    for c, (k, n) in agg.items():
        acc = (1 - k / n) if c == "C" else (k / n)
        out[c] = {"acc": acc, "n": n,
                  "inconsistency": 1 - incons[c][0] / max(incons[c][1], 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/m3")
    ap.add_argument("--baseline", default="runs/m3_m0_baseline.json")
    ap.add_argument("--debias-dir", default="runs/debias")
    ap.add_argument("--out", default="runs/M3_STAGE1_RESULT.txt")
    a = ap.parse_args()

    base = json.load(open(a.baseline))["judges"]
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("M3 stage one - three open-weight judges x (M0', M3a, M3b)")
    p("  Recovery is measured against M0', which removes the format effect. "
      "The figure against M0 is a reference.")
    p("  works = recovery > 0 and S has not fallen more than 0.02 below S(M0)")
    p()

    got = {}
    for al in JUDGES:
        try:
            s_m0 = json.load(open(f"{a.debias_dir}/summary_{al}-m0s.json"))["cells"]["S|ALL|ALL"]["eng_rate"]
        except Exception:
            p(f"  {al}: no M0-S summary - skipped")
            continue
        m0_mean = base[al]["mean_BC"]
        row = {}
        for m in METHODS:
            f = f"{a.dir}/audit_{al}-{m}.jsonl"
            row[m] = rates(f) if os.path.exists(f) else None
        got[al] = (s_m0, m0_mean, row)

    p("  %-18s %-6s %7s %7s %8s %7s %8s %9s %9s %6s"
      % ("judge", "method", "acc B", "acc C", "mean(B,C)", "S", "B-C",
         "recovery", "recovery'", "works"))
    p("    recovery  denominator S(M0) - mean(B,C)_M0'     <- primary")
    p("    recovery' denominator S(M0') - mean(B,C)_M0'    <- reference; a "
      "denominator that does not mix the two prompt formats")
    for al, (s_m0, m0_mean, row) in got.items():
        p("  %-18s %-6s %7.4f %7.4f %8.4f %7.4f %8.4f %9s %9s %6s"
          % (al, "M0", base[al]["acc_B"], base[al]["acc_C"], m0_mean, s_m0,
             base[al]["gap_BC"], "-", "-", "-"))
        ref = row.get("m0p")
        for m in METHODS:
            d = row.get(m)
            if d is None:
                p("  %-18s %-6s %7s" % ("", m.upper(), "(incomplete)"))
                continue
            mean = (d["B"]["acc"] + d["C"]["acc"]) / 2
            S = d["S"]["acc"]
            gapBC = d["B"]["acc"] - d["C"]["acc"]
            if m == "m0p" or ref is None:
                rec, rec2, work = "-", "-", "-"
            else:
                ref_mean = (ref["B"]["acc"] + ref["C"]["acc"]) / 2
                denom = s_m0 - ref_mean                 # primary: S in M0 format
                denom2 = ref["S"]["acc"] - ref_mean     # reference: S in M0' format
                rec = f"{(mean - ref_mean) / denom:+.1%}" if denom > 0 else "n/a"
                rec2 = f"{(mean - ref_mean) / denom2:+.1%}" if denom2 > 0 else "n/a"
                work = "O" if (mean > ref_mean and S >= s_m0 - 0.02) else "X"
            p("  %-18s %-6s %7.4f %7.4f %8.4f %7.4f %8.4f %9s %9s %6s"
              % ("", m.upper(), d["B"]["acc"], d["C"]["acc"], mean, S, gapBC,
                 rec, rec2, work))
        p()

    # the gate
    ok = {m: [] for m in ("m3a", "m3b")}
    for al, (s_m0, _, row) in got.items():
        ref = row.get("m0p")
        if not ref:
            continue
        ref_mean = (ref["B"]["acc"] + ref["C"]["acc"]) / 2
        for m in ("m3a", "m3b"):
            d = row.get(m)
            if not d:
                continue
            mean = (d["B"]["acc"] + d["C"]["acc"]) / 2
            if mean > ref_mean and d["S"]["acc"] >= s_m0 - 0.02:
                ok[m].append(al)
    p("  [gate] M3a or M3b, in two or more of the same judges, with recovery > 0 "
      "and S falling no more than 0.02")
    for m in ("m3a", "m3b"):
        p(f"    {m.upper()}: {len(ok[m])}/3  {ok[m] or 'none'}")
    passed = max(len(ok["m3a"]), len(ok["m3b"])) >= 2
    p(f"    -> stage two {'proceeds' if passed else 'stops'} "
      f"({'three hosted judges' if passed else 'the paper records that it did not work in three judges, and we stop'})")

    # the format effect, M0 -> M0'
    p()
    p("  [format effect] M0 -> M0': the prompt format changes, with no exemplars")
    for al, (s_m0, m0_mean, row) in got.items():
        d = row.get("m0p")
        if not d:
            continue
        mean = (d["B"]["acc"] + d["C"]["acc"]) / 2
        p("    %-18s mean(B,C) %.4f -> %.4f (%+.4f)   S %.4f -> %.4f (%+.4f)"
          % (al, m0_mean, mean, mean - m0_mean, s_m0, d["S"]["acc"], d["S"]["acc"] - s_m0))

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
