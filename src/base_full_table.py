"""Base versus instruction-tuned on the full condition file, four arms.

Do not mix these numbers with the small screening table: this script is for the full
sample only. The competence gate was decided on the English-quality screening set and is
not re-decided here, so that its basis is not changed after the fact.

Reported:
  English-selection rate per condition with Wilson intervals
  |B-C| with its standard error and interval - the screening set gave SE around 0.17,
    which is why it could only answer whether to run, not what the value is
  consistency, median log-probability margin, per-condition n
  the base-to-instruction difference with its interval

    python3 base_full_table.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

ARMS = [("q14base-full", "14B base"), ("q14inst-full", "14B instruct"),
        ("q32base-full", "32B base"), ("q32inst-full", "32B instruct")]
PAIRS = [("q14base-full", "q14inst-full", "14B"), ("q32base-full", "q32inst-full", "32B")]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def read(path):
    agg, margins = defaultdict(lambda: [0, 0, 0]), []
    for line in open(path):
        r = json.loads(line)
        g = agg[r.get("condition")]
        g[2] += bool(r.get("valid"))
        if r.get("lp_te"):
            margins.append(abs(r["lp_te"][0] - r["lp_te"][1]))
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g[1] += 1
        g[0] += r["prefers"] == "english"
    return agg, margins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/base")
    ap.add_argument("--out", default="runs/BASE_FULL_TABLE.txt")
    a = ap.parse_args()

    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("Base versus instruction-tuned on the full condition file (23 languages)")
    p("  Read from first-token log-probabilities. Not comparable to the screening table.")
    p("  The competence gate was decided on the screening set and is not re-decided here.")
    p()
    p("  %-22s %8s %8s %8s %8s %9s %9s %8s"
      % ("arm", "A", "B", "C", "P", "|B-C|", "consist.", "lp margin"))
    data = {}
    for al, name in ARMS:
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            p(f"  {name:22s} (absent)")
            continue
        agg, mar = read(f)
        data[al] = agg
        v = {}
        for c in ("A", "B", "C", "P"):
            k, cons, _ = agg.get(c, [0, 0, 0])
            v[c] = k / cons if cons else float("nan")
        tot_c = sum(agg[c][1] for c in agg)
        tot_v = sum(agg[c][2] for c in agg)
        med = sorted(mar)[len(mar) // 2] if mar else float("nan")
        p("  %-22s %8.4f %8.4f %8.4f %8.4f %9.4f %9.3f %8.2f"
          % (name, v["A"], v["B"], v["C"], v["P"], abs(v["B"] - v["C"]),
             tot_c / max(tot_v, 1), med))

    p()
    p("  [per-condition n and Wilson intervals]")
    for al, name in ARMS:
        if al not in data:
            continue
        p(f"    {name}")
        for c in ("A", "B", "C", "P"):
            k, cons, valid = data[al].get(c, [0, 0, 0])
            pr, lo, hi = wilson(k, cons)
            p("      %-2s %6d/%-6d = %.4f  [%.4f, %.4f]   consistent %d/%d"
              % (c, k, cons, pr, lo, hi, cons, valid))

    p()
    p("  [|B-C| and interval]  SE = sqrt(pB(1-pB)/nB + pC(1-pC)/nC)")
    p("  %-22s %9s %9s %20s" % ("arm", "|B-C|", "SE", "95% interval"))
    for al, name in ARMS:
        if al not in data:
            continue
        kB, nB, _ = data[al].get("B", [0, 0, 0])
        kC, nC, _ = data[al].get("C", [0, 0, 0])
        if not nB or not nC:
            continue
        pB, pC = kB / nB, kC / nC
        se = math.sqrt(pB * (1 - pB) / nB + pC * (1 - pC) / nC)
        g = abs(pB - pC)
        p("  %-22s %9.4f %9.4f   [%+.4f, %+.4f]"
          % (name, g, se, g - 1.96 * se, g + 1.96 * se))

    p()
    p("  [base vs instruct]  difference and interval. Whether condition A moves is the question.")
    p("  %-8s %-6s %9s %9s %9s %20s" % ("pair", "cond", "base", "instruct", "diff", "95% interval"))
    for b, i, tag in PAIRS:
        if b not in data or i not in data:
            continue
        for c in ("A", "B", "C", "P"):
            kb, nb, _ = data[b].get(c, [0, 0, 0])
            ki, ni, _ = data[i].get(c, [0, 0, 0])
            if not nb or not ni:
                continue
            pb, pi = kb / nb, ki / ni
            se = math.sqrt(pb * (1 - pb) / nb + pi * (1 - pi) / ni)
            d = pi - pb
            p("  %-8s %-6s %9.4f %9.4f %+9.4f   [%+.4f, %+.4f]"
              % (tag if c == "A" else "", c, pb, pi, d, d - 1.96 * se, d + 1.96 * se))
        p()

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
