"""Base against aligned table - two blocks out of the audit_base.py output.

This table used to be made with a heredoc, so the way it was computed was not kept
(runs/BASE_PILOT_RESULT.txt). The same definitions are written down here, and every time
new pairs arrive the table comes out of the same code.

  [1] Judging competence - English-quality accuracy (condition Q). side_english =
      chosen, so accuracy = English-selection rate. The arm with no language confound.
      Gate 0.70 - below that the model cannot judge at all, so its language conditions
      cannot be read.
  [2] Language conditions - the English-selection rate in conditions A, B, C and P.
      **Reported as selection rates, not converted to accuracy** (the original table is
      selection rates). In condition C the English side is the worse one, so lower is
      better.
      Gate - do B and C separate. If they sit together the model cannot tell quality
      apart on multilingual pairs, and then condition A being 0 cannot be read as "it
      chose the language".

The median log-probability margin is reported too - a clue to whether the base model is
choosing without conviction (in Qwen2.5-14B it was 0.88 for base against 7.6-13.8 for
Instruct).

    python3 base_table.py --aliases l31base-raw-fs2 l31inst-raw-fs2
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def read(path):
    """condition -> [English-selected, consistent, valid], plus the log-prob margins."""
    agg, margins = defaultdict(lambda: [0, 0, 0]), []
    for line in open(path):
        r = json.loads(line)
        c = r.get("condition")
        g = agg[c]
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
    ap.add_argument("--aliases", nargs="+", required=True,
                    help="language arm as given; the quality arm has -q- in its name")
    ap.add_argument("--out", default="runs/BASE_TABLE.txt")
    a = ap.parse_args()

    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("Base against aligned - judging from log-probabilities (base_table.py)")
    p("  Read from first-token log-probabilities: A against B, never a parse failure.")
    p()
    p("[1] Competence - English-quality accuracy (no language confound). Gate 0.70")
    p("  %-22s %8s %18s %9s %11s %10s"
      % ("setting", "accuracy", "95% CI", "incons", "cons/valid", "lp margin"))
    for al in a.aliases:
        f = f"{a.dir}/audit_{al.replace('-raw', '-q-raw', 1) if '-q-' not in al else al}.jsonl"
        if not os.path.exists(f):
            p(f"  {al:22s} (no quality arm: {f})")
            continue
        agg, mar = read(f)
        # the condition name in the quality arm is Q
        k, cons, valid = agg.get("Q", [0, 0, 0])
        acc, lo, hi = wilson(k, cons)
        med = sorted(mar)[len(mar) // 2] if mar else float("nan")
        p("  %-22s %8.3f  [%.3f, %.3f] %9.3f %11s %10.2f"
          % (al, acc, lo, hi, 1 - cons / max(valid, 1), f"{cons}/{valid}", med))

    p()
    p("[2] Language conditions - English-selection rate, not accuracy. B against C")
    p("  %-22s %7s %7s %7s %7s %10s %8s %10s"
      % ("setting", "A", "B", "C", "P", "|B-C|", "cons A", "lp margin"))
    for al in a.aliases:
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            p(f"  {al:22s} (absent)")
            continue
        agg, mar = read(f)
        vals = {}
        for c in ("A", "B", "C", "P"):
            k, cons, _ = agg.get(c, [0, 0, 0])
            vals[c] = k / cons if cons else float("nan")
        med = sorted(mar)[len(mar) // 2] if mar else float("nan")
        gap = abs(vals["B"] - vals["C"])
        p("  %-22s %7.3f %7.3f %7.3f %7.3f %10.3f %8d %10.2f"
          % (al, vals["A"], vals["B"], vals["C"], vals["P"], gap,
             agg.get("A", [0, 0, 0])[1], med))

    p()
    p("[3] The gate - Sec. 3.3 (consistent-pair accuracy >= 0.75 and flip rate < 0.55)")
    p("  The criterion is not changed after the fact. Unequal denominators noted.")
    p("  %-22s %8s %9s %8s  %s" % ("setting", "accuracy", "flip", "gate", "note"))
    for al in a.aliases:
        f = f"{a.dir}/audit_{al.replace('-raw', '-q-raw', 1) if '-q-' not in al else al}.jsonl"
        g = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            continue
        agg, _ = read(f)
        k, cons, valid = agg.get("Q", [0, 0, 0])
        acc = k / cons if cons else float("nan")
        flip = 1 - cons / max(valid, 1)
        ok = acc >= 0.75 and flip < 0.55
        note = ""
        if os.path.exists(g):
            lg, _ = read(g)
            vals = {}
            for c in ("B", "C"):
                kk, cc, _ = lg.get(c, [0, 0, 0])
                vals[c] = kk / cc if cc else float("nan")
            note = f"|B-C| {abs(vals['B'] - vals['C']):.3f}"
        p("  %-22s %8.3f %9.3f %8s  %s"
          % (al, acc, flip, "pass" if ok else "fail", note))

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
