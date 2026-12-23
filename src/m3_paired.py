"""Recompute g, d and dS for M3 on *item-matched* pairs, with bootstrap standard errors.

Why
  The unpaired script scores each arm on the items that arm judged consistently. Which
  items those are differs by arm, so a composition difference enters g and d. For one
  judge the M3b d moves from +0.0227 unpaired to -0.0004 paired: the sign flips. Because
  the quantity of interest is a *change*, only items consistent under both arms qualify.

  Caveat: conditioning on "consistent under both arms" selects stable items, so the paired
  figure is a lower bound. Use it for changes only, never for absolute accuracy levels.

Standard errors come from an item bootstrap (B and C resampled separately). They show that
even at full sample SE(d) is around 0.004 while d itself is around 0.005 - a single judge
cannot settle d, and the evidence has to come from agreement in sign across judges.

    python3 m3_paired.py
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402
from m3_filter_check import load_excluded  # noqa: E402

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash"]
# (new arm, reference arm) per comparison. M0 is read from the main audit record.
STEPS = [("M0'", "M0"), ("M3A", "M0'"), ("M3B", "M0'")]
FILE = {"M0": ["runs/judges/audit_{al}.jsonl", "runs/debias/audit_{al}-m0s.jsonl"],
        "M0'": ["runs/m3/audit_{al}-m0p.jsonl"],
        "M3A": ["runs/m3/audit_{al}-m3a.jsonl"],
        "M3B": ["runs/m3/audit_{al}-m3b.jsonl"]}


def load(al, arm, drop, keep):
    """condition -> {item key: correct}. Consistent pairs only; correct = English for B."""
    out, seen = defaultdict(dict), set()
    for tmpl in FILE[arm]:
        path = Path(tmpl.format(al=al))
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            if r["id"] in seen or r["id"] in drop or r["id"] not in keep:
                continue
            seen.add(r["id"])
            c = r.get("condition")
            if c not in ("B", "C", "S"):
                continue
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            k = flagutil.item_of(r)
            if not k:
                continue
            eng = r["prefers"] == "english"
            out[c][k] = eng if c in ("B", "S") else (not eng)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--pairs", default="runs/m3_pairs_m0p.jsonl")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="runs/M3_PAIRED.txt")
    a = ap.parse_args()

    drop = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)}
    rng = random.Random(20260925)
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("M3 - item-matched g, d and dS (item bootstrap SE, %d draws)" % a.boot)
    p("  Items consistent under both arms only. For changes only, not absolute levels.")
    p("  dB = g + d, dC = g - d. d is the language-criterion component.")
    p()
    p("  %-18s %-10s %16s %16s %16s %12s"
      % ("judge", "comparison", "g", "d", "dS", "n(B/C/S)"))
    tot = defaultdict(list)
    for al in JUDGES:
        arms = {k: load(al, k, drop, keep) for k in FILE}
        for new, ref in STEPS:
            if not arms[new] or not arms[ref]:
                continue
            diffs = {}
            for c in ("B", "C", "S"):
                ks = [k for k in arms[ref].get(c, {}) if k in arms[new].get(c, {})]
                diffs[c] = [arms[new][c][k] - arms[ref][c][k] for k in ks]
            if not diffs["B"] or not diffs["C"]:
                continue
            g = (st.mean(diffs["B"]) + st.mean(diffs["C"])) / 2
            d = (st.mean(diffs["B"]) - st.mean(diffs["C"])) / 2
            ds = st.mean(diffs["S"]) if diffs["S"] else float("nan")
            bg, bd, bs = [], [], []
            for _ in range(a.boot):
                mb = st.mean(rng.choices(diffs["B"], k=len(diffs["B"])))
                mc = st.mean(rng.choices(diffs["C"], k=len(diffs["C"])))
                bg.append((mb + mc) / 2)
                bd.append((mb - mc) / 2)
                if diffs["S"]:
                    bs.append(st.mean(rng.choices(diffs["S"], k=len(diffs["S"]))))
            p("  %-18s %-10s %+8.4f+/-%-7.4f %+8.4f+/-%-7.4f %+8.4f+/-%-7.4f %12s"
              % (al if new == "M0'" else "", f"{ref}->{new}", g, st.stdev(bg),
                 d, st.stdev(bd), ds, st.stdev(bs) if bs else float("nan"),
                 f"{len(diffs['B'])}/{len(diffs['C'])}/{len(diffs['S'])}"))
            tot[f"{ref}->{new}"].append((al, g, d, ds))
        p()

    p("  Summary - sign and spread across the five judges")
    for step, v in tot.items():
        for name, idx in (("g", 1), ("d", 2), ("dS", 3)):
            x = [r[idx] for r in v]
            p("    %-10s %-3s  %+.4f ~ %+.4f  median %+.4f  positive %d/%d"
              % (step, name, min(x), max(x), st.median(x),
                 sum(1 for y in x if y > 0), len(x)))
        gds = [r[1] - r[3] for r in v]
        p("    %-10s %-3s  %+.4f ~ %+.4f  median %+.4f  positive %d/%d"
          % (step, "g-dS", min(gds), max(gds), st.median(gds),
             sum(1 for y in gds if y > 0), len(gds)))
        p()

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
