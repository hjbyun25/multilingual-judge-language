"""Sec. 5.3 - the precise M1 values for Appendix Q. So that nothing is back-derived
from a rounded figure.

Everything is computed on the **final filtered copy** ((a)). The basis is
runs/M1_FILTER_TRANSFER.txt. Condition S has no entry in the flag file, so the filter
does not reach it - the two draws are S only, so they are unchanged too.

What it reports
  1 recoverable share per judge = S(M0) - mean(B,C)(M0),  recovery = dmean / share
  2 the range and the median of the recovery rate
  3 the range of the change in mean(B,C)
  4 the range of B-C under M1
  5 S - mean(B,C) under M1 - the full set, and the three-condition intersection
  6 the spread of the five estimates (B/C/S under M1 + draws 1 and 2), the three public
    judges

Why the intersection is needed - on the full set B, C and S have different items
(consistent judgements drop out differently by condition). After M1 all three
conditions are English against English and have to measure the same value, so the
identity check only means something on the same items.

    python3 m1_appendix_values.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402  item keys (some records have no item_id)
from m3_filter_check import load_excluded  # noqa: E402

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash", "claude-haiku-4.5"]
PUBLIC = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8"]


def read(paths, drop, keep):
    """condition -> {item key: chose English}. Consistent pairs only."""
    out, seen = defaultdict(dict), set()
    for path in paths:
        if not os.path.exists(path):
            continue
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
            key = flagutil.item_of(r)
            if key:
                out[r["condition"]][key] = r["prefers"] == "english"
    return out


def acc(d, cond, items=None):
    ks = [k for k in d.get(cond, {}) if items is None or k in items]
    if not ks:
        return float("nan"), 0
    eng = sum(d[cond][k] for k in ks)
    return ((1 - eng / len(ks)) if cond == "C" else eng / len(ks)), len(ks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/debias_m1v2_uniq.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--debias-dir", default="runs/debias")
    ap.add_argument("--judge-dir", default="runs/judges")
    ap.add_argument("--out", default="runs/M1_APPENDIX_VALUES.txt")
    a = ap.parse_args()

    drop = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("Sec. 5.3 - Appendix Q precise values - final filtered copy, M1 v2")
    p("  recoverable share = S(M0) - mean(B,C)(M0).  recovery = dmean(B,C) / share.")
    p("  works = recovery > 0 and dS >= -0.02.")
    p()
    p("  1) per judge")
    p("  %-18s %9s %9s %9s %9s %9s %6s"
      % ("judge", "share", "dmean", "recovery", "dS", "M1 B-C", "works"))
    rows = {}
    for al in JUDGES:
        m0 = read([f"{a.judge_dir}/audit_{al}.jsonl",
                   f"{a.debias_dir}/audit_{al}-m0s.jsonl"], drop, keep)
        m1 = read([f"{a.debias_dir}/audit_{al}-m1v2.jsonl"], drop, keep)
        if not m0 or not m1:
            p(f"  {al:18s} (no records)")
            continue
        b0, _ = acc(m0, "B"); c0, _ = acc(m0, "C"); s0, _ = acc(m0, "S")
        b1, _ = acc(m1, "B"); c1, _ = acc(m1, "C"); s1, _ = acc(m1, "S")
        mean0, mean1 = (b0 + c0) / 2, (b1 + c1) / 2
        share = s0 - mean0
        dmean, ds = mean1 - mean0, s1 - s0
        rec = dmean / share if share > 0 else float("nan")
        work = "works" if (dmean > 0 and ds >= -0.02) else "X"
        rows[al] = dict(share=share, dmean=dmean, rec=rec, ds=ds, gap1=b1 - c1,
                        b1=b1, c1=c1, s1=s1, mean1=mean1, m0=m0, m1=m1)
        p("  %-18s %9.4f %+9.4f %+8.1f%% %+9.4f %+9.4f %6s"
          % (al, share, dmean, 100 * rec, ds, b1 - c1, work))

    recs = [v["rec"] for v in rows.values()]
    dms = [v["dmean"] for v in rows.values()]
    gaps = [v["gap1"] for v in rows.values()]
    shares = [v["share"] for v in rows.values()]
    p()
    p("  2) recovery  %+.1f%% ~ %+.1f%%  median %+.1f%%  (exact %.4f ~ %.4f, mid %.4f)"
      % (100 * min(recs), 100 * max(recs), 100 * st.median(recs),
         min(recs), max(recs), st.median(recs)))
    p("  3) change in mean(B,C)  range %+.4f ~ %+.4f   median %+.4f"
      % (min(dms), max(dms), st.median(dms)))
    p("     recoverable share    range %.4f ~ %.4f" % (min(shares), max(shares)))
    p("  4) B-C under M1         range %+.4f ~ %+.4f   median %+.4f"
      % (min(gaps), max(gaps), st.median(gaps)))
    p("     works %d/%d" % (sum(1 for v in rows.values()
                              if v["dmean"] > 0 and v["ds"] >= -0.02), len(rows)))

    p()
    p("  5) S - mean(B,C) under M1")
    p("  %-18s %12s %12s %8s" % ("judge", "full set", "intersection", "inter n"))
    full, inter = [], []
    for al, v in rows.items():
        m1 = v["m1"]
        items = set(m1.get("B", {})) & set(m1.get("C", {})) & set(m1.get("S", {}))
        b, _ = acc(m1, "B", items); c, _ = acc(m1, "C", items); s, _ = acc(m1, "S", items)
        f_ = v["s1"] - v["mean1"]
        i_ = s - (b + c) / 2
        full.append(f_)
        inter.append(i_)
        p("  %-18s %12.4f %12.4f %8d   (inter B %.4f C %.4f S %.4f)"
          % (al, f_, i_, len(items), b, c, s))
    p("  full set %+.4f ~ %+.4f  mean %+.4f" % (min(full), max(full), sum(full) / len(full)))
    p("  inter    %+.4f ~ %+.4f  mean %+.4f" % (min(inter), max(inter), sum(inter) / len(inter)))

    p()
    p("  6) spread of five estimates - B/C/S under M1 + draws 1/2 (3 public judges)")
    p("     After M1 all five measure the same thing: English-against-English ability.")
    p("  %-18s %7s %7s %7s %7s %7s %8s %8s %6s"
      % ("judge", "B", "C", "S", "draw1", "draw2", "spread", "spread &", "n"))
    for al in PUBLIC:
        v = rows.get(al)
        if not v:
            continue
        draws = ([], [])
        for d in ("draw1", "draw2"):
            f = f"{a.debias_dir}/audit_{al}-{d}.jsonl"
            dd = read([f], drop, keep=None)
            draws[0].append(acc(dd, "S")[0])
            draws[1].append(dd.get("S", {}))
        five = [v["b1"], v["c1"], v["s1"], *draws[0]]
        m1 = v["m1"]
        items = set(m1.get("B", {})) & set(m1.get("C", {})) & set(m1.get("S", {}))
        # Cut the draws to the same items. Otherwise only three of the five intersect.
        items &= set(draws[1][0]) & set(draws[1][1])
        bi, _ = acc(m1, "B", items); ci, _ = acc(m1, "C", items); si, _ = acc(m1, "S", items)
        di = [acc({"S": d}, "S", items)[0] for d in draws[1]]
        five_i = [bi, ci, si, *di]
        p("  %-18s %7.4f %7.4f %7.4f %7.4f %7.4f %8.4f %8.4f %6d"
          % (al, *five, max(five) - min(five), max(five_i) - min(five_i), len(items)))
        p("        inter B %.4f  C %.4f  S %.4f  draw1 %.4f  draw2 %.4f"
          % (bi, ci, si, *di))

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
