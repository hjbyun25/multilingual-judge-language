"""Reproduction check for S1_X3_FINAL.txt - the substitution ratio is the axis.

S5 did not reproduce, so check whether S1 is in the same position. S1 has two tables.
  [1] X0 against X3a/X3b (ratio 0.4)   - the multiplier in Sec. 4.3, already recomputed
  [2] X0 against X1 (ratio 0.4)        - the paragraph above Sec. 4.3 in the main text
                                         and the second finding in the abstract

The substitution ratio is the first thing to check. If X0 and X1 differ in substitution
ratio, the multiplier itself is not defined.
  _cross.jsonl / judges_cross04   X0 2,733, X1 2,733   ratio 0.4
  _sw10x.jsonl / judges_sw10x     X0 2,699, X1 2,699   ratio 1.0
S1 [2] is written as "ratio 0.4", so it must be the first of the two.

Grid: file x rule (one arm / two-arm pair) x 273 included/excluded x contamination
filter. Only a combination where all five values match counts as a pass. If even one is
off, it is not a pass.
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict

# The record from S1 [2]. (X0, X1, pairs, English side, opposite)
S1_2 = {"gemma3-27b": (0.0119, 0.4082, 1245, 384, 0),
        "qwen2.5-14b": (0.0194, 0.3433, 1378, 404, 0),
        "qwen2.5-32b": (0.0168, 0.2493, 1686, 331, 0),
        "gemini-2.5-flash": (0.0101, 0.2814, 1718, 435, 0),
        "gpt-oss-120b": (0.0193, 0.2805, 1975, 517, 3)}
# The X0 column of S1 [1]. Must match table [2] if the substitution ratio is the same.
S1_1_X0 = {"gemma3-27b": 0.0119, "qwen2.5-14b": 0.0194, "qwen2.5-32b": 0.0168,
           "gemini-2.5-flash": 0.0101, "gpt-oss-120b": 0.0193}

FLAGS = "runs/pair_flags_final.json"
EXCL = set()
if os.path.exists(FLAGS):
    EXCL = {k for k, v in json.load(open(FLAGS)).items()
            if isinstance(v, dict) and v.get("excluded")}


def files_for(al):
    out = []
    for p in glob.glob("runs*/**/audit_*.jsonl", recursive=True):
        if any(x in p for x in ("server_backup", "server_full")):
            continue
        if al not in os.path.basename(p):
            continue
        try:
            arms = set()
            for line in open(p):
                arms.add(json.loads(line).get("condition"))
            if {"X0", "X1"} <= arms:
                out.append(p)
        except Exception:
            pass
    return sorted(set(out))


def ratio_of(path):
    """Identify the substitution ratio from the file size. 2,733 = 0.4, 2,699 = 1.0
    (counted with item 273 included)."""
    n = sum(1 for line in open(path) if json.loads(line).get("condition") == "X0")
    return {2733: "0.4", 2710: "0.4(excl 273)", 2699: "1.0",
            2676: "1.0(excl 273)"}.get(n, f"unknown({n})")


def tally(path, rule, drop273, filt):
    d = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        c = r.get("condition")
        if c not in ("X0", "X1"):
            continue
        it = str(r.get("item_id") or r["id"].split("_")[1])
        if drop273 and it == "273":
            continue
        if filt and r["id"] in EXCL:
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        d[(r["id"].split("_")[0], it)][c] = r["prefers"] == "english"
    both = [k for k, v in d.items() if len(v) == 2]
    if rule == "one":
        n0 = sum(1 for v in d.values() if "X0" in v)
        n1 = sum(1 for v in d.values() if "X1" in v)
        r0 = sum(v["X0"] for v in d.values() if "X0" in v) / n0 if n0 else 0
        r1 = sum(v["X1"] for v in d.values() if "X1" in v) / n1 if n1 else 0
    else:
        n = len(both) or 1
        r0 = sum(d[k]["X0"] for k in both) / n
        r1 = sum(d[k]["X1"] for k in both) / n
    eng = sum(1 for k in both if d[k]["X1"] and not d[k]["X0"])
    opp = sum(1 for k in both if d[k]["X0"] and not d[k]["X1"])
    return r0, r1, len(both), eng, opp


print("=== substitution ratio check - this one comes first ===")
for al in S1_2:
    for p in files_for(al):
        print(f"  {al:18s} {ratio_of(p):16s} {p}")
print()
print("=== S1 [2] grid check ===")
total_hits = 0
for al, s in S1_2.items():
    hits = []
    for p in files_for(al):
        for rule in ("one", "pair"):
            for drop in (True, False):
                for filt in (True, False):
                    g = tally(p, rule, drop, filt)
                    if (abs(g[0] - s[0]) < 5e-4 and abs(g[1] - s[1]) < 5e-4
                            and abs(g[2] - s[2]) <= 1 and g[3] == s[3] and g[4] == s[4]):
                        hits.append((rule, drop, filt, p))
    print(f"  {al:18s} exact matches {len(hits)}" +
          ("".join(f"\n      {h}" for h in hits) if hits else ""))
    total_hits += len(hits)
print(f"\n{sum(1 for al,s in S1_2.items() if False) or 0} of five ...  "
      f"{total_hits} exact matches in total")

print("\n=== partial check: does at least the X0 column match? ===")
print("  %-18s %8s %-24s %s" % ("judge", "S1 X0", "closest value", "combination"))
for al, want in S1_1_X0.items():
    best = None
    for p in files_for(al):
        for rule in ("one", "pair"):
            for drop in (True, False):
                for filt in (True, False):
                    g = tally(p, rule, drop, filt)
                    e = abs(g[0] - want)
                    if best is None or e < best[0]:
                        best = (e, g[0], rule, drop, filt, p)
    print("  %-18s %8.4f %-24s %s" %
          (al, want, f"{best[1]:.4f} (diff {best[0]:.4f})",
           f"{best[2]} 273{' excluded' if best[3] else ' included'} "
           f"filter {'O' if best[4] else 'X'} {os.path.dirname(best[5])}"))
