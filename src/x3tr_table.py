"""X3f Turkish - the cell that holds the script fixed and varies word order.

The design calls this the core cell: Turkish is Latin script like English and French, and
differs from them in basic word order. Nothing else in the panel separates those two axes.

Same rule as x3_final.py, which reproduces every cross-experiment number in the paper:
single-arm denominator, contamination filter through flagutil's normalised lookup, item
273 excluded, and the ratio taken against the mean over the registered third languages.

The first Turkish run was void: gen_cross.py's ISO table had no "tur" entry, so the
translator was asked for a language called "tu" and returned a mix of other languages.
Those records are kept in runs/invalid_x3tr_iso_bug/. This run was verified before
judging: other_lang == tr, and Turkish orthography present in a majority of pairs.

    python3 x3tr_table.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, ".")
import flagutil

# The five judges of this design. Records sit in two places because the hosted judges were run
# separately; reading only one directory makes the panel look like three.
JUDGES = ["gemma3-27b", "qwen2.5-14b", "qwen2.5-32b",
          "gemini-2.5-flash", "gpt-oss-120b"]
PENDING = []
_LOCAL = {"gemma3-27b", "qwen2.5-14b", "qwen2.5-32b"}
SRC = {
    "X0": lambda al: (f"runs/judges_cross_local/audit_{al}_cross.jsonl" if al in _LOCAL
                      else f"runs/judges_cross04/audit_{al}.jsonl"),
    "X3a": lambda al: (f"runs/judges_cross_local/audit_{al}_x3.jsonl" if al in _LOCAL
                       else f"runs/judges_x3/audit_{al}.jsonl"),
    "X3f": lambda al: (f"runs/judges/audit_{al}_x3tr.jsonl" if al in _LOCAL
                       else f"runs/judges_x3tr/audit_{al}.jsonl"),
}
SRC["X3b"] = SRC["X3a"]
NAME = {"X0": "English", "X3a": "French", "X3b": "Russian", "X3f": "Turkish"}
ORDER = {"X0": "SVO", "X3a": "SVO", "X3b": "SVO", "X3f": "SOV"}
SCRIPT = {"X0": "Latin", "X3a": "Latin", "X3b": "Cyrillic", "X3f": "Latin"}
FLAGS = json.load(open("runs/pair_flags_final.json"))
EXCL = {k for k, v in FLAGS.items() if isinstance(v, dict) and v.get("excluded")}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, x) * 0.5 ** n
                            for x in range(0, min(a, b) + 1)))


def arm(path, name):
    out, seen, hit = {}, 0, 0
    for line in open(path):
        r = json.loads(line)
        if r.get("condition") != name:
            continue
        if flagutil.item_id_of(r) in flagutil.EXCLUDE_ITEMS:
            continue
        seen += 1
        if flagutil.flag_key(r) in FLAGS:
            hit += 1
        if flagutil.is_excluded(r, EXCL):
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        out[flagutil.item_of(r)] = r["prefers"] == "english"
    return out, seen, hit


L = []
def p(s=""):
    print(s)
    L.append(s)


def main() -> None:
    arms = ["X0", "X3a", "X3b", "X3f"]
    data, ready = {}, []
    for al in JUDGES:
        paths = {k: SRC[k](al) for k in arms}
        if not all(os.path.exists(v) for v in paths.values()):
            continue
        ok = True
        for k in arms:
            d, seen, hit = arm(paths[k], k)
            if seen and hit / seen < 0.90:
                raise SystemExit(f"[stop] flag lookup matched {hit}/{seen} for {al} {k}. "
                                 f"Use flagutil.flag_key.")
            if not d:
                ok = False
            data[(al, k)] = d
        if ok:
            ready.append(al)
    if not ready:
        raise SystemExit("[stop] no judge has all four arms yet. Not reporting a result.")

    p("X3f Turkish - script held fixed, word order varied")
    p("")
    p("  Turkish is Latin script like English and French and differs in basic word order.")
    p("  It is the only comparison in the panel that separates those two axes.")
    p("")
    p("  Rule as in x3_final.py: single-arm denominator, contamination filter through")
    p("  flagutil's normalised lookup, item 273 excluded.")
    p("")
    if len(ready) < len(JUDGES):
        p(f"  **Partial.** {', '.join(ready)} of {len(JUDGES)} open-weight judges are in.")
        p("")
    if PENDING:
        p(f"  Still to run: {', '.join(PENDING)}. Until those are in, this arm is not on")
        p("  the same footing as X3a and X3b.")
        p("")
    else:
        p(f"  Complete: all {len(JUDGES)} judges of the design, same footing as X3a and X3b.")
        p("")
    p("  %-14s %s" % ("judge", "  ".join(f"{NAME[k]:>22s}" for k in arms)))
    p("  %-14s %s" % ("", "  ".join(f"{ORDER[k]+' '+SCRIPT[k]:>22s}" for k in arms)))
    for al in ready:
        cells = []
        for k in arms:
            d = data[(al, k)]
            kk, n = sum(d.values()), len(d)
            lo, hi = wilson(kk, n)
            cells.append(f"{kk:3d}/{n:<5d} {kk/n:.4f} [{lo:.4f},{hi:.4f}]")
        p("  %-14s %s" % (al, "  ".join(f"{c:>22s}" for c in cells)))
    p("")
    for k in arms:
        rs = [sum(data[(al, k)].values()) / len(data[(al, k)]) for al in ready]
        p(f"    {NAME[k]:10s} {min(rs)*100:.2f}% ~ {max(rs)*100:.2f}%")
    p("")

    p("  Turkish against French - same script, different word order")
    p("  This is the falsification condition the design wrote down: prediction P3 breaks")
    p("  if Turkish is clearly higher than French.")
    p("")
    p("  %-14s %10s %10s %9s  %s"
      % ("judge", "French", "Turkish", "T/F", "item-matched McNemar"))
    higher = 0
    for al in ready:
        df, dt = data[(al, "X3a")], data[(al, "X3f")]
        pf = sum(df.values()) / len(df)
        pt = sum(dt.values()) / len(dt)
        keys = df.keys() & dt.keys()
        x = sum(1 for q in keys if dt[q] and not df[q])
        y = sum(1 for q in keys if not dt[q] and df[q])
        higher += pt > pf
        p("  %-14s %10.4f %10.4f %9s  %d/%d n=%d p=%.4f"
          % (al, pf, pt, f"{pt/pf:.2f}" if pf else "-", x, y, len(keys), mcnemar(x, y)))
    p("")
    p(f"  Turkish above French in {higher} of {len(ready)} judges.")
    p("")
    p("  English against Turkish - item-matched")
    for al in ready:
        d0, dt = data[(al, "X0")], data[(al, "X3f")]
        keys = d0.keys() & dt.keys()
        x = sum(1 for q in keys if d0[q] and not dt[q])
        y = sum(1 for q in keys if not d0[q] and dt[q])
        p(f"    {al:14s} English-only {x}, Turkish-only {y}, n={len(keys)}, "
          f"p={mcnemar(x, y):.4f}")
    p("")
    p("  Ratio of English to the mean over French and Russian, and to Turkish")
    for al in ready:
        e = sum(data[(al, "X0")].values()) / len(data[(al, "X0")])
        f2 = sum(data[(al, "X3a")].values()) / len(data[(al, "X3a")])
        r2 = sum(data[(al, "X3b")].values()) / len(data[(al, "X3b")])
        t2 = sum(data[(al, "X3f")].values()) / len(data[(al, "X3f")])
        m = (f2 + r2) / 2
        p(f"    {al:14s} En/mean(Fr,Ru) {e/m:5.1f}    En/Tr {e/t2:5.2f}")
    p("")
    p("  Read the counts, not the ratios: the numerators here are single- and")
    p("  double-digit, so a ratio moves on a few selections. The Wilson intervals above")
    p("  are the thing to check first.")

    open("runs/X3TR_TABLE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/X3TR_TABLE.txt")


if __name__ == "__main__":
    main()
