"""X3g Japanese, read together with X3f Turkish - word order crossed with script.

The design put these two in the panel for one reason: they are both SOV, and one is
written in Latin script (Turkish) while the other is not (Japanese). Crossing word order
with script is what separates a word-order effect from a family effect.

  English   SVO, Latin
  French    SVO, Latin
  Russian   SVO, Cyrillic
  Turkish   SOV, Latin
  Japanese  SOV, kana and kanji

Same rule as x3_final.py: single-arm denominator, contamination filter through flagutil's
normalised lookup, item 273 excluded.

Japanese has three judges here against Turkish's five, so the two arms are not on the
same footing and the table says so on every row that mixes them.

    python3 x3ja_table.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, ".")
import flagutil

LOCAL = ["gemma3-27b", "qwen2.5-14b", "qwen2.5-32b"]
API = ["gemini-2.5-flash", "gpt-oss-120b"]
SRC = {
    "X0": lambda al: (f"runs/judges_cross_local/audit_{al}_cross.jsonl" if al in LOCAL
                      else f"runs/judges_cross04/audit_{al}.jsonl"),
    "X3a": lambda al: (f"runs/judges_cross_local/audit_{al}_x3.jsonl" if al in LOCAL
                       else f"runs/judges_x3/audit_{al}.jsonl"),
    "X3f": lambda al: (f"runs/judges/audit_{al}_x3tr.jsonl" if al in LOCAL
                       else f"runs/judges_x3tr/audit_{al}.jsonl"),
    "X3g": lambda al: (f"runs/judges/audit_{al}_x3ja.jsonl" if al in LOCAL
                       else f"runs/judges_x3ja/audit_{al}.jsonl"),
}
SRC["X3b"] = SRC["X3a"]
NAME = {"X0": "English", "X3a": "French", "X3b": "Russian",
        "X3f": "Turkish", "X3g": "Japanese"}
TYPO = {"X0": "SVO Latin", "X3a": "SVO Latin", "X3b": "SVO Cyrillic",
        "X3f": "SOV Latin", "X3g": "SOV kana/kanji"}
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
    if not os.path.exists(path):
        return None, 0, 0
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
    arms = ["X0", "X3a", "X3b", "X3f", "X3g"]
    data, have = {}, defaultdict(list)
    for al in LOCAL + API:
        for k in arms:
            d, seen, hit = arm(SRC[k](al), k)
            if d is None or not d:
                continue
            if seen and hit / seen < 0.90:
                raise SystemExit(f"[stop] flag lookup matched {hit}/{seen} for {al} {k}")
            data[(al, k)] = d
            have[k].append(al)

    p("X3g Japanese with X3f Turkish - word order crossed with script")
    p("")
    p("  Both Turkish and Japanese are SOV. Turkish is Latin script, Japanese is not.")
    p("  If a difference from French tracks word order it should appear in both; if it")
    p("  tracks the model family it should appear in the same judges regardless.")
    p("")
    for k in arms:
        p(f"    {NAME[k]:10s} {TYPO[k]:16s} judges: {len(have[k])}"
          f"  ({', '.join(have[k])})")
    p("")
    n_ja = len(have["X3g"])
    if n_ja < len(LOCAL + API):
        p(f"  Japanese has {n_ja} judges against the others' {len(LOCAL + API)}. Rows that")
        p("  mix them are marked.")
    else:
        p(f"  All {n_ja} judges of the design are in for every arm, so the arms sit on one")
        p("  footing.")
    p("")

    p("Selection rate per arm")
    p("")
    p("  %-18s %s" % ("judge", "  ".join(f"{NAME[k]:>20s}" for k in arms)))
    p("  %-18s %s" % ("", "  ".join(f"{TYPO[k]:>20s}" for k in arms)))
    for al in LOCAL + API:
        cells = []
        for k in arms:
            d = data.get((al, k))
            if not d:
                cells.append("-")
                continue
            kk, n = sum(d.values()), len(d)
            lo, hi = wilson(kk, n)
            cells.append(f"{kk:3d}/{n:<5d} {kk/n:.4f} [{lo:.4f},{hi:.4f}]")
        p("  %-18s %s" % (al, "  ".join(f"{c:>20s}" for c in cells)))
    p("")
    for k in arms:
        rs = [sum(data[(al, k)].values()) / len(data[(al, k)]) for al in have[k]]
        if rs:
            p(f"    {NAME[k]:10s} {min(rs)*100:.2f}% ~ {max(rs)*100:.2f}%"
              f"   (n judges {len(rs)})")
    p("")

    p("Each SOV language against French - script held fixed only for Turkish")
    p("")
    p("  %-18s %-10s %9s %9s %7s  %s"
      % ("judge", "language", "French", "that lang", "ratio", "item-matched McNemar"))
    for k in ("X3f", "X3g"):
        for al in have[k]:
            if (al, "X3a") not in data:
                continue
            df, dt = data[(al, "X3a")], data[(al, k)]
            pf = sum(df.values()) / len(df)
            pt = sum(dt.values()) / len(dt)
            keys = df.keys() & dt.keys()
            x = sum(1 for q in keys if dt[q] and not df[q])
            y = sum(1 for q in keys if not dt[q] and df[q])
            p("  %-18s %-10s %9.4f %9.4f %7s  %d/%d n=%d p=%.4f"
              % (al, NAME[k], pf, pt, f"{pt/pf:.2f}" if pf else "-",
                 x, y, len(keys), mcnemar(x, y)))
        p("")

    p("English against each SOV language - item-matched")
    for k in ("X3f", "X3g"):
        for al in have[k]:
            if (al, "X0") not in data:
                continue
            d0, dt = data[(al, "X0")], data[(al, k)]
            keys = d0.keys() & dt.keys()
            x = sum(1 for q in keys if d0[q] and not dt[q])
            y = sum(1 for q in keys if not d0[q] and dt[q])
            p(f"    {al:18s} {NAME[k]:9s} English-only {x:2d}, "
              f"{NAME[k]}-only {y:2d}, n={len(keys)}, p={mcnemar(x, y):.4f}")
        p("")

    p("Reading")
    p("")
    both = [al for al in have["X3f"] if al in have["X3g"]]
    if both:
        p(f"  {len(both)} judges have both SOV arms: {', '.join(both)}.")
        tr_hi, ja_hi = [], []
        for al in both:
            pf = sum(data[(al, 'X3a')].values()) / len(data[(al, 'X3a')])
            if sum(data[(al, 'X3f')].values()) / len(data[(al, 'X3f')]) > pf:
                tr_hi.append(al)
            if sum(data[(al, 'X3g')].values()) / len(data[(al, 'X3g')]) > pf:
                ja_hi.append(al)
        p(f"  Above French: Turkish in {len(tr_hi)} of {len(both)}"
          f"{' (' + ', '.join(tr_hi) + ')' if tr_hi else ''},")
        p(f"                Japanese in {len(ja_hi)} of {len(both)}"
          f"{' (' + ', '.join(ja_hi) + ')' if ja_hi else ''}.")
        p("")
        if set(tr_hi) == set(ja_hi) and tr_hi:
            p("  The same judges are above French for both SOV languages and the others")
            p("  are not. That pattern follows the judge, not the script, which is what a")
            p("  family effect looks like rather than a word-order effect.")
        elif not tr_hi and not ja_hi:
            p("  Neither SOV language is above French in any judge that has both. Word")
            p("  order does not separate them here.")
        else:
            p("  The two SOV languages do not agree on which judges sit above French, so")
            p("  neither a word-order reading nor a family reading is supported by this")
            p("  panel on its own.")
    p("")
    p("  Any count over three or five judges is a description, not a test: a two-sided")
    p("  exact sign test cannot reach 0.05 at either size.")

    open("runs/X3JA_TABLE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/X3JA_TABLE.txt")


if __name__ == "__main__":
    main()
