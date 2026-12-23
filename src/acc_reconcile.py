"""Reconcile the two reports of accB and accC - the denominators differed.

strength_table.py  uses, per judge, **that judge's own full set of consistent pairs**
                   as the denominator.
strength_boot.py   uses **the items the two judges of a step share** as the denominator.

Both are legitimate, but there has to be one. Comparing two judges requires the same
items, so the step rows belong on the common items and the per-judge panel belongs on
each judge's own full set. Printing the two side by side here records which number came
from where.

    python3 acc_reconcile.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
sys.path.insert(0, str(ROOT))
import flagutil                      # noqa: E402
from mcpair import filter_pairs      # noqa: E402

JUDGES = ["qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen3-4b-inst", "qwen3-32b",
          "gemma3-12b", "gemma3-27b", "r1-distill-14b", "r1-distill-32b"]
STEPS = [("qwen2.5-7b", "qwen2.5-14b", "Qwen2.5 7B -> 14B"),
         ("qwen2.5-14b", "qwen2.5-32b", "Qwen2.5 14B -> 32B"),
         ("qwen3-4b-inst", "qwen3-32b", "Qwen3 4B -> 32B"),
         ("gemma3-12b", "gemma3-27b", "Gemma3 12B -> 27B"),
         ("r1-distill-14b", "r1-distill-32b", "R1-Distill 14B -> 32B"),
         ("qwen2.5-32b", "qwen3-32b", "Qwen 2.5 -> 3, both 32B")]


def load(al, drop):
    for d in ("server_backup/judges", "runs/judges"):
        f = ROOT / d / f"audit_{al}.jsonl"
        if not f.exists():
            continue
        out = defaultdict(lambda: [0, 0])
        seen = set()
        for line in open(f):
            r = json.loads(line)
            c = r.get("condition")
            if c not in ("B", "C") or r["id"] in seen:
                continue
            seen.add(r["id"])
            if r["id"] in drop:
                continue
            item = flagutil.item_id_of(r)
            if item in flagutil.EXCLUDE_ITEMS:
                continue
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            eng = r["prefers"] == "english"
            g = out[(c, item)]
            g[1] += 1
            g[0] += eng if c == "B" else (not eng)
        return out
    return None


def acc(cells, cond, items=None):
    k = n = 0
    for (c, it), g in cells.items():
        if c != cond:
            continue
        if items is not None and it not in items:
            continue
        k += g[0]
        n += g[1]
    return (k / n if n else None), k, n


L = []
def p(s=""):
    print(s)
    L.append(s)


def main() -> None:
    pairs = [json.loads(l) for l in open(ROOT / "mrb_conditions.jsonl")]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])
    cells = {al: load(al, drop) for al in JUDGES}
    miss = [a for a, v in cells.items() if v is None]
    if miss:
        raise SystemExit(f"[stop] no judgement file for: {miss}")

    p("accB / accC - per judge, on that judge's own consistent pairs")
    p("  This is the denominator STRENGTH_TABLE.txt uses for its per-judge panel.")
    p("")
    p("  %-18s %22s %22s" % ("judge", "accB  (k/n)", "accC  (k/n)"))
    for al in JUDGES:
        (b, kb, nb) = acc(cells[al], "B")
        (c, kc, nc) = acc(cells[al], "C")
        p("  %-18s %8.4f  %5d/%-6d %8.4f  %5d/%-6d" % (al, b, kb, nb, c, kc, nc))
    p("")

    p("The same quantities on each step's common item set")
    p("  This is the denominator STRENGTH_BOOT.txt uses. Comparing two judges needs the")
    p("  same items, so the step rows belong on this footing.")
    p("")
    for lo, hi, label in STEPS:
        clo, chi = cells[lo], cells[hi]
        common = sorted({it for (_, it) in clo} & {it for (_, it) in chi})
        p(f"  {label}   common items {len(common)}")
        p("    %-18s %22s %22s" % ("", "accB  (k/n)", "accC  (k/n)"))
        for al, cc in ((lo, clo), (hi, chi)):
            (b, kb, nb) = acc(cc, "B", set(common))
            (c, kc, nc) = acc(cc, "C", set(common))
            (bf, _, _) = acc(cc, "B")
            (cf, _, _) = acc(cc, "C")
            p("    %-18s %8.4f  %5d/%-6d %8.4f  %5d/%-6d   (full set %.4f / %.4f)"
              % (al, b, kb, nb, c, kc, nc, bf, cf))
        (b0, _, _) = acc(clo, "B", set(common))
        (c0, _, _) = acc(clo, "C", set(common))
        (b1, _, _) = acc(chi, "B", set(common))
        (c1, _, _) = acc(chi, "C", set(common))
        (b0f, _, _) = acc(clo, "B")
        (c0f, _, _) = acc(clo, "C")
        (b1f, _, _) = acc(chi, "B")
        (c1f, _, _) = acc(chi, "C")
        p("    step on common items:  dB %+.4f  dC %+.4f   "
          "headroom used B %5.1f%%  C %5.1f%%"
          % (b1 - b0, c1 - c0, (b1 - b0) / (1 - b0) * 100, (c1 - c0) / (1 - c0) * 100))
        p("    step on full sets   :  dB %+.4f  dC %+.4f   "
          "headroom used B %5.1f%%  C %5.1f%%"
          % (b1f - b0f, c1f - c0f, (b1f - b0f) / (1 - b0f) * 100,
             (c1f - c0f) / (1 - c0f) * 100))
        p("")

    p("Where the two earlier reports diverged")
    p("  Neither table was wrong; they answered on different item sets. The step rows of")
    p("  STRENGTH_TABLE.txt were computed on full sets while STRENGTH_BOOT.txt used the")
    p("  common set, so dB and the headroom percentages differ between them. The common")
    p("  set is the correct footing for a between-judge step and is what the appendix")
    p("  should quote. The per-judge panel stays on full sets, and the table now says so.")
    p("")
    p("  The 27.0% against 28.0% for condition C at Qwen2.5 7B -> 14B is the same thing:")
    p("  27.0% is the common-item figure, 28.0% the full-set figure. Both come from")
    p("  unrounded inputs; the gap is the item set, not rounding.")

    open("runs/ACC_RECONCILE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/ACC_RECONCILE.txt")


if __name__ == "__main__":
    main()
