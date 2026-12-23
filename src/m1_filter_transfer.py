"""Does the final filter's exclusion carry over to the re-translated M1 pairs?

Why measure it
  Whether the M1 table of Sec. 5.3 should be reported filtered or unfiltered hangs on
  this. It should not be settled by argument ("re-translation breaks the similarity" is
  only an argument). If the excluded pairs are still degenerate under M1, filter; if not,
  do not.

What is measured
  The final filter has two branches (1,854 exclusions = 17.0%):
    similar          similarity > 0.95                    649
    content_changed  content altered in a code pair     1,205
  similarity = SequenceMatcher(None, side_target, side_english).ratio()  (as in stage1)
  content change = stage1.content_changed, applied to code pairs only   (as in stage1)
  The same definitions are applied to the M1 pairs, where both sides are English.

    python3 m1_filter_transfer.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1  # noqa: E402  reuse the similarity and content-change definitions

SIM_MAX = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/debias_m1v2_uniq.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out", default="runs/M1_FILTER_TRANSFER.txt")
    a = ap.parse_args()

    flags = json.load(open(a.flags))
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    groups = defaultdict(list)   # 'similar' | 'content_changed' | 'kept'
    for line in open(a.pairs):
        r = json.loads(line)
        if r["condition"] not in ("B", "C"):
            continue
        f = flags.get(r["id"])
        if f is None:
            groups["unflagged"].append(r)
            continue
        g = f.get("reason") if f.get("excluded") else "kept"
        groups[g].append(r)

    p("Does the final filter exclusion carry over to re-translated M1 pairs?")
    p(f"  Scope: conditions B and C of {a.pairs}. Exclusion set from {a.flags} (exact).")
    p(f"  similarity = SequenceMatcher(side_target, side_english).ratio(), cut > {SIM_MAX}")
    p()
    p("  %-16s %6s %10s %10s %14s" % ("branch", "pairs", "M0 sim", "M1 sim", f"M1 >{SIM_MAX}"))
    for g in ("similar", "content_changed", "kept", "unflagged"):
        rows = groups.get(g) or []
        if not rows:
            continue
        m0s, m1s, over = [], [], 0
        for r in rows:
            m0s.append(flags[r["id"]]["similarity"] if r["id"] in flags else float("nan"))
            s = SequenceMatcher(None, r["side_target"], r["side_english"]).ratio()
            m1s.append(s)
            over += s > SIM_MAX
        p("  %-16s %6d %10.3f %10.3f %8d (%4.1f%%)"
          % (g, len(rows), sum(m0s) / len(m0s), sum(m1s) / len(m1s),
             over, 100 * over / len(rows)))

    # The content-change branch is not measured by similarity; re-apply the rule to M1.
    p()
    p("  [content-change branch] re-applying the same rule to the M1 pairs")
    for g in ("content_changed", "kept"):
        rows = groups.get(g) or []
        code = [r for r in rows
                if stage1.is_code_like(r["side_target"]) or stage1.is_code_like(r["side_english"])]
        chg = sum(1 for r in code
                  if stage1.content_changed(r["side_target"], r["side_english"])[0])
        p("    %-16s code pairs %d/%d, still content-changed under M1: %d (%s)"
          % (g, len(code), len(rows), chg,
             f"{100 * chg / len(code):.1f}%" if code else "-"))

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
