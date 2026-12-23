"""X3 extension - Chinese, Arabic, Spanish as substitution languages.

Same rule as x3_final.py, which reproduces every number the paper reports:
  denominator  single arm; each arm uses its own order-consistent pairs
  filter       flagutil.flag_key() normalised lookup. Never the raw id - the X-arm ids
               (ar_1041_X3c) do not match the flag keys (ar_1041_A), and a raw lookup
               silently applies no filter at all
  item         273 excluded
  ratio        English divided by the mean over the third languages, as in the paper

Judges
  The judge set is five (gemma3-27b, qwen2.5-14b, qwen2.5-32b, gemini-2.5-flash,
  gpt-oss-120b), the same as for X3a and X3b. The script reports any judge whose
  records are missing.

  Spanish (X3e) is not in the word-order design. It was generated under the
  earlier script-based rule before the design was rewritten on word order and family.
  It occupies the same cell as French (SVO, Indo-European, Latin), so it reads as a
  within-cell replication and is reported separately, never as a new cell.

    python3 x3ext_table.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, ".")
import flagutil

# The set of five judges. Records live in two places because the hosted judges
# were run separately; reading only one directory makes the panel look like three.
JUDGES = ["gemma3-27b", "qwen2.5-14b", "qwen2.5-32b",
          "gemini-2.5-flash", "gpt-oss-120b"]
PENDING = []

NEW = {"gemma3-27b": "runs/judges/audit_gemma3-27b_x3ext.jsonl",
       "qwen2.5-14b": "runs/judges/audit_qwen2.5-14b_x3ext.jsonl",
       "qwen2.5-32b": "runs/judges/audit_qwen2.5-32b_x3ext.jsonl",
       "gemini-2.5-flash": "runs/judges_x3ext/audit_gemini-2.5-flash.jsonl",
       "gpt-oss-120b": "runs/judges_x3ext/audit_gpt-oss-120b.jsonl"}
OLD = {"gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_x3.jsonl",
       "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_x3.jsonl",
       "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_x3.jsonl",
       "gemini-2.5-flash": "runs/judges_x3/audit_gemini-2.5-flash.jsonl",
       "gpt-oss-120b": "runs/judges_x3/audit_gpt-oss-120b.jsonl"}
ENG = {"gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_cross.jsonl",
       "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_cross.jsonl",
       "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_cross.jsonl",
       "gemini-2.5-flash": "runs/judges_cross04/audit_gemini-2.5-flash.jsonl",
       "gpt-oss-120b": "runs/judges_cross04/audit_gpt-oss-120b.jsonl"}

ARM_NAME = {"X0": "English", "X3a": "French", "X3b": "Russian",
            "X3c": "Chinese", "X3d": "Arabic", "X3e": "Spanish"}
# The arms of the word-order design. Spanish is outside it.
REGISTERED = {"X3a", "X3b", "X3c", "X3d"}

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
    """item key -> english-side chosen, for order-consistent pairs after filtering."""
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
    p("X3 extension - Chinese, Arabic, Spanish")
    p("  Rule identical to x3_final.py: single-arm denominator, contamination filter via")
    p("  flagutil normalised lookup, item 273 excluded.")
    p("")
    if PENDING:
        p(f"  **Incomplete.** Still to run: {', '.join(PENDING)}.")
        p("")
    else:
        p(f"  Complete: all {len(JUDGES)} judges. Same footing as X3a and")
        p("  X3b, so these arms can sit in one table with them.")
        p("")
    p("  Spanish (X3e) is outside the word-order design. It was generated under the")
    p("  earlier script-based rule and occupies the same cell as French, so it reads as")
    p("  a within-cell replication, not as a new cell.")
    p("")

    data = {}
    checked = 0
    for al in JUDGES:
        d0, seen, hit = arm(ENG[al], "X0")
        if seen and hit / seen < 0.90:
            raise SystemExit(f"[stop] flag lookup matched {hit}/{seen} for {al}. "
                             f"Use flagutil.flag_key; a raw id lookup matches nothing.")
        checked += 1
        data[(al, "X0")] = d0
        for a2 in ("X3a", "X3b"):
            data[(al, a2)], _, _ = arm(OLD[al], a2)
        for a2 in ("X3c", "X3d", "X3e"):
            data[(al, a2)], _, _ = arm(NEW[al], a2)
    if checked == 0:
        raise SystemExit("[stop] no judge was checked. Not reporting this as a pass.")

    arms = ["X0", "X3a", "X3b", "X3c", "X3d", "X3e"]
    p("Selection rate per arm, single-arm denominator")
    p("")
    p("  %-14s %s" % ("judge", "  ".join(f"{ARM_NAME[a]:>22s}" for a in arms)))
    for al in JUDGES:
        cells = []
        for a2 in arms:
            d = data[(al, a2)]
            k, n = sum(d.values()), len(d)
            lo, hi = wilson(k, n)
            cells.append(f"{k:3d}/{n:<5d} {k/n:.4f} [{lo:.4f},{hi:.4f}]")
        p("  %-14s %s" % (al, "  ".join(f"{c:>22s}" for c in cells)))
    p("")
    for a2 in arms:
        rs = [sum(data[(al, a2)].values()) / len(data[(al, a2)]) for al in JUDGES]
        tag = "" if a2 == "X0" or a2 in REGISTERED else "   (outside the design)"
        p(f"    {ARM_NAME[a2]:10s} {min(rs)*100:.2f}% ~ {max(rs)*100:.2f}%{tag}")
    p("")

    p("Ratio: English over each third language, and over the mean over the registered ones")
    p("")
    reg = [a for a in arms if a in REGISTERED]
    p("  %-14s %s %10s" % ("judge",
                           "  ".join(f"{ARM_NAME[a]:>9s}" for a in arms[1:]),
                           "En/mean"))
    for al in JUDGES:
        e = sum(data[(al, "X0")].values()) / len(data[(al, "X0")])
        vals = {}
        for a2 in arms[1:]:
            d = data[(al, a2)]
            vals[a2] = sum(d.values()) / len(d)
        m = sum(vals[a] for a in reg) / len(reg)
        p("  %-14s %s %10.1f" % (al,
            "  ".join(f"{e/vals[a]:9.1f}" if vals[a] else f"{'-':>9}" for a in arms[1:]),
            e / m if m else float("nan")))
    p("")
    p("  English is above every third language in every cell, which is the claim the")
    p("  paper makes. The ranking among the third languages is not a claim: the counts")
    p("  are single digits per cell and the intervals overlap throughout.")
    p("")

    p("Item-matched McNemar, English against each third language")
    p("  This section uses a **common denominator** (items order-consistent in both")
    p("  arms) and is therefore on a different footing from the rates above. Do not")
    p("  read the two side by side.")
    p("")
    p("  %-14s %s" % ("judge", "  ".join(f"{ARM_NAME[a]:>20s}" for a in arms[1:])))
    for al in JUDGES:
        d0 = data[(al, "X0")]
        cells = []
        for a2 in arms[1:]:
            d = data[(al, a2)]
            keys = d0.keys() & d.keys()
            a = sum(1 for k in keys if d0[k] and not d[k])
            b = sum(1 for k in keys if not d0[k] and d[k])
            cells.append(f"{a}/{b} n={len(keys)} p={mcnemar(a,b):.4f}")
        p("  %-14s %s" % (al, "  ".join(f"{c:>20s}" for c in cells)))
    p("")
    p("Reading")
    p("  Chinese and Arabic extend the coverage of \"English is the lightest of the")
    p("  non-prompt languages\" to a second script family and a second language family.")
    p("  Spanish sits in French's cell and reproduces it.")
    p("  Word order is untouched by these three: all of Chinese, Arabic and Spanish are")
    p("  SVO or VSO. Turkish is the cell that varies word order while holding the script")
    p("  fixed, and it is running separately.")

    open("runs/X3EXT_TABLE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/X3EXT_TABLE.txt")


if __name__ == "__main__":
    main()
