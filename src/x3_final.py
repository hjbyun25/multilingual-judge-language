"""Canonical script for the cross-experiment numbers in Sec. 4.3, Figure 2, abstract.

What went missing was not the numbers but this script. S1_X3_FINAL.txt and
S5_X3_SIGN.txt differ from the values the paper used and do not reproduce. Every value
in the paper reproduces under the rules below.

Rules - what the paper actually used
  denominator  **Single arm.** Each arm uses the items that are order-consistent in
               that arm as its denominator. No intersection is taken across arms.
  filter       The contamination filter is looked up **through flagutil.flag_key()**.
               The filter is a property of the response pair, so it is independent of
               the condition, and that function normalises the condition suffix to _A
               before looking up.
               **Never look up by the raw id.** Use an X-arm id (ar_1041_X3a) directly
               as the key and the match count is 0, and the numbers come out with the
               filter missing entirely. That mistake cost a day, and the
               flagutil.py docstring already held three instances of the same case.
  item         273 excluded (the only item that specifies an output language)
  ratio        English divided by **the mean over the third languages**. Not French
               and Russian divided separately.

The paired tests stand on different ground
  Item-paired McNemar needs the same item present in both arms, so it needs the
  intersection. Its denominator differs from the single-arm rates above. **Do not put
  them side by side on one line.** Keep them in separate sections.

No test is run for English against the third languages
  English's lowest (0.7%) is above French's highest (0.37%) and Russian's highest
  (0.24%). The ranges do not overlap, so no test is needed. A sign test has a minimum
  p of 0.0625 in any case, so even five out of five in the same direction cannot reach
  0.05.

    python3 x3_final.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, ".")
import flagutil

JUDGES = ["gemma3-27b", "qwen2.5-14b", "qwen2.5-32b",
          "gemini-2.5-flash", "gpt-oss-120b"]

# Which file each arm is in. The path depends on the judge - read only one directory
# and the panel looks like three judges, which is exactly what we once counted.
SRC = {
    "X3a": {"gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_x3.jsonl",
            "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_x3.jsonl",
            "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_x3.jsonl",
            "gemini-2.5-flash": "runs/judges_x3/audit_gemini-2.5-flash.jsonl",
            "gpt-oss-120b": "runs/judges_x3/audit_gpt-oss-120b.jsonl"},
    # The English arm at substitution rate 0.4. X0 under judges_sw10x is at rate 1.0,
    # so it must not be used here.
    "X0": {"gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_cross.jsonl",
           "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_cross.jsonl",
           "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_cross.jsonl",
           "gemini-2.5-flash": "runs/judges_cross04/audit_gemini-2.5-flash.jsonl",
           "gpt-oss-120b": "runs/judges_cross04/audit_gpt-oss-120b.jsonl"},
    "X0@1": {"gemma3-27b": "runs/judges_cross_local/audit_gemma3-27b_sw10x.jsonl",
             "qwen2.5-14b": "runs/judges_cross_local/audit_qwen2.5-14b_sw10x.jsonl",
             "qwen2.5-32b": "runs/judges_cross_local/audit_qwen2.5-32b_sw10x.jsonl",
             "gemini-2.5-flash": "runs/judges_sw10x/audit_gemini-2.5-flash.jsonl",
             "gpt-oss-120b": "runs/judges_sw10x/audit_gpt-oss-120b.jsonl"},
}
SRC["X3b"] = SRC["X3a"]
SRC["X1"] = SRC["X0"]
SRC["X1@1"] = SRC["X0@1"]
ARM = {"X0@1": "X0", "X1@1": "X1"}   # the condition name as it stands in the file

FLAGS_PATH = "runs/pair_flags_final.json"


def excluded_set():
    d = json.load(open(FLAGS_PATH))
    return {k for k, v in d.items() if isinstance(v, dict) and v.get("excluded")}, d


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


def rows(path, arm, excl, flags):
    """(item key -> english side chosen). After the filter and item 273, and only the
    order-consistent ones."""
    out, seen, hit = {}, 0, 0
    for line in open(path):
        r = json.loads(line)
        if r.get("condition") != arm:
            continue
        if flagutil.item_id_of(r) in flagutil.EXCLUDE_ITEMS:
            continue
        seen += 1
        if flagutil.flag_key(r) in flags:
            hit += 1
        if flagutil.is_excluded(r, excl):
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
    excl, flags = excluded_set()
    p("Cross experiment, canonical - single-arm denominator, contamination filter "
      "(flagutil normalised lookup), item 273 excluded")
    p("  This file produces the cross-experiment numbers in Sec. 4.3, Figure 2 and "
      "the abstract.")
    p("  S1_X3_FINAL.txt and S5_X3_SIGN.txt are not the values the paper used. What "
      "follows is canonical.")
    p("")

    # Print the lookup match rate first. 0% means the key format is wrong, and the
    # numbers that come out in that state are values with the filter missing. This is
    # a reason to stop, not a warning.
    d0, seen, hit = rows(SRC["X0"]["gemma3-27b"], "X0", excl, flags)
    p(f"  [check] flag lookup matched {hit}/{seen} = {hit/seen:.1%}")
    if hit / seen < 0.90:
        raise SystemExit("[stop] the match rate is below 90%. Check that the lookup "
                         "goes through flagutil.flag_key. A raw id lookup matches 0%.")
    p("")

    specs = [("[1] substitution rate 0.4 - English substitution against "
              "third-language substitution",
              [("X0", "English"), ("X3a", "French"), ("X3b", "Russian")]),
             ("[2] substitution rate 0.4 - only the question language in English",
              [("X0", "English substitution"), ("X1", "English question")]),
             ("[3] substitution rate 1.0 - the whole response in English",
              [("X0@1", "English substitution"), ("X1@1", "English question")])]

    data = {}
    for title, arms in specs:
        p(title)
        p("")
        p("  %-18s %s" % ("judge", "  ".join(f"{lab:>24s}" for _, lab in arms)))
        for al in JUDGES:
            cells = []
            for key, _ in arms:
                d, _, _ = rows(SRC[key][al], ARM.get(key, key), excl, flags)
                k, n = sum(d.values()), len(d)
                data[(al, key)] = d
                lo, hi = wilson(k, n)
                cells.append(f"{k:4d}/{n:<5d} {k/n:.4f} [{lo:.4f},{hi:.4f}]")
            p("  %-18s %s" % (al, "  ".join(f"{c:>24s}" for c in cells)))
        p("")
        for key, lab in arms:
            rs = [sum(data[(al, key)].values()) / len(data[(al, key)]) for al in JUDGES]
            p(f"    {lab:12s} {min(rs)*100:.2f}% ~ {max(rs)*100:.2f}%")
        p("")

    # Ratio - English divided by the mean over the third languages
    p("[ratio] English divided by the mean over the third languages - the 3.6~5.8 "
      "in the paper/abstract is this definition")
    p("")
    p("  %-18s %10s %10s %10s %10s" % ("judge", "English", "French", "Russian",
                                       "En/mean"))
    mult = []
    for al in JUDGES:
        e = sum(data[(al, "X0")].values()) / len(data[(al, "X0")])
        a = sum(data[(al, "X3a")].values()) / len(data[(al, "X3a")])
        b = sum(data[(al, "X3b")].values()) / len(data[(al, "X3b")])
        m = e / ((a + b) / 2)
        mult.append(m)
        p("  %-18s %10.4f %10.4f %10.4f %10.1f" % (al, e, a, b, m))
    p(f"    range {min(mult):.1f} ~ {max(mult):.1f}")
    p("")
    p("  Ratio at substitution rate 1.0 (English question / English substitution)")
    m1 = []
    for al in JUDGES:
        e = sum(data[(al, "X0@1")].values()) / len(data[(al, "X0@1")])
        q = sum(data[(al, "X1@1")].values()) / len(data[(al, "X1@1")])
        m1.append(q / e)
    p(f"    range {min(m1):.1f} ~ {max(m1):.1f}")
    p("")

    # ---- Paired tests. Only this part has a common denominator. Do not put it on the
    # same line as the rates above. ----
    p("=" * 70)
    p("[paired tests] from here on the denominator is **common** - items that are "
      "order-consistent in both arms.")
    p("  This stands on different ground from the rates above (single-arm "
      "denominator). Do not put the two on one line.")
    p("")
    p("  %-18s %-22s %-22s %-20s" % ("judge", "English vs French",
                                     "English vs Russian", "French vs Russian"))
    for al in JUDGES:
        out = []
        for x, y in (("X0", "X3a"), ("X0", "X3b"), ("X3a", "X3b")):
            dx, dy = data[(al, x)], data[(al, y)]
            keys = dx.keys() & dy.keys()
            a = sum(1 for k in keys if dx[k] and not dy[k])
            b = sum(1 for k in keys if not dx[k] and dy[k])
            out.append(f"{a}/{b} n={len(keys)} p={mcnemar(a,b):.4f}")
        p("  %-18s %-22s %-22s %-20s" % (al, *out))
    p("")
    p("  Conversion direction - changing only the question language to English (by "
      "substitution rate)")
    for key0, key1, lab in (("X0", "X1", "0.4"), ("X0@1", "X1@1", "1.0")):
        te = to = 0
        for al in JUDGES:
            dx, dy = data[(al, key0)], data[(al, key1)]
            keys = dx.keys() & dy.keys()
            te += sum(1 for k in keys if dy[k] and not dx[k])
            to += sum(1 for k in keys if dx[k] and not dy[k])
        p(f"    substitution rate {lab}: of {te+to} conversions, {te} to the English "
          f"side ({te/(te+to)*100:.2f}%)")
    p("")
    p("[why no test is run - English against the third languages]")
    p("  English's lowest is above the highest of French/Russian. The ranges do not")
    p("  overlap, so no test is needed. A two-sided sign test over five judges has a")
    p("  minimum p of 0.0625, so no result reaches 0.05 even if all five agree.")

    open("runs/X3_FINAL.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/X3_FINAL.txt")


if __name__ == "__main__":
    main()
