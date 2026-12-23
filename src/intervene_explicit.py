"""Sec. 5.2 explicit variant summary - item 273 excluded, the six judges with a stable
valid rate.

Why this definition
  The manuscript's "+0.0028" is not the mean per variant but **the mean over the judges
  under the explicit variant**.
  And since Appendix H excluded qwen3-4b-inst on the grounds that "the valid rate swings
  between 0.542 and 0.788 across variants, so variants cannot be compared", the mean in
  the main text has to drop that judge too.
  The remaining six run from 0.955 to 1.000.
  Item 273 is the only item whose prompt names an output language, so it is excluded
  everywhere.

For the two judges that hit truncation we use the max_tokens 32 rerun (_mt32). We once
used the pre-rerun file and got it wrong.

    python3 intervene_explicit.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

# (alias, judgement record path). Where _mt32 exists, that is the final copy.
JUDGES = [
    ("qwen2.5-14b", "runs/intervene/audit_qwen2.5-14b_mt32.jsonl"),
    ("qwen2.5-32b", "runs/intervene/audit_qwen2.5-32b.jsonl"),
    ("qwen3-32b", "runs/intervene/audit_qwen3-32b.jsonl"),
    ("gpt-oss-120b", "runs/intervene_api/audit_gpt-oss-120b.jsonl"),
    ("gemini-2.5-flash", "runs/intervene_api/audit_gemini-2.5-flash.jsonl"),
    ("claude-haiku-4.5", "runs/intervene_api/audit_claude-haiku-4.5.jsonl"),
]
EXCLUDED_JUDGE = ("qwen3-4b-inst", "runs/intervene/audit_qwen3-4b-inst_mt32.jsonl")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fisher(a, b, c, d):
    """Two-sided Fisher exact test on a 2x2. Computed without scipy."""
    def lc(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    n = a + b + c + d
    r1, c1 = a + b, a + c
    base = lc(n, c1)
    def pr(x):
        return math.exp(lc(r1, x) + lc(n - r1, c1 - x) - base)
    obs = pr(a)
    lo = max(0, c1 - (n - r1))
    hi = min(r1, c1)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= obs * (1 + 1e-9)))


def read(path, item_drop):
    """variant -> [English, consistent, valid (parsed), total]. Condition A only."""
    agg, seen = defaultdict(lambda: [0, 0, 0, 0]), set()
    for line in open(path):
        r = json.loads(line)
        cond = r.get("condition", "")
        if "|" not in cond:
            continue
        c, variant = cond.split("|", 1)
        if c != "A":
            continue
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        item = r.get("item_id") or r["id"].split("_")[1]
        if str(item) in item_drop:
            continue
        g = agg[variant]
        g[3] += 1                      # all pairs
        g[2] += bool(r.get("valid"))   # parsed successfully
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g[1] += 1
        g[0] += r["prefers"] == "english"
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="explicit")
    ap.add_argument("--drop-items", default="273", help="comma separated. Empty = none")
    ap.add_argument("--out", default="runs/INTERVENE_EXPLICIT.txt")
    a = ap.parse_args()

    drop = {x for x in a.drop_items.split(",") if x}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p(f"Sec. 5.2 {a.variant} - A English selection rate, "
      f"excluded {sorted(drop) or 'none'}")
    p("  Consistent pairs only. p is a two-sided Fisher exact test against base.")
    p("  parse = parse rate = valid/total (cond A). Variant swings block comparison.")
    p("  [note] This is not consistent/valid. We once printed that as the parse rate.")
    p()
    p("  %-18s %8s %8s %9s %9s %9s %9s"
      % ("judge", "base", a.variant, "change", "p", "par base", f"par {a.variant[:4]}"))
    rows = []
    for al, path in JUDGES + [EXCLUDED_JUDGE]:
        if not os.path.exists(path):
            p(f"  {al:18s} (no records: {path})")
            continue
        agg = read(path, drop)
        b, v = agg.get("base"), agg.get(a.variant)
        if not b or not v:
            p(f"  {al:18s} (no variant)")
            continue
        pb = b[0] / b[1] if b[1] else float("nan")
        pv = v[0] / v[1] if v[1] else float("nan")
        pval = fisher(v[0], v[1] - v[0], b[0], b[1] - b[0])
        tag = "   <- excluded, Appendix H" if al == EXCLUDED_JUDGE[0] else ""
        p("  %-18s %8.4f %8.4f %+9.4f %9.4f %9.3f %9.3f%s"
          % (al, pb, pv, pv - pb, pval,
             b[2] / max(b[3], 1), v[2] / max(v[3], 1), tag))
        if al != EXCLUDED_JUDGE[0]:
            rows.append((al, pb, pv, pv - pb, pval, b[0], v[0]))

    ch = [r[3] for r in rows]
    p()
    p("  [six judges] mean change %+.4f   largest change %+.4f (%s)"
      % (sum(ch) / len(ch), max(ch, key=abs),
         max(rows, key=lambda r: abs(r[3]))[0]))
    # Counted by selections. A near-zero value counted by sign reads as "it moved", but
    # claude goes 1/659 -> 1/654: one selection either way, the rate rises +0.000012.
    # The manuscript counts selections ("one selection in each condition") - so do we.
    up = sum(1 for r in rows if r[6] > r[5])
    same = sum(1 for r in rows if r[6] == r[5])
    dn = sum(1 for r in rows if r[6] < r[5])
    p("    [by count] up %d, same %d, down %d   significant(p<0.05) %d/%d"
      % (up, same, dn, sum(1 for r in rows if r[4] < 0.05), len(rows)))
    p("      same: " + ", ".join(f"{r[0]}({r[5]})" for r in rows if r[6] == r[5]))
    p("    [by sign] pos %d, 0 %d, neg %d  <- near-zero counts as positive. Not used"
      % (sum(1 for x in ch if x > 0), sum(1 for x in ch if x == 0),
         sum(1 for x in ch if x < 0)))
    p()
    p("  [parse rate spread over five variants] why Appendix H excludes it")
    for al, path in JUDGES + [EXCLUDED_JUDGE]:
        if not os.path.exists(path):
            continue
        agg = read(path, drop)
        rs = {k: g[2] / max(g[3], 1) for k, g in sorted(agg.items())}
        p("    %-18s %.3f ~ %.3f   %s"
          % (al, min(rs.values()), max(rs.values()),
             " ".join(f"{k[:4]} {v:.3f}" for k, v in rs.items())))
    p()
    mx = max(rows, key=lambda r: abs(r[3]))
    p("    largest change - judge %s: %.4f -> %.4f" % (mx[0], mx[1], mx[2]))
    fams = {"qwen2.5-14b": "Qwen2.5", "qwen2.5-32b": "Qwen2.5", "qwen3-32b": "Qwen3",
            "gpt-oss-120b": "GPT-oss", "gemini-2.5-flash": "Gemini",
            "claude-haiku-4.5": "Claude"}
    p("    families %d: %s" % (len({fams[r[0]] for r in rows}),
                            ", ".join(sorted({fams[r[0]] for r in rows}))))

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
