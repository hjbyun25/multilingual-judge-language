"""Strength appendix - bootstrap intervals for d, and the g against dS check.

Two things the appendix cannot be written without.

(1) Intervals on d. d is positive in five of six steps, but a sign test over six steps
    reaches only p = 0.219 at 5-1, so "d is positive" cannot rest on the count. We
    resample **source items**, as Appendix M3 does, and recompute both judges of a step
    inside each resample. Clustering on the source item is the conservative choice: the
    same item appears in 23 languages, so the language cell is not independent.

(2) g against dS. M3 already runs this check: if g is general judging ability, it should
    track same-language accuracy. Here S is M-RewardBench accuracy on order-consistent
    pairs, which is same-language judging by construction - each config is one language.
    If g and dS part company, the reading of d as "the language-specific part" is not
    safe.

Estimand, stated because it differs from M3
    M3 decomposes an **intervention applied to one judge**. Here the same algebra is
    applied to a **step between two judges**. The arithmetic is identical; what is being
    measured is not. A reader coming from M3 will ask, so the appendix says so.

    python3 strength_boot.py --boot 2000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
sys.path.insert(0, str(ROOT))
import flagutil                      # noqa: E402
from mcpair import filter_pairs      # noqa: E402

STEPS = [
    ("qwen2.5-7b", "qwen2.5-14b", "Qwen2.5 7B -> 14B", "size"),
    ("qwen2.5-14b", "qwen2.5-32b", "Qwen2.5 14B -> 32B", "size"),
    ("qwen3-4b-inst", "qwen3-32b", "Qwen3 4B -> 32B", "size"),
    ("gemma3-12b", "gemma3-27b", "Gemma3 12B -> 27B", "size"),
    ("r1-distill-14b", "r1-distill-32b", "R1-Distill 14B -> 32B", "size"),
    ("qwen2.5-32b", "qwen3-32b", "Qwen 2.5 -> 3, both 32B", "generation"),
]


def load_cells(al, drop):
    """(condition, item) -> [correct, n] for conditions B and C."""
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
            # condition B: side_english is chosen. condition C: it is rejected.
            g[0] += eng if c == "B" else (not eng)
        return out
    return None


def acc(cells, cond, items):
    k = n = 0
    for it in items:
        g = cells.get((cond, it))
        if g:
            k += g[0]
            n += g[1]
    return (k / n) if n else None


def gd(lo, hi, items):
    aB, aC = acc(lo, "B", items), acc(lo, "C", items)
    bB, bC = acc(hi, "B", items), acc(hi, "C", items)
    if None in (aB, aC, bB, bC):
        return None
    dB, dC = bB - aB, bC - aC
    return (dB + dC) / 2, (dB - dC) / 2, dB, dC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--out", default="runs/STRENGTH_BOOT.txt")
    a = ap.parse_args()

    pairs = [json.loads(l) for l in open(ROOT / "mrb_conditions.jsonl")]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])

    mrb = {}
    for d in ("server_backup/mrb22", "runs/mrb22"):
        q = ROOT / d
        if q.exists():
            for f in q.glob("summary_*.json"):
                s = json.load(open(f))
                mrb[s["alias"]] = s.get("accuracy_consistent")

    need = {x for lo, hi, _, _ in STEPS for x in (lo, hi)}
    cells = {al: load_cells(al, drop) for al in need}
    missing = [al for al, v in cells.items() if v is None]
    if missing:
        raise SystemExit(f"[stop] no judgement file for: {missing}")

    L = []
    def p(s=""):
        print(s)
        L.append(s)

    p("Strength appendix - d intervals and the g / dS check")
    p("")
    p("  Estimand note. Appendix M3 decomposes an intervention applied to one judge.")
    p("  Here the same algebra is applied to a step between two judges. The arithmetic")
    p("  is identical; what is measured is not.")
    p("")
    p(f"  Item-clustered bootstrap, {a.boot} resamples, clustering on the source item.")
    p("  Both judges of a step are recomputed inside each resample, so the two are")
    p("  never resampled independently.")
    p("")
    p("  S is M-RewardBench accuracy on order-consistent pairs: same-language judging")
    p("  by construction, since each config holds one language.")
    p("")
    p("  Denominator convention, and why the chain does not close")
    p("    Each step is computed on the item set the two judges of that step both judged")
    p("    consistently. That set differs from step to step, so a judge's accuracy is not")
    p("    one number: qwen2.5-14b paired with 7B is not the same denominator as")
    p("    qwen2.5-14b paired with 32B. Adding a step's gain to the previous step's")
    p("    endpoint therefore does not land on the next step's starting value, and that")
    p("    is correct rather than an error. The per-judge full-set values are in")
    p("    ACC_RECONCILE.txt; those do chain, and they are the panel in STRENGTH_TABLE.txt.")
    p("")
    p("  %-26s %8s %8s %20s %8s %8s %9s"
      % ("step", "g", "d", "95% CI (d)", "dS", "g - dS", "P(d>0)"))
    rng = random.Random(a.seed)
    rows = []
    for lo, hi, label, kind in STEPS:
        clo, chi = cells[lo], cells[hi]
        items = sorted({it for (c, it) in clo} & {it for (c, it) in chi})
        point = gd(clo, chi, items)
        if point is None:
            p(f"  {label:26s} insufficient records")
            continue
        g, d, dB, dC = point
        boots = []
        for _ in range(a.boot):
            samp = [rng.choice(items) for _ in items]
            r = gd(clo, chi, samp)
            if r:
                boots.append(r[1])
        boots.sort()
        loq = boots[int(0.025 * len(boots))]
        hiq = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
        frac_pos = sum(1 for x in boots if x > 0) / len(boots)
        dS = (mrb.get(hi) or 0) - (mrb.get(lo) or 0)
        p("  %-26s %+8.4f %+8.4f  [%+.4f,%+.4f] %+8.4f %+8.4f %9.3f"
          % (label, g, d, loq, hiq, dS, g - dS, frac_pos))
        rows.append((label, kind, g, d, loq, hiq, dS, g - dS, dB, dC,
                     acc(clo, "C", items), acc(chi, "C", items),
                     acc(clo, "B", items), acc(chi, "B", items)))
    p("")

    # sign test over steps, for completeness and to show it cannot carry the claim
    pos = sum(1 for r in rows if r[3] > 0)
    n = len(rows)
    f = lambda x: math.comb(n, x) * 0.5 ** n
    sp = sum(f(x) for x in range(n + 1) if f(x) <= f(pos) + 1e-12)
    p(f"  Sign test over steps: {pos}-{n-pos} of {n}, two-sided exact p = {sp:.4f}.")
    p(f"  The smallest p reachable at n={n} is {2*0.5**n:.4f}, so the count alone cannot")
    p("  carry the claim. The intervals above are what the claim rests on.")
    p("")

    p("  g against dS - is g general judging ability?")
    p("")
    worst = max(rows, key=lambda r: abs(r[7]))
    p(f"  |g - dS| is at most {abs(worst[7]):.4f} ({worst[0]}).")
    if abs(worst[7]) <= 0.02:
        p("  g tracks same-language accuracy within that bound, so reading g as general")
        p("  judging ability and d as the language-specific part is supported.")
    else:
        p("  g and dS part company by more than 0.02 somewhere. The reading of d as the")
        p("  language-specific part is not safe on this evidence, and the appendix must")
        p("  say so rather than assert the decomposition.")
    p("")

    p("  The headroom answer to the ceiling objection")
    p("")
    p("  A reader will say accC has less room than accB. This section measures each")
    p("  side's gain against the room it actually has, and then counts. The verdict is")
    p("  read off the count below, not asserted here.")
    p("")
    p("  %-26s %24s %24s" % ("step", "accB: gain / headroom", "accC: gain / headroom"))
    for (label, kind, g, d, lq, hq, dS, gap, dB, dC, c0, c1, b0, b1) in rows:
        hb, hc = 1 - b0, 1 - c0
        p("  %-26s %10s %12s %10s %12s"
          % (label,
             f"{dB:+.3f}/{hb:.3f}", f"= {dB/hb*100:5.1f}%",
             f"{dC:+.3f}/{hc:.3f}", f"= {dC/hc*100:5.1f}%"))
    p("")
    p("  Had condition C closed its headroom at the same rate as condition B, the gains")
    p("  would have been:")
    for (label, kind, g, d, lq, hq, dS, gap, dB, dC, c0, c1, b0, b1) in rows:
        hb, hc = 1 - b0, 1 - c0
        expect = dB / hb * hc
        p(f"    {label:26s} expected {expect:+.3f}, observed {dC:+.3f}")
    p("")
    # This sentence must not be printed unconditionally. Once, the original
    # claim went into the file verbatim although the table said the opposite. Whoever
    # opens the file reads the last sentence, not the table, so count it off the table.
    c_more = [r[0] for r in rows if (1 - r[10]) > 0 and (1 - r[12]) > 0
              and r[9] / (1 - r[10]) > r[8] / (1 - r[12])]
    b_more = [r[0] for r in rows if r[0] not in c_more]
    p(f"  Counted from the table above: condition C closes a larger share of its own")
    p(f"  headroom than condition B in {len(c_more)} of {len(rows)} steps"
      + (f" ({', '.join(c_more)})" if c_more else "") + ",")
    p(f"  and a smaller share in {len(b_more)}"
      + (f" ({', '.join(b_more)})" if b_more else "") + ".")
    p("")
    if len(c_more) == 0:
        p("  So condition C is not short of room; it does not use the room it has.")
    elif len(c_more) < len(rows) / 2:
        p("  So the headroom argument holds in most steps but not all, and it cannot be")
        p("  stated without the exceptions.")
    else:
        p("  So the headroom argument does not hold. It was proposed to answer a reader")
        p("  who says accC has less room than accB, but measured against the room each")
        p("  side actually has, condition C closes as much or more in half the steps or")
        p("  more. The argument is withdrawn; this section records it as tried and failed")
        p("  rather than dropping it, so it is not proposed again.")
        p("")
        p(f"  The {len(b_more)} steps where it does hold are {', '.join(b_more)}.")
        no_move = {"Qwen2.5 14B -> 32B", "Qwen3 4B -> 32B", "Qwen 2.5 -> 3, both 32B"}
        both = [x for x in b_more if x in no_move]
        if len(both) == len(b_more) and both:
            p(f"  All {len(both)} are also steps where condition A does not move and its")
            p("  intervals overlap. That coincidence is worth recording and is not")
            p("  evidence on its own: it is a subset picked after seeing the numbers.")

    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
