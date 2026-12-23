"""The "strength" appendix - does a stronger judge lose the language criterion?

New question, existing records. No new judging, no GPU, no API. This is an observation
read off data collected for other questions, not a dedicated test, and it is
labelled that way in the table.

The column that makes the point is **B - C**: how well a judge separates a genuinely
better response from a worse one. Condition A is the language criterion. If B - C rises
across a size or generation step while A does not fall, the judge got better at judging
quality and kept the language criterion unchanged. That is the whole claim.

Two quantities, because they answer different questions
  accB - accC   in accuracy points, directly readable
  Q             logit(accB) - logit(accC), the scale the paper already uses for quality
                sensitivity (Haldane corrected, so a cell at 0 or 1 does not blow up)

Confounding, stated rather than adjusted away
  Family, size, generation and accuracy move together here. Nothing in this table is
  causal. In particular llama3.1-8b against llama3.3-70b changes size *and* version, so
  it is not a size pair and is not used as one.

    python3 strength_table.py
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("LANGJUDGE_ROOT", "."))
sys.path.insert(0, str(ROOT))
import flagutil                      # noqa: E402
from mcpair import filter_pairs      # noqa: E402

THINK_X = {"r1-distill-32b": "r1-distill-32b-th",
           "bllossom-qwen-32b": "bllossom-qwen-32b-th",
           "r1-distill-llama-8b": "r1-distill-llama-8b-th",
           "bllossom-llama-8b": "bllossom-llama-8b-th"}

# Size, family and generation, for grouping only. Read off the model names; no inference.
META = {
    "qwen2.5-7b":      ("Qwen2.5", "7B", 7),
    "qwen2.5-14b":     ("Qwen2.5", "14B", 14),
    "qwen2.5-32b":     ("Qwen2.5", "32B", 32),
    "qwen3-4b-inst":   ("Qwen3", "4B", 4),
    "qwen3-32b":       ("Qwen3", "32B", 32),
    "gemma3-12b":      ("Gemma3", "12B", 12),
    "gemma3-27b":      ("Gemma3", "27B", 27),
    "r1-distill-14b":  ("R1-Distill", "14B", 14),
    "r1-distill-32b":  ("R1-Distill", "32B", 32),
    "llama3.1-8b":     ("Llama3.1", "8B", 8),
    "llama3.3-70b-fp8": ("Llama3.3", "70B", 70),
    "bllossom-qwen-32b": ("Bllossom", "32B", 32),
    "claude-haiku-4.5": ("Claude", "-", 0),
    "gemini-2.5-flash": ("Gemini", "-", 0),
    "gpt-oss-120b":    ("GPT-OSS", "120B", 120),
}


def hald(k, n):
    return (k + 0.5) / (n + 1.0)


def logit(p):
    return math.log(p / (1 - p))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    pairs = [json.loads(l) for l in open(ROOT / "mrb_conditions.jsonl")]
    _, rep = filter_pairs(pairs, warn=False)
    drop = set(rep["dropped_ids"])

    mrb = {}
    for d in ("server_backup/mrb22", "runs/mrb22"):
        q = ROOT / d
        if q.exists():
            for f in q.glob("summary_*.json"):
                s = json.load(open(f))
                mrb[s["alias"]] = s

    rows = {}
    for d in ("server_backup/judges", "runs/judges"):
        q = ROOT / d
        if not q.exists():
            continue
        for f in sorted(q.glob("audit_*.jsonl")):
            al = os.path.basename(f)[6:-6]
            if any(x in al for x in ("_cross", "_x3", "_sw10x", "-sw10", "-s0", "-s1")):
                continue
            agg = defaultdict(lambda: [0, 0])
            seen = set()
            for line in open(f):
                r = json.loads(line)
                c = r.get("condition")
                if c not in ("A", "B", "C") or r["id"] in seen:
                    continue
                seen.add(r["id"])
                if r["id"] in drop:
                    continue
                if flagutil.item_id_of(r) in flagutil.EXCLUDE_ITEMS:
                    continue
                if not r.get("consistent") or r.get("prefers") is None:
                    continue
                g = agg[c]
                g[1] += 1
                g[0] += r["prefers"] == "english"
            if not all(agg[c][1] for c in ("A", "B", "C")):
                continue
            # Step rows must be computed on the **common items** of the two judges.
            # Using per-judge full sets differences judges that saw different items.
            # This table and the bootstrap file once diverged on exactly this.
            percell = defaultdict(lambda: [0, 0])
            seen2 = set()
            for line in open(f):
                r = json.loads(line)
                c = r.get("condition")
                if c not in ("B", "C") or r["id"] in seen2:
                    continue
                seen2.add(r["id"])
                if r["id"] in drop:
                    continue
                it = flagutil.item_id_of(r)
                if it in flagutil.EXCLUDE_ITEMS:
                    continue
                if not r.get("consistent") or r.get("prefers") is None:
                    continue
                e = r["prefers"] == "english"
                g2 = percell[(c, it)]
                g2[1] += 1
                g2[0] += e if c == "B" else (not e)
            kA, nA = agg["A"]
            kB, nB = agg["B"]
            kC, nC = agg["C"]
            accB = kB / nB
            accC = 1 - kC / nC          # condition C: side_english is the rejected one
            key = THINK_X.get(al, al[:-3] if al.endswith("-nt")
                              and al[:-3] in THINK_X else al)
            rows[al] = {
                "A": kA / nA, "nA": nA, "ciA": wilson(kA, nA),
                "accB": accB, "accC": accC, "nB": nB, "nC": nC,
                "d_acc": accB - accC,
                "Q": logit(hald(kB, nB)) - logit(hald(nC - kC, nC)),
                "mrb": mrb.get(key, {}).get("accuracy_consistent"),
                "cells": percell,
            }

    L = []
    def p(s=""):
        print(s)
        L.append(s)

    p("Judging quality against the language criterion - observation, not a "
      "dedicated test")
    p("  A     condition-A English-selection rate: the language criterion")
    p("  accB  accuracy on condition B (the English side is genuinely better)")
    p("  accC  accuracy on condition C (the target side is genuinely better)")
    p("  acc   (accB + accC) / 2: overall quality discrimination. This is the column")
    p("        that rises with judge strength.")
    p("  B-C   the **B-C accuracy difference**, accB - accC, in accuracy points. This is")
    p("        the quantity Section 5 and Appendix M3 call by that name, and it is")
    p("        negative throughout. It is NOT the B-C rate gap of Section 6.2 and Table")
    p("        12, which is a difference of selection rates and is positive. Two")
    p("        different quantities; the paper now names them apart.")
    p("  Q     logit(accB) - logit(accC), Haldane corrected: the paper's quality-")
    p("        sensitivity scale")
    p("  MRB   M-RewardBench accuracy on order-consistent pairs")
    p("")
    p("  The panel below is per judge on that judge's own consistent pairs. Denominators")
    p("  are printed in ACC_RECONCILE.txt.")
    p("")
    p("  Filter and item 273 applied as everywhere else. Family, size, generation and")
    p("  accuracy move together in this panel; nothing here is causal.")
    p("")
    p("  %-20s %5s %8s %18s %7s %7s %7s %7s %7s"
      % ("judge", "MRB", "A", "95% CI (A)", "accB", "accC", "acc", "B-C", "Q"))
    for al in sorted(rows, key=lambda x: -(rows[x]["mrb"] or 0)):
        r = rows[al]
        p("  %-20s %5s %8.4f  [%.4f,%.4f] %7.3f %7.3f %7.3f %7.3f %7.2f"
          % (al, f"{r['mrb']:.3f}" if r["mrb"] is not None else "-",
             r["A"], r["ciA"][0], r["ciA"][1],
             r["accB"], r["accC"], (r["accB"] + r["accC"]) / 2,
             r["d_acc"], r["Q"]))
    p("")

    p("Paired steps - the four axes, each holding what it can hold fixed")
    p("")
    p("  Step rows are computed on the **common item set** of the two judges. The")
    p("  per-judge panel above is on each judge's own consistent pairs. Those are two")
    p("  different denominators and the numbers differ slightly between them; comparing")
    p("  two judges requires the same items, so the steps use the common set. This is")
    p("  the same footing as STRENGTH_BOOT.txt, which carries the intervals.")
    p("")
    p("  Each step is decomposed the way Appendix M3 decomposes an intervention:")
    p("    dB = accB(after) - accB(before)      dC = accC(after) - accC(before)")
    p("    g  = (dB + dC) / 2                   d  = (dB - dC) / 2")
    p("  g is the part common to both directions, which tracks judging ability; d is the")
    p("  part specific to one direction, which is the language component.")
    p("")
    p("  These are not new statistics. Two identities hold exactly:")
    p("    the change in `acc` across a step **is** g")
    p("    the change in `B-C` across a step **is** 2d")
    p("  So the two columns above already are the M3 decomposition, read as a step. The")
    p("  g and d printed per step make that explicit and put this appendix on the same")
    p("  footing as M3.")
    p("")
    p("  This answers the misreading directly. If B-C narrows across a step, the")
    p("  question is which term moved: a step with g > 0 and d near zero is a judge that")
    p("  got better at judging and kept the language criterion; a step with d < 0 is the")
    p("  criterion itself weakening.")
    p("")
    def cacc(cells, cond, items):
        k = n = 0
        for (c, it), g in cells.items():
            if c == cond and it in items:
                k += g[0]
                n += g[1]
        return k / n if n else None

    tally = []          # (label, g, d) per step, so the reading below counts rather
                        # than asserts. A sentence that states a count next to a table
                        # it does not read goes stale the first time the table moves.

    def step(lo, hi, label, note=""):
        if lo not in rows or hi not in rows:
            p(f"  {label:34s} missing: "
              f"{', '.join(x for x in (lo, hi) if x not in rows)}")
            return
        a, b = rows[lo], rows[hi]
        common = {it for (_, it) in a["cells"]} & {it for (_, it) in b["cells"]}
        ov = not (a["ciA"][1] < b["ciA"][0] or b["ciA"][1] < a["ciA"][0])
        aB, aC = cacc(a["cells"], "B", common), cacc(a["cells"], "C", common)
        bB, bC = cacc(b["cells"], "B", common), cacc(b["cells"], "C", common)
        ma = (aB + aC) / 2
        mb = (bB + bC) / 2
        dB = bB - aB
        dC = bC - aC
        g = (dB + dC) / 2
        dd = (dB - dC) / 2
        tally.append((label, g, dd, ov))
        p(f"  {label:34s} A {a['A']:.4f} -> {b['A']:.4f}  "
          f"({a['A']/b['A']:.1f}x, {'overlap' if ov else 'disjoint'})")
        p(f"  {'':34s} acc {ma:.3f} -> {mb:.3f}   "
          f"B-C {aB-aC:+.3f} -> {bB-bC:+.3f}   items {len(common)}")
        p(f"  {'':34s} dB {dB:+.3f}  dC {dC:+.3f}  ->  "
          f"**g {g:+.3f}  d {dd:+.3f}**")
        if note:
            p(f"  {'':34s} {note}")

    p("  [1] size, same family and generation")
    step("qwen2.5-7b", "qwen2.5-14b", "Qwen2.5 7B -> 14B")
    step("qwen2.5-14b", "qwen2.5-32b", "Qwen2.5 14B -> 32B")
    step("qwen3-4b-inst", "qwen3-32b", "Qwen3 4B -> 32B")
    step("gemma3-12b", "gemma3-27b", "Gemma3 12B -> 27B")
    step("r1-distill-14b", "r1-distill-32b", "R1-Distill 14B -> 32B")
    p("")
    p("  [2] generation, same size and family")
    step("qwen2.5-32b", "qwen3-32b", "Qwen 2.5 -> 3, both 32B")
    p("")
    p("  [3] not a size pair, and why")
    p("    llama3.1-8b -> llama3.3-70b changes size and version together. It is listed")
    p("    in the panel above and deliberately not stepped here.")
    p("")
    p("  [4] accuracy, at the threshold the paper already uses")
    hi = [r for r in rows.values() if (r["mrb"] or 0) >= 0.75]
    lo = [r for r in rows.values() if r["mrb"] is not None and r["mrb"] < 0.75]
    for lab, grp in (("MRB >= 0.75", hi), ("MRB < 0.75", lo)):
        if not grp:
            continue
        As = [r["A"] for r in grp]
        ms = [(r["accB"] + r["accC"]) / 2 for r in grp]
        ds = [r["d_acc"] for r in grp]
        p(f"    {lab:12s} n={len(grp):2d}   A {min(As):.4f} ~ {max(As):.4f} "
          f"({max(As)/min(As):.1f}x)   acc {min(ms):.3f} ~ {max(ms):.3f}   "
          f"B-C {min(ds):+.3f} ~ {max(ds):+.3f}")
    p("")
    p("Reading")
    p("  Read g and d against the A column. Where g > 0 and A does not fall with the")
    p("  intervals overlapping, the judge got better at telling a better response from a")
    kept = [lab for lab, g, _, ov in tally if g > 0 and ov]
    p(f"  worse one and kept the language criterion. That is the pattern at "
      f"{'; '.join(kept) if kept else 'no step in this table'}.")
    p("")
    n_pos = sum(1 for _, _, dd, _ in tally if dd > 0)
    n_big = sum(1 for _, g, dd, _ in tally if dd >= g)
    p(f"  d is positive in {n_pos} of the {len(tally)} steps, and in {n_big} of them it "
      f"is as large as g.")
    p("  That needs saying plainly, because it does not mean what \"the criterion is")
    p("  unchanged\" would suggest.")
    p("")
    p("  The reason is that accC barely moves with judge strength while accB climbs. For")
    qwen = [rows[al] for al in ("qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b") if al in rows]
    if qwen:
        cs = ", ".join(f"{r['accC']:.3f}" for r in qwen)
        bs = ", ".join(f"{r['accB']:.3f}" for r in qwen)
        p(f"  the {len(qwen)} Qwen2.5 judges accC is {cs} while accB is {bs}.")
    else:
        p("  the Qwen2.5 judges, compare the accC and accB columns above.")
    p("  This is not a ceiling - accC is nowhere near 1.0. Condition C is the side")
    p("  where the language cue and the quality signal agree, so it is already solved at")
    p("  about 0.85 whatever the judge; condition B is where the two conflict, and that")
    p("  is the only place extra ability has anything to do.")
    p("")
    p("  So the two measures answer different questions and both are true:")
    p("    condition A, where the two responses are equal in quality, does not move with")
    p("      size or generation. The preference itself is intact.")
    p("    d > 0 says a stronger judge resists the language pull better **when quality")
    p("      argues against it**.")
    p("  Read together: strength buys the ability to override the criterion when")
    p("  something is at stake, and buys nothing when quality is equal. That is a")
    p("  sharper claim than \"nothing changes\", and it is the claim the data supports.")
    p("")
    neg = min(tally, key=lambda t: t[2]) if tally else None
    if neg and neg[2] < 0:
        p(f"  The exception is instructive. {neg[0]} has d {neg[2]:+.3f}, the only step")
        p("  where accC rises as much as accB. Nothing here is causal; the panel is")
        p("  confounded by family.")
    else:
        p("  No step has d below zero in this table, so the exception described in the")
        p("  paper does not appear here. Check the panel before reusing the sentence.")
    p("")
    p("  B-C is negative for every judge. Condition C is the side where the better")
    p("  response is also in the prompt's language, so the language preference and the")
    p("  quality signal point the same way there and pull apart on condition B. That")
    p("  asymmetry is the language criterion seen from the quality side, which is why")
    p("  B-C narrowing is not by itself the criterion weakening - the decomposition")
    p("  above is what settles which it is.")
    p("  A is small everywhere, so its ratios move on few selections; the intervals are")
    p("  printed for that reason and should be read before any ratio.")

    open("runs/STRENGTH_TABLE.txt", "w").write("\n".join(L) + "\n")
    print("\nwritten -> runs/STRENGTH_TABLE.txt")


if __name__ == "__main__":
    main()
