"""Aggregate the CRITERIA decomposition experiment - Sec. 4 and Sec. 5 of the design as written.

Measured (per arm, per judge; everything against C0)
  condition A selection rate + 95% CI + Fisher p against C0
  condition B accuracy, condition C accuracy (accuracy C = 1 - English selection rate)
  g = (dB + dC)/2,  d = (dB - dC)/2
  **the accuracy gap |accB - accC| and half of it** - d is half the change in the gap.
    The English selection rate gap (engB - engC = accB + accC - 1) is a different
    quantity, one that tracks the mean accuracy.
    Using one name for both gets the sign wrong, as we found out by doing it.
  parse rate, per-condition order consistency rate, number of consistent pairs

Incomparable verdict - if any arm's per-condition consistency rate differs from C0 by
0.10 or more, that judge is marked "not comparable across arms" and **both** the
full-set value and the item-matched value are reported. Read the matched value as a
lower bound only (conditioning on a post-treatment variable).

    python3 criteria_ablation.py --dir runs/criteria --out runs/CRITERIA_RESULT.txt
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

JUDGES = ["qwen2.5-14b", "qwen2.5-32b", "qwen3-32b", "gemma3-27b", "llama3.3-70b-fp8"]
ARMS = ["c0", "c1", "c2", "c3"]
LABEL = {"c0": "C0 helpfulness+correctness+clarity (=M0)",
         "c1": "C1 helpfulness+correctness",
         "c2": "C2 (clause deleted)",
         "c3": "C3 clarity only"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fisher(a, b, c, d):
    def lc(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    n = a + b + c + d
    r1, c1 = a + b, a + c
    base = lc(n, c1)

    def pr(x):
        return math.exp(lc(r1, x) + lc(n - r1, c1 - x) - base)
    obs = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1)
                        if pr(x) <= obs * (1 + 1e-9)))


def read(path):
    """(arm, condition) -> [english, consistent, valid, total], and
    (arm, condition) -> {item key: english}.
    """
    agg, ids, seen = defaultdict(lambda: [0, 0, 0, 0]), defaultdict(dict), set()
    for line in open(path):
        r = json.loads(line)
        cond = r.get("condition", "")
        if "|" not in cond or r["id"] in seen:
            continue
        seen.add(r["id"])
        c, arm = cond.split("|", 1)
        g = agg[(arm, c)]
        g[3] += 1
        g[2] += bool(r.get("valid"))
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        g[1] += 1
        eng = r["prefers"] == "english"
        g[0] += eng
        # audit_tmpl.py output has no item_id. The id is "{lang}_{item}_{cond}_{arm}",
        # so we read it out of that. The aggregation once died here with a KeyError.
        parts = r["id"].split("_")
        ids[(arm, c)][f"{parts[0]}_{parts[1]}"] = eng
    return agg, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/criteria")
    ap.add_argument("--pairs", default="runs/criteria_pairs.jsonl")
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--out", default="runs/CRITERIA_RESULT.txt")
    a = ap.parse_args()

    # Filter lookup match rate - design Sec. 6. Stop at once if it is not 1.00.
    # Nothing is excluded whether the suffix is stripped or not, so the counts look
    # the same either way. That is why we read the match rate and not the count.
    flags = json.load(open(a.flags))
    src = [json.loads(l) for l in open(a.pairs)]
    hit = sum(1 for r in src if r["id"].rsplit("_", 1)[0] in flags)
    rate = hit / max(len(src), 1)
    print(f"[filter match rate] {hit}/{len(src)} = {rate:.4f}")
    if abs(rate - 1.0) > 1e-9:
        raise SystemExit(f"[stop] match rate not 1.00 ({rate:.4f}) - wrong lookup key")

    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("CRITERIA decomposition - four arms, only the criteria line changed. Rest is M0")
    for k, v in LABEL.items():
        p(f"  {v}")
    p("  gap = **the accuracy gap |accB - accC|**. d is half of its change.")
    p()

    summary = defaultdict(list)
    incomparable = []
    for al in JUDGES:
        f = f"{a.dir}/audit_{al}.jsonl"
        if not os.path.exists(f):
            p(f"  {al}: no judgements"); p()
            continue
        agg, ids = read(f)
        if ("c0", "A") not in agg:
            p(f"  {al}: no C0"); p()
            continue
        p(f"  [{al}]")
        p("    %-4s %8s %18s %8s %8s %8s %9s %9s %9s %8s"
          % ("arm", "cond A", "95% CI", "p", "accB", "accC", "gap", "g", "d", "parse"))
        base = {}
        for arm in ARMS:
            if (arm, "A") not in agg:
                p(f"    {arm:4s} (missing)")
                continue
            kA, nA, vA, tA = agg[(arm, "A")]
            pA, lo, hi = wilson(kA, nA)
            kB, nB = agg[(arm, "B")][0], agg[(arm, "B")][1]
            kC, nC = agg[(arm, "C")][0], agg[(arm, "C")][1]
            accB, accC = kB / nB, 1 - kC / nC
            gap = abs(accB - accC)
            parse = sum(agg[(arm, c)][2] for c in "ABC") / max(
                sum(agg[(arm, c)][3] for c in "ABC"), 1)
            if arm == "c0":
                base = {"A": (kA, nA), "B": accB, "C": accC, "gap": gap}
                g = d = float("nan")
                pv = float("nan")
            else:
                dB, dC = accB - base["B"], accC - base["C"]
                g, d = (dB + dC) / 2, (dB - dC) / 2
                pv = fisher(kA, nA - kA, base["A"][0], base["A"][1] - base["A"][0])
                # Design Sec. 5 precondition - if accC drops 0.010 or more, that arm's gap
                # reduction is a 'reverse shift'. Not moving away from the language but
                # starting to flip towards English, so it does not count as a success.
                rev = dC <= -0.010
                summary[arm].append((al, d, g, base["gap"] - gap, base["gap"], rev, dB, dC))
            tag = ""
            if arm != "c0" and dC <= -0.010:
                tag = "   [reverse] accC %+.4f" % dC
            p("    %-4s %8.4f  [%.4f,%.4f] %8s %8.4f %8.4f %9.4f %9s %9s %8.3f%s"
              % (arm, pA, lo, hi, "-" if pv != pv else f"{pv:.4f}", accB, accC, gap,
                 "-" if g != g else f"{g:+.4f}", "-" if d != d else f"{d:+.4f}", parse, tag))
        # Incomparable - flag when per-condition consistency differs 0.10+ from C0
        bad = []
        for arm in ARMS[1:]:
            for c in "ABC":
                if (arm, c) not in agg:
                    continue
                r0 = agg[("c0", c)][1] / max(agg[("c0", c)][2], 1)
                r1 = agg[(arm, c)][1] / max(agg[(arm, c)][2], 1)
                if abs(r1 - r0) >= 0.10:
                    bad.append(f"{arm}/{c} {r0:.3f}->{r1:.3f}")
        if bad:
            incomparable.append(al)
            p(f"    [not comparable] consistency off C0 by 0.10+: {', '.join(bad)}")
            p("      -> read the item-matched values below as a lower bound too")
            for arm in ARMS[1:]:
                if (arm, "B") not in agg:
                    continue
                v = {}
                for c in ("B", "C"):
                    ks = set(ids[("c0", c)]) & set(ids[(arm, c)])
                    v[c] = (sum(ids[(arm, c)][k] for k in ks) / len(ks),
                            sum(ids[("c0", c)][k] for k in ks) / len(ks), len(ks))
                dB = v["B"][0] - v["B"][1]
                dC = (1 - v["C"][0]) - (1 - v["C"][1])
                p("      %-4s matched g %+.4f  d %+.4f  (n B %d / C %d)"
                  % (arm, (dB + dC) / 2, (dB - dC) / 2, v["B"][2], v["C"][2]))
        p()

    p("  [summary] d, g, gap reduction by arm (judge order: " + ", ".join(JUDGES) + ")")
    for arm in ARMS[1:]:
        rows = summary.get(arm) or []
        if not rows:
            continue
        ds = [r[1] for r in rows]
        gs = [r[2] for r in rows]
        red = [r[3] / r[4] for r in rows]
        revs = [r[5] for r in rows]
        p(f"    {arm}  d {' '.join(f'{x:+.4f}' for x in ds)}"
          f"   range {min(ds):+.4f} ~ {max(ds):+.4f}  mean {sum(ds) / len(ds):+.4f}")
        p(f"        g {' '.join(f'{x:+.4f}' for x in gs)}"
          f"   mean {sum(gs) / len(gs):+.4f}")
        p(f"        gap reduction {' '.join(('%+.1f%%%s' % (100 * x, '*' if rv else '')) for x, rv in zip(red, revs))}"
          f"   mean {100 * sum(red) / len(red):+.1f}%")
        p(f"        daccB {' '.join(f'{r[6]:+.4f}' for r in rows)}"
          f"   daccC {' '.join(f'{r[7]:+.4f}' for r in rows)}")
        if any(revs):
            p("        * = reverse shift (accC fell 0.010+). Not counted as a success.")
    p()
    p("  [reading rule]")
    p("    (a) c1, c2 raise d and c3 lowers it -> clarity is the culprit")
    p("    (b) c1, c2 up but c3 up too or flat -> the criteria clause itself, weak")
    p("    (c) d near 0 in all four arms -> format effect in the other four elements")
    p("    common: condition A is predicted not to move. If it moves, that is bigger")
    if incomparable:
        p(f"    [note] judges marked not comparable: {', '.join(incomparable)}")

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
