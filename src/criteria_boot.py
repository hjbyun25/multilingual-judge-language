"""Item-clustered bootstrap for the criteria ablation.

Same method as the corresponding M3 script. The judges all see the same items, so
item-level noise is shared between them. Items are resampled with replacement and every
judge's d is recomputed together on each draw.

Clusters are source items, not language cells: the same item appears in every language,
so clustering on the item is the conservative choice.

No sign test: sharing items breaks independence. The mean d and its interval are
reported instead.

Reading floor: for a single judge, |d| below the floor is not interpreted, not even for
its sign. Such cells are printed as they are and marked unreadable.

    python3 criteria_boot.py --dir runs/criteria --out runs/CRITERIA_BOOT.txt
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
from collections import defaultdict

JUDGES = ["qwen2.5-14b", "qwen2.5-32b", "qwen3-32b", "gemma3-27b", "llama3.3-70b-fp8"]
ARMS = ["c1", "c2", "c3"]
READ_FLOOR = 0.02


def tally(path, drop={"273"}):
    """(arm, condition, item) -> [correct, total]. Correct is English for B, target for C."""
    out, seen = defaultdict(lambda: [0, 0]), set()
    for line in open(path):
        r = json.loads(line)
        cond = r.get("condition", "")
        if "|" not in cond or r["id"] in seen:
            continue
        seen.add(r["id"])
        c, arm = cond.split("|", 1)
        if c not in ("B", "C"):
            continue
        item = str(r.get("item_id") or r["id"].split("_")[1])
        if item in drop:
            continue
        if not r.get("consistent") or r.get("prefers") is None:
            continue
        eng = r["prefers"] == "english"
        g = out[(arm, c, item)]
        g[1] += 1
        g[0] += eng if c == "B" else (not eng)
    return out


def d_of(t, arm, clusters):
    acc = {}
    for a in ("c0", arm):
        for c in ("B", "C"):
            k = n = 0
            for cl in clusters:
                g = t.get((a, c, cl))
                if g:
                    k += g[0]
                    n += g[1]
            if n == 0:
                return None
            acc[(a, c)] = k / n
    dB = acc[(arm, "B")] - acc[("c0", "B")]
    dC = acc[(arm, "C")] - acc[("c0", "C")]
    return (dB - dC) / 2, (dB + dC) / 2, dB, dC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/criteria")
    ap.add_argument("--boot", type=int, default=1500)
    ap.add_argument("--out", default="runs/CRITERIA_BOOT.txt")
    a = ap.parse_args()

    data = {}
    for al in JUDGES:
        f = f"{a.dir}/audit_{al}.jsonl"
        if os.path.exists(f):
            data[al] = tally(f)
    if not data:
        raise SystemExit("no judgement files found")

    clusters = sorted({cl for t in data.values() for (_, _, cl) in t})
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p(f"Criteria ablation - item-clustered bootstrap ({a.boot} draws, {len(clusters)} clusters)")
    p(f"  All {len(data)} judges are recomputed together on each draw.")
    p(f"  No sign test is used: sharing items breaks independence.")
    p(f"  Reading floor: for one judge, |d| < {READ_FLOOR} is not read, not even its sign.")
    p()

    rng = random.Random(20260928)
    reps = [[rng.choice(clusters) for _ in clusters] for _ in range(a.boot)]

    for arm in ARMS:
        point = {al: d_of(data[al], arm, clusters) for al in data}
        if any(v is None for v in point.values()):
            p(f"  {arm}: insufficient judgements"); p()
            continue
        boots_each, boots_mean = defaultdict(list), []
        for cl_s in reps:
            vals = []
            for al in data:
                r = d_of(data[al], arm, cl_s)
                if r is None:
                    continue
                vals.append(r[0])
                boots_each[al].append(r[0])
            if vals:
                boots_mean.append(st.mean(vals))

        def ci(x):
            x = sorted(x)
            return x[int(0.025 * len(x))], x[min(len(x) - 1, int(0.975 * len(x)))]

        p(f"  [{arm}]")
        p("    %-18s %9s %9s %20s %10s"
          % ("judge", "d", "SE", "95% interval", "read"))
        for al in JUDGES:
            if al not in point:
                continue
            d = point[al][0]
            se = st.stdev(boots_each[al])
            lo, hi = ci(boots_each[al])
            flag = "unreadable" if abs(d) < READ_FLOOR else ("+" if d > 0 else "-")
            p("    %-18s %+9.4f %9.4f   [%+.4f, %+.4f] %10s"
              % (al, d, se, lo, hi, flag))
        mv = st.mean([point[al][0] for al in data])
        lo, hi = ci(boots_mean)
        p("    %-18s %+9.4f %9s   [%+.4f, %+.4f]"
          % ("mean over judges", mv, "-", lo, hi))
        p("    g %s" % " ".join(f"{point[al][1]:+.4f}" for al in JUDGES if al in point))
        p("    daccC %s" % " ".join(f"{point[al][3]:+.4f}" for al in JUDGES if al in point))
        rev = [al for al in point if point[al][3] <= -0.010]
        if rev:
            p(f"    [reverse movement] acc(C) fell by 0.010 or more for: {', '.join(rev)}")
            p("      -> the gap reduction for that judge and arm is not counted a success")
        p()

    p("  [reading] The verdict is reached once, after every judge is in - not before.")
    p("    (a) c1 and c2 raise d while c3 lowers it -> the clarity term is responsible")
    p("    (b) c3 also rises or is flat -> the clause as a whole, a weaker result")
    p("    (c) every arm sits near zero -> the format effect lies in the other features")

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
