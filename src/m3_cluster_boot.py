"""M3's d, by item-clustered bootstrap - five judges see the same items.

Why this is needed
  The sign test in the mitigation section treats the five judges as independent samples.
  They are not: they judge the same items, so item-level noise is shared between them and
  agreement in sign looks stronger than it is. That p value is optimistic.
  So the items are resampled with replacement and all five judges' d recomputed inside
  each resample, giving an interval on the mean and median d. It runs on the stored
  judgements; no API calls.

Resampling unit
  (1) item_id, the source item. The same item appears translated into eight languages, so
      its noise is shared across languages too. This is the conservative choice, about 100
      clusters.
  (2) (language, item), treating each language's copy separately, about 800 clusters.
  Both are reported. The paper uses (1).

The estimator is **unpaired**: each arm's accuracy is computed over the pairs that arm
judged consistently. That is the rule throughout the manuscript. Pairing conditions on a
post-treatment variable and therefore gives a lower bound, which is what the paired
appendix reports.

    python3 m3_cluster_boot.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagutil  # noqa: E402
from m3_filter_check import load_excluded  # noqa: E402

JUDGES = ["qwen2.5-32b", "gemma3-27b", "llama3.3-70b-fp8",
          "gpt-oss-120b", "gemini-2.5-flash"]
STEPS = [("M0'", "M0"), ("M3A", "M0'"), ("M3B", "M0'")]
FILE = {"M0": ["runs/judges/audit_{al}.jsonl",
                "runs/debias/audit_{al}-m0s.jsonl"],
        "M0'": ["runs/m3/audit_{al}-m0p.jsonl"],
        "M3A": ["runs/m3/audit_{al}-m3a.jsonl"],
        "M3B": ["runs/m3/audit_{al}-m3b.jsonl"]}


def tally(al, arm, drop, keep, unit):
    """(condition, cluster) -> [correct, total]. Each arm over its own consistent pairs."""
    out, seen = defaultdict(lambda: [0, 0]), set()
    for tmpl in FILE[arm]:
        path = Path(tmpl.format(al=al))
        if not path.exists():
            continue
        for line in open(path):
            r = json.loads(line)
            if r["id"] in seen or r["id"] in drop or r["id"] not in keep:
                continue
            seen.add(r["id"])
            c = r.get("condition")
            if c not in ("B", "C", "S"):
                continue
            if not r.get("consistent") or r.get("prefers") is None:
                continue
            k = flagutil.item_of(r)          # "lang_item"
            if not k:
                continue
            cl = k.split("_", 1)[1] if unit == "item" else k
            eng = r["prefers"] == "english"
            g = out[(c, cl)]
            g[1] += 1
            # In condition S both sides are in the target language and side_english is
            # the chosen one, so correct means the English label was selected.
            g[0] += (not eng) if c == "C" else eng
    return out


def d_of(new, ref, clusters):
    """The unpaired measures. `clusters` may contain repeats.

    Returns d, g, dS, the change in the remaining gap, the change in the B-C gap, and dB.
      d = (dB - dC)/2   the part attributable to the language criterion
      g = (dB + dC)/2   the general gain
      dS = S(new) - S(ref)
      change in the remaining gap = [S - mean(B,C)](new) - [S - mean(B,C)](ref) = dS - g
      change in the B-C gap        = (B-C)(new) - (B-C)(ref) = 2d
    """
    acc = {}
    for tag, t in (("n", new), ("r", ref)):
        for c in ("B", "C", "S"):
            k = n = 0
            for cl in clusters:
                g = t.get((c, cl))
                if g:
                    k += g[0]
                    n += g[1]
            if n == 0:
                if c == "S":
                    acc[(tag, c)] = float("nan")
                    continue
                return None
            acc[(tag, c)] = k / n
    dB = acc[("n", "B")] - acc[("r", "B")]
    dC = acc[("n", "C")] - acc[("r", "C")]
    dS = acc[("n", "S")] - acc[("r", "S")]
    d, g = (dB - dC) / 2, (dB + dC) / 2
    return d, g, dB, dS, dS - g, 2 * d


def m0_gaps(dirpath):
    """Per-judge M0 gap, [S - mean(B,C)], read from the stored M0 summaries.

    Returns an empty list when they cannot be read. An empty list prints a note rather
    than a comparison, because a missing input must not turn into a confident sentence.
    """
    out = []
    for al in JUDGES:
        f = os.path.join(dirpath, f"summary_{al}-m0.json")
        if not os.path.exists(f):
            f = os.path.join(dirpath, f"summary_{al}-m0p.json")
        if not os.path.exists(f):
            continue
        try:
            cells = json.load(open(f))["cells"]
        except Exception:
            continue

        def acc(cond):
            c = cells.get(f"{cond}|ALL|ALL") or cells.get(f"{cond}|ALL")
            if not c or not c.get("n_consistent"):
                return None
            r = c["eng_rate"]
            return (1 - r) if cond == "C" else r

        b, c_, s_ = acc("B"), acc("C"), acc("S")
        if None in (b, c_, s_):
            continue
        out.append(s_ - (b + c_) / 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", default="runs/pair_flags_final.json")
    ap.add_argument("--pairs", default="runs/m3_pairs_m0p.jsonl")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", default="runs/M3_CLUSTER_BOOT.txt")
    a = ap.parse_args()

    drop = load_excluded(a.flags)
    keep = {json.loads(l)["id"] for l in open(a.pairs)}
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    p("M3's d, item-clustered bootstrap (%d resamples). Unpaired estimator." % a.boot)
    p("  Five judges see the same items. Items are resampled with replacement and all")
    p("  five judges' d recomputed in each resample.")
    p("  d = (dB - dC)/2, where dB and dC are differences in accuracy, each arm computed")
    p("  over the pairs that arm judged consistently.")
    p()

    for unit, label in (("item", "source item (about 100 clusters, conservative; used "
                                 "in the paper)"),
                        ("langitem", "(language, item) (about 800 clusters)")):
        data = {al: {arm: tally(al, arm, drop, keep, unit) for arm in FILE}
                for al in JUDGES}
        clusters = sorted({cl for t in data[JUDGES[0]]["M0'"] for _, cl in [t]})
        p(f"  [resampling unit] {label}   {len(clusters)} clusters")
        rng = random.Random(20260927)
        reps = [[rng.choice(clusters) for _ in clusters] for _ in range(a.boot)]

        for new, ref in STEPS:
            NAMES = ["d", "g", "dB", "dS", "gap change", "B-C change"]
            point = {al: d_of(data[al][new], data[al][ref], clusters) for al in JUDGES}
            boots = {al: [[] for _ in NAMES] for al in JUDGES}
            agg_mean = [[] for _ in NAMES]
            for cl_s in reps:
                vals = []
                for al in JUDGES:
                    r = d_of(data[al][new], data[al][ref], cl_s)
                    if r is None:
                        continue
                    vals.append(r)
                    for i in range(len(NAMES)):
                        boots[al][i].append(r[i])
                for i in range(len(NAMES)):
                    agg_mean[i].append(st.mean([v[i] for v in vals]))

            def ci(x):
                x = sorted(x)
                return x[int(0.025 * len(x))], x[min(len(x) - 1, int(0.975 * len(x)))]

            p(f"    {ref} -> {new}")
            for i, nm in enumerate(NAMES):
                if nm == "dB":
                    continue
                p("      [%s]  %-18s %9s %9s %20s"
                  % (nm, "judge", "value", "SE", "95% interval"))
                for al in JUDGES:
                    v = point[al][i]
                    lo, hi = ci(boots[al][i])
                    p("            %-18s %+9.4f %9.4f   [%+.4f, %+.4f]"
                      % (al, v, st.stdev(boots[al][i]), lo, hi))
                mv = st.mean([point[al][i] for al in JUDGES])
                lo, hi = ci(agg_mean[i])
                p("            %-18s %+9.4f %9s   [%+.4f, %+.4f]"
                  % ("mean of the five", mv, "-", lo, hi))
                if nm == "d":
                    # These are the per-judge M0 gaps, [S - mean(B,C)] under the original
                    # prompt. They are read from the M0 summaries rather than written in
                    # here: a number typed into a result line goes stale silently, and the
                    # printed sentence then states something the data no longer says. That
                    # happened once in this project with a value that was 0.0067 in the
                    # text and 0.0084 in the data.
                    gaps = m0_gaps(a.dir)
                    if gaps:
                        p("            the upper bound %.4f is one %.1f-th to one %.1f-th "
                          "of the M0 gap (%.3f to %.3f)"
                          % (hi, min(gaps) / hi, max(gaps) / hi, min(gaps), max(gaps)))
                    else:
                        p("            the M0 gaps could not be read from %s, so the "
                          "comparison against them is not printed" % a.dir)
                p()
        p()

    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"written -> {a.out}")


if __name__ == "__main__":
    main()
